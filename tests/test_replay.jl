# Usage: julia --project tests/test_replay.jl
const ROOT = normpath(joinpath(@__DIR__, ".."))
for f in ("model_base", "benchmarks", "rolling", "replay")
    include(joinpath(ROOT, "engine", "$f.jl"))
end
using Test

inst = toy_instance()
rule, rp = RuleParams(max_eta = 60.0), RollParams(H = 2)
hi() = HiGHS.Optimizer()
V, _ = terminal_values(inst, rp; optimizer = HiGHS.Optimizer)

# The draws of the engine for a seed, rebuilt outside of it
function draws(seed)
    rng = MersenneTwister(seed); sm = div(1440, inst.T)
    r = Tuple{Int,Int,Int,Float64}[]
    for day in 0:1, ((o, d, t), λ) in inst.D, _ in 1:poisson(rng, λ)
        push!(r, (day * 1440 + (t - 1) * sm + rand(rng, 0:sm-1), o, d, inst.f[(o, d, t)]))
    end
    return sort!(r; by = first)
end

@testset "Real requests and forecasts in the engine" begin
    reqs = draws(1)
    sim(fc) = simulate_rolling_once(inst, rule, rp, V, 1; optimizer = hi, requests = reqs, forecast = fc)
    same = sim(nothing)
    mean_fc = sim(a -> inst.D)
    @test mean_fc.profit == same.profit                       # forecast = mean demand: nothing changes
    low = sim(a -> Dict(k => 0.01 for k in keys(inst.D)))
    @test low.demand == same.demand == count(r -> r[1] >= 1440, reqs)     # a forecast never changes the riders
    for t in 1:inst.T                                         # no car lost or created
        @test low.slots.serving[t] + low.slots.repo[t] + low.slots.charging[t] + low.slots.waiting[t] ≈ inst.N
    end
    @test_throws ErrorException simulate_rolling_once(inst, rule, rp, V, 1; optimizer = hi, requests = reverse(reqs))
end

@testset "Files" begin
    df = DataFrame(o = [1, 1, 2], d = [2, 2, 1], hour = [0, 1, 0], rate = [1.0, 3.0, 1.0], fare = [10.0, 20.0, 30.0])
    f = complete_fares([1, 2, 3], df)
    @test f[(1, 2, 1)] == 10.0 && f[(1, 2, 7)] == 20.0
    @test f[(1, 2, 144)] == 17.5                              # no fare at that hour: mean of the pair
    @test f[(1, 3, 1)] == 17.5 && f[(3, 1, 1)] == 20.0        # unknown pair, unknown origin
    mktempdir() do dir
        F = zeros(Float32, 2, 18, 288); F[1, 2, 144] = 4      # issued at 23:50 of day 1, for 00:00 of day 2
        S = zeros(Float32, 2, 2, 24, 3); S[2, 1, 1, 2] = 0.5  # destination 2 from origin 1 at midnight of day 2
        write(joinpath(dir, "forecast.bin"), F); write(joinpath(dir, "shares.bin"), S)
        fc = zone_forecast(dir, [1, 2], 18)
        @test fc(144) == Dict((1, 2, 1) => 2.0)
        @test isempty(fc(143))
    end
    ex = exact_forecast([(1435, 1, 2, 9.0), (1440, 2, 1, 9.0), (1441, 2, 1, 9.0)], 18)
    @test ex(144) == Dict((1, 2, 144) => 1.0, (2, 1, 1) => 2.0)
end
