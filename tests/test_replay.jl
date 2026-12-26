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

@testset "Choice of the car and of the riders" begin
    reqs = draws(1)
    sim(; kw...) = simulate_rolling_once(inst, rule, RollParams(; H = 2, kw...), V, 1; optimizer = hi, requests = reqs)
    for mode in (:value, :select)
        r = sim(dispatch = mode, midnight = day_value(inst, V))
        @test r.demand == count(x -> x[1] >= 1440, reqs)      # same riders
        @test mode === :select || r.refused == 0              # :value never refuses a rider a car could serve
        @test r.served + r.refused <= r.demand
        for t in 1:inst.T
            @test r.slots.serving[t] + r.slots.repo[t] + r.slots.charging[t] + r.slots.waiting[t] ≈ inst.N
        end
    end
    @test sim().refused == 0

    # interpolation: middle of level 2 gives the value of level 2, the edge between 2 and 3 their mean
    W = Dict((o, h, b) => 10.0b for o in inst.zones for h in 1:2 for b in 1:inst.L)
    v(x) = car_value(inst, RollParams(H = 2), V, W, 1, inst.zones[1], 1, x * inst.dE)
    @test v(1.5) ≈ 20 && v(2.0) ≈ 25 && v(0.0) ≈ 10 && v(Float64(inst.L)) ≈ 10inst.L

    # the correction applies after slot 1 of tomorrow only
    c = RollParams(midnight = 100.0); z = inst.zones[1]; T = inst.T
    @test end_value(c, V, T, z, T, 1) == V[(z, T, 1)] && end_value(c, V, T, z, T + 1, 1) == V[(z, 1, 1)]
    @test end_value(c, V, T, z, T + 2, 1) == V[(z, 2, 1)] - 100
end

@testset "Values of the cars have the right sign" begin
    # one more car at a node, computed by solving the LP again, against the dual
    taus, Dt = serve_tau(inst, rp), demand_by_slot(inst)
    m, v = build_base_model(with_tau(inst, taus); optimizer = HiGHS.Optimizer, silent = true)
    optimize!(m); full = objective_value(m); λ = shadow_price(m[:fleet])
    @test day_value(inst, V) <= λ + 1e-6
    for o in inst.zones, t in 2:inst.T-1, b in 1:inst.L       # waiting is free: a car never gains value by waiting
        @test V[(o, t, b)] >= V[(o, t + 1, b)] - 1e-6
    end
    for o in inst.zones, b in 1:inst.L
        @test V[(o, 1, b)] >= V[(o, 2, b)] - λ - 1e-6
    end
end

@testset "Learned values" begin
    # recording must not change the simulation, and the income of all cars must add up
    reqs = draws(1); rec = []
    a = simulate_rolling_once(inst, rule, rp, V, 1; optimizer = hi, requests = reqs)
    b = simulate_rolling_once(inst, rule, rp, V, 1; optimizer = hi, requests = reqs, record = rec)
    @test a.profit == b.profit && a.served == b.served
    @test !isempty(rec) && all(length(r) == length(VALUE_INPUTS) + 1 for r in rec)
    @test income([(0, 10, 20.0), (30, 40, 10.0)], 5, 35) ≈ 15
    # a tree: x1 <= 1 ? 5 : (x2 <= 0 ? 7 : 9)
    tr = [Tree([1, 2], [1.0, 0.0], [-1, -2], [1, -3], [5.0, 7.0, 9.0]), Tree(Int[], Float64[], Int[], Int[], [1.0])]
    @test predict(tr, (0.0, 0.0)) == 6 && predict(tr, (2.0, 0.0)) == 8 && predict(tr, (2.0, 1.0)) == 10
    # constant value: every rider brings its fare, nobody is refused
    c = simulate_rolling_once(inst, rule, RollParams(H = 2, dispatch = :select), V, 1; optimizer = hi, requests = reqs,
                              model = [Tree(Int[], Float64[], Int[], Int[], [3.0])])
    @test c.refused == 0 && c.demand == a.demand
end
