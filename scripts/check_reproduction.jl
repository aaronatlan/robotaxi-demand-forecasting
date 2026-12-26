# The copied engine must give the published results of the original project (N = 150, seed 1).
# Usage: julia --project scripts/check_reproduction.jl      (about 10 minutes, needs Gurobi)
const ROOT = normpath(joinpath(@__DIR__, ".."))
for f in ("model_base", "benchmarks", "rolling")
    include(joinpath(ROOT, "engine", "$f.jl"))
end
using Gurobi, Test

const ENV_GRB = Gurobi.Env()
grb() = Gurobi.Optimizer(ENV_GRB)

inst = load_instance(joinpath(ROOT, "data", "reference"), Params(N = 150.0))
rule, rp = RuleParams(), RollParams()

@testset "Published results, N = 150, seed 1" begin
    r = simulate_once(inst, rule, 1, nothing)
    println("threshold rule: ", r.profit)
    @test isapprox(r.profit, 126959.62; atol = 0.01)
    V, _ = terminal_values(inst, rp; optimizer = grb)
    x = simulate_rolling_once(inst, rule, rp, V, 1; optimizer = grb)
    println("rolling horizon: ", x.profit, "  requests: ", x.demand, "  LP seconds: ", x.lp_time)
    @test x.demand == 7890
    @test isapprox(x.profit, 150389.02; rtol = 0.005)
end
