# The copied engine must give the results of the original project (N = 150, seed 1).
# Reference: the original project's own run of December 6, 2026 (Julia 1.13.1). The per-seed values published in
# its repository come from another run, with other random riders for the same seeds. Means over 5 seeds agree:
# rolling horizon +18.2% over the threshold rule here, +18.3% published.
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

@testset "Original run, N = 150, seed 1" begin
    r = simulate_once(inst, rule, 1, nothing)
    println("threshold rule: ", r.profit)
    @test isapprox(r.profit, 130607; atol = 1)
    V, _ = terminal_values(inst, rp; optimizer = grb, legacy = true)
    x = simulate_rolling_once(inst, rule, rp, V, 1; optimizer = grb)
    println("rolling horizon: ", x.profit, "  requests: ", x.demand, "  LP seconds: ", x.lp_time)
    @test x.demand == 8039
    @test isapprox(x.profit, 150690; rtol = 0.005)
end
