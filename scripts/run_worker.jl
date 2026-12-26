# Runs a list of simulated days. Called by rtd/simulate.py; one Gurobi thread per process.
# Lines of the job file: key, folder of the day, policy, weekday
# Suffixes of a policy: _norepo (empty drives to depots only),
# _value (best car for each rider), _select (same, may refuse a rider),
# _learned and _learnedselect (same with learned values), 50 at the end: learned values with weight 0.5,
# _record (current policy, writes what idle cars earn)
const ROOT = normpath(joinpath(@__DIR__, ".."))
for f in ("model_base", "benchmarks", "rolling", "replay")
    include(joinpath(ROOT, "engine", "$f.jl"))
end
using Gurobi, Serialization
const ENV_GRB = Gurobi.Env()
grb() = Gurobi.Optimizer(ENV_GRB)
const TABLES = joinpath(ROOT, "data", "tables")
const BASE = load_instance(joinpath(ROOT, "data", "reference"), Params(N = 150.0))

# Instance and end-of-horizon values of a weekday, computed once and shared
function weekday(k)
    inst = weekday_instance(BASE, CSV.read(joinpath(TABLES, "dow_$k.csv"), DataFrame))
    file = joinpath(TABLES, "V_signed_$k.jls")
    if !isfile(file)
        V, _ = terminal_values(inst, RollParams(); optimizer = grb)
        tmp = "$file.$(getpid())"
        serialize(tmp, V); mv(tmp, file; force = true)
    end
    return inst, deserialize(file)
end

function run_job(key, dir, policy, dow, out)
    inst, V = weekday(dow)
    rp = RollParams(reposition = !endswith(policy, "_norepo"),
                    dispatch = occursin(r"_(value|learned)(50)?$", policy) ? :value : occursin(r"select(50)?$", policy) ? :select : :nearest,
                    theta = endswith(policy, "50") ? 0.5 : 1.0,
                    midnight = day_value(inst, V))
    reqs = read_requests(joinpath(dir, "requests.csv"))
    fc = startswith(policy, "exact") ? exact_forecast(reqs, rp.H) : zone_forecast(dir, inst.zones, rp.H)
    rec = endswith(policy, "_record") ? [] : nothing
    r = simulate_rolling_once(inst, RuleParams(), rp, V, 1; optimizer = grb, requests = reqs, forecast = fc,
                               model = occursin("_learned", policy) ? load_trees(joinpath(ROOT, "data", "models", "value.txt")) : nothing,
                               record = rec)
    rec === nothing || write(joinpath(out, "$key.bin"), Float32[x for row in rec for x in row])
    row = DataFrame([(; day = split(key, "_")[1], policy, r.profit, r.revenue, r.wear, r.electricity, r.served, r.demand, r.empty_km, r.lp_time, r.refused)])
    file = joinpath(out, "$key.csv")
    CSV.write("$file.part", row); mv("$file.part", file; force = true)
    println(key, "  ", round(r.profit)); flush(stdout)
end

if ARGS[1] == "values"
    foreach(k -> weekday(parse(Int, k)), ARGS[2:end])
else
    for line in eachline(ARGS[1])
        key, dir, policy, dow = split(line, '\t')
        run_job(key, dir, policy, parse(Int, dow), ARGS[2])
    end
end
