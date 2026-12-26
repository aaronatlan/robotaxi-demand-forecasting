# Value of an idle car, learned from simulated days instead of read in the LP.
#
# U(state, w) = what a car that is idle now earns over the next w minutes (fares minus wear, spread over the
# trips). The model is a LightGBM regression, trained by scripts/train_value.py on days of 2025. The same
# function computes its inputs when the days are recorded and when a car is chosen.

const VALUE_INPUTS = ["window", "slot", "zone", "charge", "demand_zone", "demand_near", "demand_city",
                      "cars_zone", "cars_near", "cars_idle", "fare_zone"]
const VALUE_WINDOW = 180             # minutes

struct Tree
    feature::Vector{Int}; threshold::Vector{Float64}; left::Vector{Int}; right::Vector{Int}; leaf::Vector{Float64}
end

# Reads the text file of a LightGBM model with numeric inputs only
function load_trees(file)
    trees = Tree[]
    for block in split(read(file, String), "\nTree=")[2:end]
        kv = Dict(split(l, "="; limit = 2) for l in split(block, "\n") if occursin("=", l))
        kv["num_cat"] == "0" || error("categorical splits are not supported")
        nums(T, k) = parse.(T, split(get(kv, k, "")))
        push!(trees, Tree(nums(Int, "split_feature") .+ 1, nums(Float64, "threshold"), nums(Int, "left_child"),
                          nums(Int, "right_child"), nums(Float64, "leaf_value")))
    end
    return trees
end

function predict(trees::Vector{Tree}, x)
    s = 0.0
    for t in trees
        n = isempty(t.feature) ? -1 : 0                  # node >= 0: split, node < 0: leaf -node-1
        while n >= 0
            n = x[t.feature[n+1]] <= t.threshold[n+1] ? t.left[n+1] : t.right[n+1]
        end
        s += t.leaf[-n]
    end
    return s
end

# What the inputs need and that only changes every slot or never
struct ValueTables
    near::Dict{Int,Vector{Int}}      # zones within 10 minutes, itself included
    fare::Matrix{Float64}            # mean fare from zone (row) in slot (column)
end

function ValueTables(inst)
    near = Dict(z => [y for y in inst.zones if y == z || inst.tau_min[(y, z)] <= 10] for z in inst.zones)
    num = zeros(maximum(inst.zones), inst.T); den = copy(num)
    for ((o, d, t), x) in inst.D
        num[o, t] += x * inst.f[(o, d, t)]; den[o, t] += x
    end
    all_day = sum(num; dims = 2) ./ max.(sum(den; dims = 2), 1e-9)
    return ValueTables(near, ifelse.(den .> 0, num ./ max.(den, 1e-9), all_day))
end

# Expected requests by zone and relative slot of the horizon
function zone_rates(inst, D, t0, H)
    r = zeros(maximum(inst.zones), H)
    for ((o, _, t), x) in D
        h = mod(t - t0, inst.T) + 1
        h <= H && (r[o, h] += x)
    end
    return r
end

# Cars idle in each zone, and cars idle or on their way there within 30 minutes
function car_counts(cars, nz, now)
    idle, soon = zeros(Int, nz), zeros(Int, nz)
    for c in cars
        c.state === :idle && (idle[c.zone] += 1; soon[c.zone] += 1)
        (c.state === :serving || c.state === :repo) && c.until <= now + 30 && (soon[c.dest] += 1)
    end
    return idle, soon
end

# Inputs for a car free in `zone` in `delay` minutes, over the next `window` minutes from then
function value_inputs(inst, vt::ValueTables, rates, counts, now, delay, zone, soc, window)
    H = size(rates, 2)
    m = div(1440, inst.T)                                # minutes per slot
    h = min(div(mod(now, m) + delay, m) + 1, H - 5)    # the next hour of the forecast from the arrival
    hour(z) = sum(@view rates[z, h:h+5])
    idle, soon = counts
    near = vt.near[zone]
    t = div(mod(now + delay, 1440), m) + 1
    return (Float64(window), Float64(t), Float64(zone), soc, hour(zone), sum(hour, near), sum(@view rates[:, h:h+5]),
            Float64(soon[zone]), Float64(sum(soon[z] for z in near)), Float64(sum(idle)), vt.fare[zone, t])
end

# Income of a car between a and b, from its trips (start, end, net income) spread evenly over their duration
income(trips, a, b) = sum((max(min(b, e) - max(a, s), 0) / (e - s) * x for (s, e, x) in trips); init = 0.0)
