# Replay of a real day: real requests, and a forecast that changes every 10 minutes.
#
# Files of one simulation, written by scripts/export_day.py (measured day = day 2, the day before = warm-up):
#   requests.csv   minute (0 = midnight of day 1), o, d, fare; goes 3 hours past the end for the :exact forecast
#   forecast.bin   Float32, zone × horizon × issue slot (29 × 18 × 288): expected requests by origin
#   shares.bin     Float32, destination × origin × hour × day (29 × 29 × 24 × 3): shares of the destinations
# Tables of 2025, the same for every forecast (scripts/export_tables.py):
#   dow_K.csv      o, d, hour, rate (operator requests per slot), fare; K = 1 (Monday) .. 7

using CSV, DataFrames

const SLOT_MIN, SLOTS_DAY = 10, 144

# Fares for every pair and slot: mean of the hour, else mean of the pair, else mean of the origin
function complete_fares(zones, df)
    f = Dict{NTuple{3,Int},Float64}()
    hour = Dict((r.o, r.d, r.hour) => r.fare for r in eachrow(df))
    wmean(g) = sum(g.fare .* g.rate) / sum(g.rate)
    pair = Dict((k.o, k.d) => wmean(g) for (k, g) in pairs(groupby(df, [:o, :d])))
    orig = Dict(k.o => wmean(g) for (k, g) in pairs(groupby(df, :o)))
    for o in zones, d in zones, t in 1:SLOTS_DAY
        h = div(t - 1, 6)
        f[(o, d, t)] = get(hour, (o, d, h), get(pair, (o, d), get(orig, o, wmean(df))))
    end
    return f
end

# Reference instance with the demand and the fares of one weekday
function weekday_instance(base::Instance, df)
    D = Dict{NTuple{3,Int},Float64}()
    for r in eachrow(df), t in (6r.hour + 1):(6r.hour + 6)
        D[(r.o, r.d, t)] = r.rate
    end
    b = base
    return Instance(b.zones, b.T, b.L, b.dt, b.dE, b.q, b.eta, b.e, b.ckm, b.N, b.p, b.zk, b.M, b.P,
                    D, complete_fares(b.zones, df), b.tau, b.dist, b.tau_min)
end

read_requests(file) = [(Int(r.minute), Int(r.o), Int(r.d), Float64(r.fare)) for r in CSV.File(file)]

function zone_forecast(dir, zones, H)
    Z = length(zones)
    F = reshape(reinterpret(Float32, read(joinpath(dir, "forecast.bin"))), Z, H, 2SLOTS_DAY)
    S = reshape(reinterpret(Float32, read(joinpath(dir, "shares.bin"))), Z, Z, 24, 3)
    return function (a::Int)                     # a = absolute issue slot, 1..288
        D = Dict{NTuple{3,Int},Float64}()
        for h in 1:H
            abs0 = a + h - 2                     # absolute target slot, from 0
            t, day, hour = mod(abs0, SLOTS_DAY) + 1, div(abs0, SLOTS_DAY) + 1, div(mod(abs0, SLOTS_DAY), 6)
            for (i, o) in enumerate(zones), (j, d) in enumerate(zones)
                x = Float64(F[i, h, a]) * S[j, i, hour + 1, day]
                x > 1e-5 && (D[(o, d, t)] = x)
            end
        end
        return D
    end
end

# The requests that will really arrive, pair by pair. Not reachable: upper reference.
function exact_forecast(reqs, H)
    n = Dict{Int,Dict{NTuple{2,Int},Float64}}()
    for (m, o, d, _) in reqs
        x = get!(n, div(m, SLOT_MIN) + 1, Dict{NTuple{2,Int},Float64}())
        x[(o, d)] = get(x, (o, d), 0.0) + 1
    end
    return a -> Dict((o, d, mod1(s, SLOTS_DAY)) => x for s in a:a+H-1 for ((o, d), x) in get(n, s, Dict{NTuple{2,Int},Float64}()))
end
