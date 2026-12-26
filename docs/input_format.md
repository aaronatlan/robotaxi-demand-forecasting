# Input format

The forecasting and control code does not depend on New York. To use another fleet's data, produce these tables; only `rtd/data.py` knows the format of the source files.

**Requests**, one row per ride request, served or not:

| Column | Type | Meaning |
|---|---|---|
| `request_time` | timestamp, local time | when the rider asked for a car |
| `origin` | integer | zone of the pickup, 1 to Z |
| `destination` | integer | zone of the drop-off, 1 to Z |
| `fare` | number | price paid, in dollars |

**Zone pairs** (`od.csv`): `o`, `d`, `tau_min` (minutes), `tau` (10-minute slots, rounded up), `dist` (km).

**Zones** (`zones.csv`): `zone`, `name`, `pickups_per_day`.

**Electricity** (`prices.csv`): `t` (slot 1 to 144), `p` (dollars per kWh).

The New York data only contain completed trips. An operator that also logs the requests it could not serve has better data than this project.
