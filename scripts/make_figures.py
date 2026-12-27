"""Figures of the README, from the tables in results/ and, for the example day, from the downloaded trips."""

import json
from datetime import date

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rtd.context import load_context
from rtd.data import ROOT, SHARE, SLOTS
from rtd.evaluate import paired
from rtd.forecasts import DowMean, load_data
from rtd.models import GBDTForecaster

OUT, RESULTS = ROOT / "docs" / "img", ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, INK, GRAY, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
                     "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "figure.facecolor": "white"})


def finish(fig, ax, title, name):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=34)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=.15)


def legend(ax):
    ax.legend(loc="lower left", bbox_to_anchor=(-.01, 1.0), ncols=3, frameon=False, handlelength=1.4)


# 1. forecast error, week by week
r = pd.read_csv(RESULTS / "test_forecast.csv", parse_dates=["day"]).set_index("day")
w = r.resample("W-SUN", label="right").mean()
w.index -= pd.Timedelta(days=3)                                   # middle of the week
fig, ax = plt.subplots(figsize=(9, 3.9))
for c, name, color in (("dow", "Weekday average", ORANGE), ("adaptive", "Same, scaled by the last 3 hours", AQUA), ("gbdt", "LightGBM", BLUE)):
    ax.plot(w.index, w[c], color=color, lw=2, label=name, solid_capstyle="round")
ax.set_ylim(0); ax.grid(axis="x", visible=False)
ax.set_ylabel("Poisson deviance, weekly mean")
ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b"))
legend(ax)
finish(fig, ax, "Forecast error on the test period, May to October 2026", "forecast_error.png")

# 2. one day
D = date(2026, 9, 7)
data = load_data()
i, ahead = data.index[D], 6                                       # the forecast made one hour before
booster = lgb.Booster(model_file=ROOT / "config" / "model_final.txt")
start = json.loads((ROOT / "config" / "gbdt.json").read_text())["start"]
models = {"Weekday average": DowMean(data, 13), "LightGBM, one hour ahead": GBDTForecaster(data, load_context(data.days), booster, start)}


def an_hour_before(m):
    issued = [divmod(i * SLOTS + s - ahead, SLOTS) for s in range(SLOTS)]
    return np.array([m.predict(data.days[d], s + 1)[ahead].sum() / SHARE for d, s in issued])


fig, ax = plt.subplots(figsize=(9, 3.9))
hours = np.arange(SLOTS) / 6
ax.fill_between(hours, data.total[i].sum(axis=1), color=GRID, lw=0, label="Real trips")
for (name, m), color in zip(models.items(), (ORANGE, BLUE)):
    ax.plot(hours, an_hour_before(m), color=color, lw=2, label=name)
ax.set_ylim(0); ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 4), [f"{h}:00" for h in range(0, 25, 4)])
ax.grid(axis="x", visible=False); ax.set_ylabel("Trips in Manhattan, every 10 minutes")
ax.yaxis.set_major_formatter("{x:,.0f}")
legend(ax)
finish(fig, ax, "Labor Day 2026, a Monday that does not look like one", "labor_day.png")

# 3. what each kind of information is worth
val = pd.concat([pd.read_csv(RESULTS / f"dispatch_{f}.csv") for f in ("development", "references")])
test = pd.read_csv(RESULTS / "test_profit.csv")
lines = [("Repositioning idle cars\nagainst depot trips only (validation)", val, "dow", "dow_norepo"),
         ("Knowing every future request\n(validation, not achievable)", val, "exact", "dow"),
         ("Knowing the true demand level of every zone\n(validation, not achievable)", val, "ideal", "dow"),
         ("LightGBM forecast against weekday average\n(test, 28 days)", test, "gbdt", "dow")]
fig, ax = plt.subplots(figsize=(9, 3.6))
for y, (name, df, a, b) in enumerate(lines[::-1]):
    p, ref = paired(df, a, b), df[df.policy == "dow"].profit.mean() / 100
    print(name.replace("\n", " "), [round(x / ref, 2) for x in (p.mean, p.low, p.high)])
    ax.plot([p.low / ref, p.high / ref], [y, y], color=BLUE, lw=2, solid_capstyle="round")
    ax.plot(p.mean / ref, y, "o", color=BLUE, ms=9, mec="white", mew=2)
    ax.annotate(f"{p.mean / ref:+.2f}%", (p.high / ref, y), xytext=(10, 0), textcoords="offset points", va="center", fontweight="bold")
ax.axvline(0, color=GRAY, lw=1)
ax.set_yticks(range(4), [x[0] for x in lines[::-1]], color=INK); ax.set_ylim(-.5, 3.5); ax.set_xlim(-1, 8)
ax.grid(axis="y", visible=False); ax.xaxis.set_major_formatter("{x:.0f}%")
ax.set_xlabel("Change in daily profit, with 95% interval over days")
ax.set_title("What changes the profit of the fleet", loc="left", fontsize=13, fontweight="bold", pad=12)
fig.savefig(OUT / "profit.png", bbox_inches="tight", pad_inches=.15)
