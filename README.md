# Forecasting demand for a robotaxi fleet

Does a better demand forecast make an electric robotaxi fleet more profitable? This project forecasts ride requests by zone in Manhattan, feeds the forecast to a linear program that repositions and charges the cars every 10 minutes, and measures the profit on real days that the model has never seen.

**Status:** work in progress. No result yet.

## Starting point

The fleet model, the simulator and the rolling-horizon policy in `engine/` come from [robotaxi-fleet-optimization](https://github.com/aaronatlan/robotaxi-fleet-optimization), a term project for MIT 15.C57 by Solal Abitbol, Ismail Ameur and Aaron Atlan. The forecasting work is by Aaron Atlan.
