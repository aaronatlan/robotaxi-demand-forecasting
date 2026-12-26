"""Downloads the weather forecasts and the event permits, up to the end of the validation period."""

from datetime import date, timedelta

from rtd.context import fetch
from rtd.splits import TEST_START, TRAIN_START

fetch(TRAIN_START, TEST_START - timedelta(days=1))
