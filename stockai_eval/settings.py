"""The numbers docs/evaluation_plan.md fixes. Changing one after a result was seen ends the test."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    name: str
    folder: str             # under evaluation_runs; the cap covers everything spent in it
    dates: int
    tickers: int
    cap: float              # US dollars
    weekly: bool            # only on the last trading day of a week


# Stage 3 is not here: its cap and number of repeats are decided after Stage 2.
PILOT = Stage("pilot", "pilot", dates=1, tickers=5, cap=6.0, weekly=False)
STAGE2 = Stage("2", "eval1", dates=4, tickers=20, cap=70.0, weekly=True)
STAGES = {stage.name: stage for stage in (PILOT, STAGE2)}

REPEATS = 3
ATTEMPTS = 3                        # a failed run is retried up to twice
LAST_START = "23:30"                # no new case starts later
CLOSE_DELAY_MINUTES = 30            # after the market's close, before its bars are read

CALLS_PER_CASE = 54                 # three runs of about 17 calls, and three single calls
CASE_COST = (0.69, 0.82)            # US dollars: at the average and at the highest measured run

PRIMARY_DAYS, SECONDARY_DAYS = 21, 63
COST_PER_BUY = 0.0020
FULL_DATES, FEWEST_DATES = 52, 40
MULTIPLIER = 3.29                   # for FULL_DATES; docs/evaluation_support/calib.py for fewer
MEAN_BLOCK, RESAMPLES = 8, 10_000
MIN_BUYS, MAX_DROPPED = 50, 0.10
USEFUL_GAIN = 0.0025
