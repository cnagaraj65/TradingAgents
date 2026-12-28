# Evaluation plan: does TradingAgents v0.7.1 add anything?

Written 2026-12-27, changed the same day to three stages. No paid LLM call was made to write it.

**Status: Stage 1 (build and test with fake data) is approved. The pilot, Stage 2 and Stage 3 are not.**

## Summary

- **The test cannot be run on past dates today.** The configured models have training data to
  October 2026. That leaves 16 usable decision days for the 21-day outcome, all inside about one
  independent window, and none for the 63-day outcome.
- **So live paper decisions are logged instead:** one date a week for 52 weeks, 20 tickers a date, scored
  once against the pass mark in section 7.
- **It runs in three stages, each approved separately.** Stage 2 is four weeks long, costs at most $70, looks at
  no price outcome, and stops the whole test if the system is inconsistent, almost never buys, or
  mostly repeats what a single LLM call says.
- **Haiku 5.5 or Sonnet 5.6 may be retired before the test ends.** Anthropic promises them only until
  2027-10-07 and 2027-12-21. A 52-week test that starts in January 2027 ends after both dates. If either goes,
  the test stops there, possibly without a verdict.
- **The test can only find a large benefit.** With 52 dates it reliably detects an average gain of
  about 0.75% to 1.0% per 21 trading days over SPY. A smaller real benefit would probably be reported as a fail.

## 1. Stages

**Approving one stage does not approve the next.** Nothing is scheduled at any stage unless you ask for it.

| Stage | What runs | Paid calls | Cap | Ends with |
|---|---|---|---|---|
| 1. Build | Logger and scorer, tested with fake data | None | $0 | I stop and show you |
| 1. Pilot, after your yes | 1 date, 5 tickers, three repeats | about 270 | **$6** | I stop and show you |
| 2. Consistency | 4 weekly dates, 20 tickers each, three repeats | about 4,320 | **$70** | The stop signs below |
| 3. The rest | The remaining 48 weekly dates | depends on the repeats | set when you approve it | The result |

**Pilot.** One live date and the first 5 tickers in that date's draw. It checks that logging works, that all three
repeats get the same data but work independently, and what a case costs. Pilot cases never count in the result.

### Stage 2: stop signs

These marks are fixed now. They are checked once, after the fourth date. **The whole test stops if any of them is
true.** With so few cases they are rough stop signs, not proof, so the report shows the counts behind every one.

| | Stop if | Counted as |
|---|---|---|
| a | Of the cases where at least one repeat says buy, all three say buy in **fewer than half** | Cases. The rating and the verdict are judged separately, and either one can stop the test. |
| b | The Python verdict is a buy in **fewer than 5%** of cases | The average over the three repeats: fewer than 12 buys in 240 runs. At 5%, 1,040 cases give only about 52 buys, barely the minimum of 50. |
| c | The full system and the single call agree on buy or not buy in **more than 90%** of cases, **and** in **more than half** of the cases where either says buy | Pairs: repeat 1 with single call 1, and so on, so 240 pairs. Like is compared with like: the agents' rating with the single call's rating, and the Python verdict with the single call's verdict after the same Python rules (`rules_verdict`). Both are shown, and either one can stop the test. |

- Exactly half, exactly 5% and exactly 90% do not stop the test.
- For mark c, the single call's own entry, stop and target go through the same trend, stop, reward-to-risk and earnings rules.
  It has no debate agents and no fact check, so vetoes and fact checks affect only the full system's verdict.
- Mark c was corrected on 2026-12-27, before any evaluation run or result. It first compared the Python verdict with the single
  call's plain rating, which would have counted the effect of the rules as a difference between the systems.
- If a share has no cases to count, it is shown as "no cases" and cannot stop the test. If nothing is ever a buy, mark b stops it.
- **No price outcome is looked at in Stage 2.** The report is built without any outcome code, and the scorer is
  a separate command that refuses to run before the last window closes. Four weekly dates also end before the
  first 21-day window does, so the system's own memory has nothing to settle yet.
- These marks look only at the decisions, never at returns. They therefore do not raise the chance of a false pass in Stage 3.

### Stage 3: what you get before deciding

- **Cost with one repeat and with three**, from the pilot's and Stage 2's measured cost.
- **The smallest detectable gain with one repeat and with three.** I will repeat the noise measurement of section 7
  on the same past weeks, with buy decisions that disagree between repeats as often as Stage 2's did.
- A first rough guess, to be replaced by those numbers: 48 weeks cost about $660 with three repeats and about $280 with one.
  One repeat gives no agreement figures and a noisier score.

**Stage 2 cases count towards the 52 weeks only if the frozen version has not changed.** The logger stores a
fingerprint of the code, the settings and the library versions, and refuses a date whose fingerprint differs. If anything
must change, Stage 3 starts again at 52 dates. If you choose one repeat, only repeat 1 of the Stage 2 cases counts,
so that every date is measured the same way.

## 2. Test dates

A date counts only if it is after the training data cutoff of every model used. Anthropic gives cutoffs
by month, so the first usable date is the first day of the next month.

| Model | Reliable knowledge cutoff | Training data cutoff | Source |
|---|---|---|---|
| Sonnet 5.6 (deep tier, configured) | Oct 2026 | **Oct 2026** | [Models overview](https://platform.claude.com/docs/en/models/overview) |
| Haiku 5.5 (quick tier, configured) | Jun 2026 | **Jun 2026** | [Models overview](https://platform.claude.com/docs/en/models/overview) |
| Sonnet 5.5 | Jun 2026 | **Jun 2026** | [Sonnet 5.5](https://platform.claude.com/docs/en/models/sonnet-5-5/overview) |
| Sonnet 5 | Jan 2026 | **Jan 2026** | [Sonnet 5](https://platform.claude.com/docs/en/models/sonnet-5/overview) |
| Sonnet 4.6 | Aug 2025 | **Jan 2026** | [Sonnet 4.6](https://platform.claude.com/docs/en/models/sonnet-4-6/overview) |
| Haiku 4.5 | Feb 2025 | **Jul 2025** | [Haiku 4.5](https://platform.claude.com/docs/en/models/haiku-4-5/overview) |

Pages read 2026-12-27. The later of the two cutoffs is used.

Usable dates, counted from actual SPY sessions to 2026-12-24. "Independent windows" is how many outcome
periods fit end to end without overlapping. That number limits the evidence more than the count of dates does.

| Option | Models (deep + quick) | First date | 21-day: weeks / independent windows | 63-day: weeks / independent windows |
|---|---|---|---|---|
| **A. Current system** | Sonnet 5.6 + Haiku 5.5 | 2026-11-01 | 4 / 1 | 0 / 0 |
| B1. Nearest older | Sonnet 5.5 + Haiku 5.5 | 2026-07-01 | 22 / 5 | 13 / 1 |
| B2. Older | Sonnet 5 + Haiku 4.5 | 2026-02-01 | 43 / 10 | 34 / 3 |
| B3. Oldest | Haiku 4.5 for both | 2025-08-01 | 70 / 16 | 61 / 5 |
| **C. Live logging (proposed)** | Sonnet 5.6 + Haiku 5.5 | after approval | 52 / about 12 | 52 / about 4 |

**What the older-model options would and would not show**

- B1 changes only the deep tier: 2 of the 17 calls in the measured run. Those two calls are the Research
  Manager and the Portfolio Manager, and the Portfolio Manager sets the rating. It is still a different system.
- B2 and B3 also change the analysts. The run measured in section 9 cost $0.118 and would cost
  about $0.46 at B2's prices, because Haiku 4.5 costs ten times as much as Haiku 5.5.
- **Any past date tests a reduced system, whatever the model.** For a past date the code withholds the
  company profile, insider trades and prediction markets. StockTwits serves only recent posts. The verdict's
  earnings rule is reported as NOT TESTED. A live date has all of these.

**Recommendation: C.** It tests the system you use, with its full inputs, and the outcomes do not exist yet,
so no model can know them. I do not recommend B1 as a substitute: 22 dates are too few for the pass mark.

## 3. Tickers

The list is rebuilt for each date by this rule, from data available on that date.

1. Take US common stocks that Polygon lists as active on the date (type `CS`, queried with `date=`).
2. Keep those with a close of at least $5 and at least 221 daily bars, which the trend rule needs.
3. Rank by median daily dollar volume over the last 60 sessions. Where a company has two share classes,
   keep the more traded one, matched by CIK.
4. Keep the top 200.
5. Sort those by SHA-256 of `YYYY-MM-DD|TICKER` and take the first 20.

Step 5 is a reproducible random draw. It avoids testing the same few very large technology stocks every week.
No ticker is added, removed or swapped by hand. A stock that is later delisted stays in the results.

## 4. Arms

Each date has 20 equal slots, one per ticker. A slot holds the stock if the arm says buy and SPY if it does not.

| Arm | Buys when |
|---|---|
| 1. SPY | Never. Every slot stays in SPY. |
| 2. Trend rule | The close is above its 50-day and 200-day averages, and the 200-day average is not lower than 21 sessions ago. |
| 3. One LLM call | One Sonnet 5.6 call rates the stock Buy or Overweight. The prompt is in the appendix. |
| 4a. Full system, agents' rating | `original_rating` is Buy or Overweight. |
| 4b. Full system, Python verdict | `verdict.verdict` is Buy or Overweight. |

- Hold, Underweight, Sell, No trade and REVIEW all mean "do not buy". REVIEW is counted, not dropped.
- The trend rule is the same test as the verdict's rule 1, with the limits already in `stockai_config.py`.
  So the verdict can only buy stocks that arm 2 also buys. Comparing 4b with arm 2 asks whether the agents
  and the other rules pick the better ones among them.
- Arm 3 gets the raw tool outputs that repeat 1 of the full system received, not the analysts' reports.
- Ratings and verdicts are read from the state log. The memory log and `summarize()` hold the rating after
  the fact check, not the Python verdict, so they cannot be used for scoring.
- Every blocked buy is reported: each time the agents say buy and the verdict does not, the report lists every rule that failed,
  every accepted veto, every data conflict, and any veto or trend test that could not be read. It also counts how often each
  was the only thing in the way.
- All vetoes, warnings and data conflicts are counted, including those on stocks the agents did not want to buy.
- Arm 3's levels are passed through the same Python rules. The result, `rules_verdict`, is what the Python verdict is
  compared with in mark c and in the pass mark.
- Reported for information only: the average outcome for each of the five ratings.

## 5. Repeats

Each LLM case runs three times, with run ids `eval1-r1`, `eval1-r2` and `eval1-r3`.

- **A separate run id is not enough.** Checkpoints are keyed by ticker, date and settings, not by run id. If
  repeat 1 failed part-way, repeat 2 would resume from its reports and the two would agree falsely. Each
  repeat therefore also gets its own `data_cache_dir`.
- Vendor responses are recorded on first fetch and served to all three repeats, so differences come from
  the models and not from news arriving between runs. A request that only one repeat makes, such as another news
  window, is fetched when it is made, a few minutes later at most.
- Each repeat keeps its own memory log. Memory stays on, as in normal use.
- An arm's score for a case is the average over its three repeats. A majority vote is not used, because that
  would be a different system.

Agreement is reported for the rating, the verdict and arm 3: the share of cases where all three give the same
answer, the share where all three agree on buy or not buy, and Fleiss' kappa.

## 6. Outcomes

- **Prices:** Polygon's unadjusted closes, with its dividends and splits applied by the scorer.
- **Entry:** the first close after the decision date.
- **Exit:** the close 21 sessions after entry (primary) and 63 sessions after entry (secondary).
- **Return:** the stock's total return minus SPY's over the same sessions, dividends included for both.
- **Cost:** 0.20% per buy, for the round trip out of SPY and back. The result is also shown at 0.40%.
- **`holding_period_days` is set to 21**, not the default of 5. The package supports one period per run, so
  a separate scorer calculates both periods from prices. The package's own scores are rounded to 0.1 point
  and leave out costs.
- **A stock that is delisted during the window** exits at its last close and the money goes back to SPY. It is listed. Polygon
  may date a delisting up to seven days after the last trade. A missing price without a delisting date is reported as missing and the case is dropped.
- LLM cost is reported separately in dollars. It is not taken off the returns, because its effect depends
  on account size.
- Not tested: the agents' own entry, stop and target levels as a trade plan, and position size.

## 7. Pass mark and sample size

**Sample: 52 weekly dates, 20 tickers each: 1,040 cases, 3,120 full runs.** The date is the last trading
session of each week, run that evening.

**The rating and the verdict are judged separately. Each passes only if all of these hold at 21 days:**

1. Its average gain over SPY, after costs, has an interval wholly above zero.
2. Its average gain over the trend rule has an interval wholly above zero.
3. Its average gain over the single LLM call has an interval wholly above zero. Like is compared with like: the agents'
   rating with the single call's rating, and the Python verdict with the single call's verdict after the same Python
   rules (`rules_verdict`).
4. It made at least 50 buys, counted as the average over the three repeats.
5. No more than 10% of cases were dropped.

The verdict's gain over the single call's plain rating is also shown, for information only. It cannot pass or fail anything.

Condition 3 was changed on 2026-12-27, before any evaluation run or result. It first compared both the rating and the
verdict with the single call's plain rating. No other condition or number changed. **With this change the pass mark and the
stop signs in section 1 are final.** If a problem is found with one, it is reported and nothing is changed without a decision.

Anything else is a **fail**. A fail is described as one of two kinds:

- "No useful benefit": the interval against SPY lies wholly below +0.25% per 21 days.
- "Not shown": any other fail.

The 63-day result cannot turn a fail into a pass. If 21 days passes and the 63-day average is negative,
the report says "pass at 21 days, not confirmed at 63".

**The interval**

- Average the 20 slots to get one number per date. Resample whole dates in blocks, with a mean block of
  8 dates and 10,000 resamples. Tickers on the same date stay together.
- The interval is the average plus or minus **3.29** bootstrap standard errors.
- Repeat with resampling by ticker instead of by date, using the same multiplier. The wider interval decides.

**Why 3.29 and not the usual 1.96.** A 21-session outcome started each week overlaps its neighbours. I
simulated a worthless system with that overlap. An ordinary 95% block bootstrap interval passed it about 10%
of the time per comparison with 52 dates, against the 2.5% it claims. A multiplier of 3.29 brings that to
2.5%. The rating and the verdict give two chances to pass, so the overall chance of a false pass is at most
about 5%.

**Why 52 dates.** I measured the noise on 193 weekly dates before November 2026, using this ticker rule and
two stand-ins for the arms: the trend rule and random picks. I looked only at spread, not at any arm's average.
This is the smallest true gain, per 21 sessions averaged over all 20 slots, that would be found 80% of the time:

| Weekly dates | Multiplier | Against SPY | Against the trend rule |
|---|---|---|---|
| 26 | 4.58 | 1.2% to 1.5% | 0.7% to 1.4% |
| **52** | **3.29** | **0.75% to 1.0%** | **0.45% to 0.95%** |
| 104 | 2.70 | 0.5% to 0.65% | 0.3% to 0.6% |

- About 40% of slots were buys under the trend rule. At that rate, 0.75% to 1.0% per slot means each buy must
  beat SPY by roughly 2% to 2.5% in a month. That is a large edge.
- 52 dates is a compromise. 26 can find only an implausible edge, and 104 takes two years.
- More tickers help little. Going from 20 to 40 doubles the cost and cuts the noise by 10% to 25%.
- The 63-day interval will not be reliable with 52 dates, since only about four windows are independent. It is
  shown as a description.

**Fixed rules for problems**

- **A run must start and finish on its own date**, by this computer's clock. After midnight it counts as past-dated and
  loses the company profile, insider trades, prediction markets and the earnings date. A run or single call that
  crosses midnight is dropped and listed. No new case starts after 23:30.
- A failed run is retried up to twice the same evening, and those attempts must also stay on the date.
- **A case is dropped for every arm if any part of it is missing**, so that all arms are compared on the same cases. Each
  dropped case is listed with its reason. A stock with no close for the decision date, or no entry price, is handled the same way.
- A missed week is not filled in later, because it would then be a past-date run. The test runs a week longer.
- If the test ends early, the multiplier is recalculated for the number of dates reached with
  `evaluation_support/calib.py`. Below 40 dates there is no verdict, only "incomplete".
- No outcomes are scored until the last 21-day window closes. Until then only failures, cost, agreement and
  blocked buys are looked at.

## 8. Metrics from BacktestKit

I read `C:\BacktestKit` with your permission and changed nothing. It can supply part of this.

| Need | Available? |
|---|---|
| Deflated Sharpe | Yes: `validate/deflated_sharpe.py`. It needs at least 30 daily returns and an explicit trial count. |
| Return over SPY as a daily curve | Yes: `validate/relative.py`, `excess_equity`. |
| Block resampling | Partly: `montecarlo.stationary_indices` can be reused. |
| Interval for this design | No. `paired_excess_bootstrap` assumes daily returns, and the kit has no correction for overlap. |
| Agreement, scoring by rating, 21 and 63-day outcomes | No. These need new code. |

Deflated Sharpe is not part of the pass mark and is not built in Stage 1. Using the kit's code needs a new permission, since
yours covers reading only. If you give it, the final report will use each arm's daily return over SPY, at
trial counts of 2 (rating and verdict) and 5 (all arms and outputs). The kit measures against zero skill and
estimates the spread between trials from the one curve it is given, so it is a cross-check and not proof.

## 9. Calls and cost

Measured on DELL on 2026-12-27, at commit `03b4a6a`: 17 calls, $0.118, 2.5 minutes. The two earlier logged
runs that day cost $0.147 and $0.196. The average is $0.153, and the estimate uses it.

| | Cases | Full runs | LLM calls | Estimated cost | At the highest measured run | Cap |
|---|---|---|---|---|---|---|
| Pilot | 5 | 15 | about 270 | about $3.50 | about $4 | **$6** |
| **Stage 2** | 80 | 240 | about 4,320 | **about $55** | about $66 | **$70** |
| Stage 3, three repeats | 960 | 2,880 | about 52,000 | about $660 | about $790 | not set |
| Stage 3, one repeat | 960 | 960 | about 17,000 | about $280 | about $320 | not set |

- The single LLM call is an estimate, not a measurement: about $0.23 a case for three repeats, assuming
  58,000 input tokens cached across the repeats and 2,500 output tokens each. The pilot will measure it.
- Up to 3,120 small Haiku calls for memory reflections are extra. I expect under $5 in total.
- Prices are from [Anthropic's pricing page](https://platform.claude.com/docs/en/about-claude/pricing), read 2026-12-27.
- **The caps are enforced in code.** Before each call the logger adds what has been spent, what is still in progress and an allowance
  for the new call. If that passes the cap, the call is not made, the run stops and I ask you. Stage 2 has little room at the highest
  measured cost, so it could stop at the cap before its fourth date.
- At the measured 2.5 to 4.5 minutes a run, a week's 60 runs take about 1 to 1.5 hours with the three
  repeats side by side.

## 10. Risks to the plan

- **Haiku 5.5 or Sonnet 5.6 may be retired before the test ends.** Anthropic commits to keep Haiku 5.5 until
  at least 2027-10-07 and Sonnet 5.6 until at
  least 2027-12-21 ([deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations)). A 52-week test starting in January 2027 ends after both
  dates. If either is retired, the test stops there and the rules for ending early apply. No other model is swapped in.
- **Code changes.** The app changed several times on 2026-12-27. The test must run from a tagged, separate copy
  that stays frozen for the year. You can keep changing the main copy, but the result applies to the tagged version.
- **One market period.** A pass covers one year of one market, not every market.
- **Inputs as they are now.** Reddit is off, and macro data is missing because no FRED key is set. Both stay
  that way for the test, unless you change them before the version is frozen.

## 11. Timing

At one date a week from January 2027, Stage 2 takes four weeks. If Stage 3 goes ahead, the 21-day result is due around
February 2028 and the 63-day result around April 2028. The result goes in `docs/evaluation_result.md`, and leads with
pass or fail, then each simpler arm, agreement and the intervals. Raw results are kept.

## Appendix: prompt for the single LLM call

Sent to `claude-sonnet-5-6` at its default effort, as in the full system, with structured output.

> You are an equity analyst. Today is {date}. Below is data on {ticker}, collected today. Using only this data,
> rate the stock for the next one to three months relative to SPY: Buy, Overweight, Hold, Underweight or Sell.
> Give an entry price, a stop price and a target price if you rate it Buy or Overweight. Give your reasons in at
> most 200 words. If data is missing, say so and do not guess it.
>
> {tool outputs}

Fields: `rating`, `entry`, `stop`, `target`, `reasons`.

## Appendix: commands

From the project folder, in the `tradingagents` environment. Only `run --spend` makes paid calls, and Stage 3 is not
built into it.

| Command | What it does |
|---|---|
| `python -m stockai_eval run --stage pilot` | Shows the calls, the cost and the cap. Runs nothing. |
| `python -m stockai_eval run --stage pilot --spend` | Logs the pilot, 30 minutes or more after the market closes. |
| `python -m stockai_eval run --stage 2 --spend` | Logs one Stage 2 date, on the last trading day of a week. |
| `python -m stockai_eval check --stage 2` | Agreement, blocked buys, dropped cases and cost. No outcomes. |
| `python -m stockai_eval score` | The final result. Refuses before the last window closes. |

Everything is written under `evaluation_runs/`, which git ignores.

## Appendix: supporting scripts

In `docs/evaluation_support/`: `fetch.py` downloads the prices and dated ticker lists, `noise.py` counts usable
dates and measures the noise, and `calib.py` calculates the multiplier: `calib.py SEED DATES`, run with seeds 1 and 2, higher value used.
