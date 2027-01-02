# Round 4 pre-registration

Written and committed on 2027-01-02, before any round-4 test statistic was computed. At that point only column names,
date ranges and publication-timing notes of the round-4 data had been looked at. Later changes to this file are
listed at the end, with the reason.

## Why round 4 looks like this

Rounds 1-3 found no new tradable alpha; what survived were published effects (REPORT.md sections 1, 6 and 8). Section
8 showed that picking strategies by their recent performance does not pay after costs. Round 4 therefore fixes a small
set of hypotheses with a physical mechanism first, on public data that rounds 1-3 did not use, and then tests each one
once.

The organising picture is linear response. Dealer option hedging adds a restoring or anti-restoring force to the
price; the option market's implied variance is a response function that can be compared with realized fluctuations;
flows and positioning are external fields whose effect should be screened (reversed) over time.

* Restoring force. If dealers are net long gamma (GEX > 0) they sell into rallies and buy dips. In a Langevin picture
  this is a spring term -kappa x with kappa proportional to GEX divided by market depth, so volatility is damped and
  lag-1 return autocorrelation is negative. If dealers are net short gamma (GEX < 0) the sign of the term flips:
  volatility is amplified and returns trend.
* Effective temperature. In equilibrium the fluctuation-dissipation theorem ties response to fluctuations. Implied
  variance (the price of response) above realized variance (the fluctuations) is a risk premium; its size should
  predict future market returns and the carry of short-volatility positions.
* External fields. ETF flows, futures positioning and put/call activity are demand shocks that are not about
  fundamentals. Their price effect should reverse.

## Data (compliant sources only)

All inputs are on disk under `data/clean/` (git-ignored). Terms and attribution: `DATA_LICENSES.md`.

| Series | File | Span | Known when |
|---|---|---|---|
| SqueezeMetrics GEX, DIX, S&P 500 close | `gex_dix_d.parquet` | 2011-05-02 to 2026-12-31 | DIX.csv updates about 18:10-19:00 ET on day t: use from the close of t+1 |
| Cboe VIX, VIX9D, VIX3M, VIX6M, VIX1Y, VVIX, SKEW, COR1M/3M/6M/1Y | `cboe_indices_d.parquet` | VIX and SKEW from 1990, VIX3M from 2009-09, COR from 2006 | use values of close t-1 for a trade at close t |
| Cboe put/call ratios | `cboe_putcall_d.parquet` | total from 1995-09, equity from 2003-10 | dated t, use from close t+1 |
| ETF NAV, shares, AUM, flows (State Street SPDR, ProShares, VanEck) | `etf_*_known_d.parquet` | SPY from 2003-12, SSO and SH from 2006, SVXY from 2011-10 | `*_known_d` already places the value of t on t+1; add nothing else |
| CFTC Commitments of Traders (legacy and TFF) | `cftc_cot_net_w.parquet` | S&P 500 non-commercial from 1986, TFF from 2006-06, VIX futures from 2004-08 | trade at the close of the first session after `avail_close` |
| Ken French daily MKT (excess), RF | `factors_d.parquet` | to 2026-10-30 | academic use, statistics only |

Not used: Yahoo Finance panels (`y3_*`, `yahoo_*`, `stk_*`, `etf_ret_d`, `etf_dollarvol_d`, the P2 library), Dukascopy,
Coinbase, and, until the owner decides on it, the Binance Vision crypto data.

Returns. The tradable return of an ETF is its NAV return from close to close. A market-on-close order fills near NAV
for these liquid funds; the cost table covers the gap. If an issuer file gives distributions, use total returns;
otherwise use price returns for the strategy and its benchmark alike and say so. Cash earns the French RF; for
2026-11 and 2026-12 the last RF value is carried forward.

## Costs and borrow (per side, one unit of notional)

| Instrument | Cost | Borrow for shorts |
|---|---|---|
| SPY | 1 bp | 0.25% a year |
| SPDR sector funds (XL*) | 2 bp | 0.5% a year |
| Other SPDR industry and country funds | 5 bp | 1% a year |
| SSO, SH, UPRO, TQQQ, SQQQ | 3 bp | 5% a year |
| SVXY | 5 bp | 5% a year |

Every net result is also shown at twice these costs, with its break-even cost.

## Primary tests

Two families. M tests check that the mechanism exists; they are not alpha claims. T tests are tradable rules. Holm's
correction is applied within each family at a family-wise level of 5%, one-sided in the stated direction.

Notation: r_t is the close-to-close return from t-1 to t. "Expanding" means estimated only on data before the decision
date. H_t = 1 if GEX_t is above its expanding median (at least 250 prior days), else 0.

### Mechanism family M

| ID | Hypothesis | Statistic | Sample |
|---|---|---|---|
| M1 | Dealer gamma damps volatility beyond what VIX and recent realized variance predict | Coefficient on the expanding percentile rank of GEX_{t-1} in a regression of log realized variance over t+1..t+21 (S&P 500 close from `gex_dix_d`) on log VIX_{t-1} and log realized variance over the past 1, 5 and 21 days; Newey-West t with 21 lags; predicted negative | 2012-05 to 2026-12 |
| M2 | Return autocorrelation is more negative when dealer gamma is high | c in r_{t+1} = a + b r_t + c r_t H_{t-1} + e; Newey-West t with 5 lags; predicted negative | 2012-05 to 2026-12 |
| M3 | Volatility rises when the monthly option expiry removes gamma | Mean of log(RV over the 5 sessions after the monthly expiry Friday / RV over the 5 sessions up to it), over all months; t from the monthly values; predicted positive. Secondary: larger when GEX before expiry is above its expanding median | 2011-06 to 2026-12 |

### Tradable family T

| ID | Rule | Primary statistic | Sample |
|---|---|---|---|
| T1 | Gamma sign rule on SPY. At the close of t hold -sign(r_t) (fade) if GEX_{t-1} > 0 and +sign(r_t) (follow) if GEX_{t-1} < 0, until the close of t+1 | Net Sharpe ratio of the daily long-short returns; Newey-West t | 2011-05 to 2026-12 |
| T2 | DIX timing. At each month-end close hold SPY for the next month if the 20-day mean of DIX up to t-1 is above its expanding median (at least 12 months), else cash | Alpha of the strategy's excess return on SPY's excess return; Newey-West t with 3 lags | 2012-06 to 2026-12 |
| T3 | Does GEX improve volatility management? Two volatility-managed SPY strategies with daily weights c / predicted variance, capped at 2, c set on an expanding window so the mean weight is 1: (a) predicted variance from the M1 regression without GEX, (b) with GEX | Sharpe ratio of (b) minus Sharpe ratio of (a); stationary bootstrap (mean block 21 days) p-value, Ledoit-Wolf style | 2013-05 to 2026-12 |
| T4 | Variance risk premium timing of the market. VRP = VIX²/12 minus the past-21-day realized variance of French MKT, at month end t-1. Expanding OLS of next-month MKT excess return on VRP (first 60 months training). Weight = forecast / (2 x expanding variance of monthly MKT), clipped to [0, 1.5] | Campbell-Thompson out-of-sample R² with Clark-West p-value; reported with the certainty-equivalent gain (risk aversion 2) over buy-and-hold | evaluation 1995-01 to 2026-10; post-publication part 2009-07 to 2026-10 must have the same sign |
| T5 | Term-structure timing of short volatility. Hold SVXY from the close of t to the close of t+1 if VIX3M_{t-1} / VIX_{t-1} > 1, else cash | Net Sharpe ratio of the rule minus that of buy-and-hold SVXY; stationary bootstrap p-value. Reported separately for 2011-10 to 2018-02-27 (SVXY at -1x) and from 2018-02-28 (-0.5x) | 2011-10 to 2026-12 |
| T6 | Implied correlation timing. Expanding OLS of next-month French MKT excess return on COR3M at month end t-1 (first 36 months training); predicted positive slope; weight rule as in T4 | Campbell-Thompson out-of-sample R² with Clark-West p-value | evaluation 2009-01 to 2026-10 |
| T7 | ETF flow reversal across SPDR sector and industry funds (the Select Sector SPDRs and the SPDR S&P industry funds in the State Street panel; no broad-market, style, country, bond or commodity funds). Every Friday close rank the funds with at least 60 days of data by their past-5-day flow / AUM from `etf_flow_known_d` and `etf_aum_known_d`; hold the bottom quintile long and the top quintile short, equal weights, for one week. Weeks with fewer than 10 eligible funds are cash | Net Sharpe ratio; Newey-West t | 2006-01 to 2026-12; post-publication part from 2021-07 must be positive |
| T8 | COT contrarian. z = (leveraged-fund net position in S&P 500 futures / open interest), standardized over the past 52 weeks. Hold SPY for the next week when z < 0, else cash; the position starts at the close of the first session after `avail_close` | Alpha on SPY with Newey-West t (4 lags) | 2007-06 to 2026-12 |
| T9 | Put/call contrarian. z = 10-day mean of the equity put/call ratio, standardized over the past 252 days, dated t-1. Hold SPY from the close of t to the close of t+5 when z > 0, else cash; overlapping positions are averaged | Alpha on SPY with Newey-West t (5 lags) | 2004-11 to 2026-12 |

### What counts as a result

A T rule is called promising only if all of these hold:

1. Holm-adjusted p < 0.05 for its primary statistic.
2. The effect has the predicted sign and at least half its full-sample size in each half of the evaluation sample, and
   in the post-publication part where one is named.
3. Net of twice the costs its Sharpe ratio (or alpha) is still positive.
4. It is not just market exposure: alpha on SPY (or on buy-and-hold SVXY for T5) is positive. Maximum drawdown, the
   worst day and skewness are reported next to the Sharpe ratio.

Nominal p < 0.05 without all four is called weak. Anything else is called not effective. All nine T results are
reported, whatever they show.

## Secondary and exploratory analyses (no claims)

Reported and labelled exploratory: T1 with SSO or UPRO; T1 with the expanding-median split H_t instead of the sign of
GEX; DIX at 60 days (the SqueezeMetrics horizon); the full VIX term structure (level, slope and curvature from
VIX9D, VIX, VIX3M and VIX6M) for SVXY; VVIX / VIX and SKEW; VIX1D / VIX and next-day realized variance (from 2022-05);
SPY's own flows and next-week SPY returns; VIX futures positioning and SVXY; an SVXY rule that holds only in expiry
weeks; the put/call test on French MKT from 1995.

## How the tests are run

* One agent per experiment group writes `experiments/X*_*.py` and `results/X*_*.json`; an independent agent re-checks
  it, re-implementing every primary statistic from the panels and testing the data timing (shifting signals one more
  day, placebo signals from the future).
* T1 decides on the day's own return at the close, which a real order can only approximate (closing orders are due
  before the last minutes). Its version delayed by one day (decide on r_t, hold from the close of t+1 to t+2) is
  reported next to it as a lower bound.
* Group X1: M1, M2, M3, T1, T2, T3. Group X2: T4, T5, T6. Group X3: T7, T8, T9.
* Public files hold statistics only: no daily or monthly series of GEX, DIX, Cboe indices, NAVs or strategy returns,
  and no figure that traces such a path. Those go to `data/private_results/`.
* Standard errors: Newey-West with the lags stated above. Bootstraps: stationary, mean block 21 days, 5,000 draws,
  fixed seed.

## Changes after registration

### 2027-01-02: clarifications, made before any round-4 test statistic was computed

These fill in details that the tables above leave open. They were fixed from column definitions, fund names and the
data reports only.

1. Returns. `etf_nav_d` is already on the current split basis, so NAV returns need no split adjustment. The issuer
   files carry no distributions, so strategy and benchmark returns are price returns. The last State Street NAV is
   2026-12-30. The strategy's excess return on day t+1 is w_t (r_{t+1} - RF_{t+1}) minus costs and borrow, where w_t
   is set at the close of t; leverage above 1 is financed at RF. Sharpe ratios use these net excess returns.
2. Series. The M tests use the S&P 500 close in `gex_dix_d`. The T tests use the NAV of the fund traded, except T4
   and T6, which use French MKT as stated above.
3. M1 and T3 regressors. Realized variance windows end at the close of t (sums of squared daily returns); GEX and VIX
   are dated t-1. Realized variances are floored at 1e-8 before taking logs. The percentile rank of GEX_{t-1} is taken
   among all GEX values dated up to t-1, with at least 250 of them.
4. T3. The regression is refitted at each month end on rows whose 21-day target window has ended. Predicted daily
   variance = exp(fitted log RV) / 21. c_t = 1 / (mean of 1 / predicted variance over all days up to t). Weight =
   min(2, c_t / predicted variance). The version with weights applied one day later is reported as a lower bound.
5. M3. The monthly expiry is the third Friday of the month, or the session before it when that Friday is not an NYSE
   session. The 5 sessions up to expiry include the expiry day. For the secondary split, GEX is taken from the session
   before expiry.
6. T1. The position is 0 when r_t or GEX_{t-1} is zero or missing. r_t is the SPY NAV return.
7. T2. The threshold is the median of all earlier values of the daily 20-day mean of DIX (values dated up to t-1, at
   least 252 of them).
8. Newey-West lags not given above: T1 5 lags; T5 alpha 5 lags; T7 4 lags (weekly); the Clark-West statistics of T4
   and T6 3 lags (monthly).
9. T4 and T6 timing. The decision is at the last session of each month. Inputs are dated at the session before it
   (VIX, COR3M, and the 21 French daily MKT returns that end there). The target is the French monthly MKT excess return
   of the next calendar month (`factors_m`). The prevailing-mean benchmark of the out-of-sample R² uses the same
   expanding window as the regression.
10. T7 universe, fixed from fund names: the 11 Select Sector SPDRs (XLB, XLC, XLE, XLF, XLI, XLK, XLP, XLRE, XLU, XLV,
    XLY) and the 18 SPDR S&P industry funds (KBE, KCE, KIE, KRE, XAR, XBI, XES, XHB, XHE, XHS, XME, XOP, XPH, XRT,
    XSD, XSW, XTL, XTN). Left out: the Premium Income versions, the Market Sector SPDRs launched in 2026-10, the Kensho
    thematic funds, XNTK, XITK and XLSR. Costs: XL* funds 2 bp and 0.5% a year borrow, the others 5 bp and 1%. The list
    holds only funds that exist today, so it has survivorship bias; this is reported as a limitation.
11. T7 signal. The sum of the five rows of `etf_flow_known_d` ending at the rebalance row, divided by
    `etf_aum_known_d` five rows earlier. All five flows must be present and the AUM positive. A fund is eligible once it
    has 60 rows with a known flow. Each side holds floor(N/5) funds. The primary test masks no flags (some flags, such
    as ROUND_TRIP, use later data). The rebalance day is the last session of each week.
12. T8. z uses the reports of the 364 days up to and including the report date (at least 40 reports). The position
    changes at each report, from the close of the first session after its `avail_close`; from 2026-12-14 reports come
    twice a week. Returns for the alpha regression are compounded over each holding window.
13. T9. The 10-day mean uses the last 10 available values; z uses the last 252 sessions (at least 200 values).
14. Bootstrap p-values are one-sided and centred: the share of draws in which the resampled statistic minus the
    full-sample statistic is at least the full-sample statistic. Seed 20270102. T3 also reports the Ledoit-Wolf (2008)
    HAC test.
15. Halves: the evaluation sample is split at its middle observation.

Disclosure. After registration, while column definitions were being checked, one number bearing on T8 was read: the
D3 data report (written on 2027-01-01, before this file) has a date-alignment check in which the weekly leveraged-fund
net position and the next week's SPY return have a correlation of 0.005. T8 is unchanged.
