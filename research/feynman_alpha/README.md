# Feynman-diagram alpha: a diagrammatic expansion of expected returns

Research code for "use Feynman-diagram thinking to find stock-market alpha".

**Data terms.** The round 1-3 price panels (S&P 1500 stocks, ETFs, leveraged ETFs and the other round-3 instruments)
came from Yahoo Finance through the unofficial yfinance library. Yahoo's Terms of Service (section 2(d)) do not allow
automated collection. That code is now disabled (`src/data_terms.py`). Results built on these panels are provisional
until they are re-run on licensed data. No Yahoo data are redistributed here. Some round-3 checks also used
Dukascopy and Coinbase data without the written consent their terms require. Those numbers are marked `[CFD]` or
withdrawn (`report/REPORT.md`, section 6.2). Every source, its terms, its status and the attribution it needs are in
[DATA_LICENSES.md](DATA_LICENSES.md). The status of each file in `results/` is in
[results/data_provenance.json](results/data_provenance.json).

WRDS (CRSP/Compustat/IBES/TAQ) is needed for the stock-level validation step (see `report/` for the exact data
request). WRDS data are for academic, non-commercial research only, and the WRDS AI policy prohibits loading WRDS
data into LLM or generative AI tools (CRSP has no exception): compute on the WRDS Cloud or WRDS JupyterHub yourself
and export only aggregate results (`results/wrds_access_check.json` has the checked rules and sources).

**Round 4.** Twelve tests (3 mechanism tests and 9 tradable rules) registered before any round-4 test statistic was
computed ([report/PREREG_round4.md](report/PREREG_round4.md)), on SqueezeMetrics DIX/GEX, Cboe index closes and
put/call ratios, ETF issuers' NAV, share and AUM files, CFTC Commitments of Traders and Ken French factors, with no
Yahoo data. The scripts are `experiments/X1_dealer_gamma.py`, `X2_volatility_premia.py` and
`X3_flows_positioning.py`, and `X1V_verify.py` to `X3V_verify.py` re-implement them independently. The statistics are
in `results/X*.json`, the Holm correction and verdicts in `results/X_round4_summary.json`, and the write-up in
section 9 of [report/REPORT.md](report/REPORT.md). None of the 12 tests passed after the Holm correction.

## The dictionary

We expand the conditional mean `E[r_i(t+1) | past of all fields]` order by order, like a
perturbative series:

| QFT object | Market object | Example signal |
|---|---|---|
| propagator `G_ij(τ)` (2-point function) | lagged cross-covariance / impulse response | lead-lag between industries |
| self-propagator `G_ii` | own autocorrelation | reversal / momentum |
| Dyson resummation `(1-λA)^{-1}` | multi-hop shock propagation on an economic network A | 2-hop supply-chain momentum |
| retarded propagator with finite speed | n-hop shock arrives after n periods ("light cone") | `A^n r(t-n+1)` |
| 3-point vertex (connected) | genuinely nonlinear interaction, orthogonalized to main effects (Wick normal ordering) | lead-lag x volatility state, return x volume |
| amputated legs | pre-whitened / factor-residualized inputs | peer idiosyncratic return |
| tadpole (loop correction to the 1-point function) | fluctuations shifting the mean | idiosyncratic volatility, MAX |
| self-energy | "dressing" of own propagator by the bath (market, industry) | residual reversal vs industry momentum |
| RG flow / running coupling | how a predictive coefficient changes under coarse-graining in time or cross-section | horizon & aggregation scaling |
| broken detailed balance / entropy production | antisymmetric part of the lagged covariance `C(1) - C(1)'` | irreversibility as an efficiency thermometer; antisymmetric (beta-neutral) lead-lag |

## Layout

```
src/core.py              data loaders, rank/linear long-short weights, perf / factor alpha (NW t), turnover, IC, OOS R2
src/diagrams.py          rolling ridge propagator (parts: full/diag/offdiag/sym/anti), Dyson sum, Gaussian entropy production
src/data_terms.py        terms-of-use guards: disabled sources, do-not-fetch hosts, User-Agent, pacing
src/french.py            Ken French CSV parser
src/build_french.py      French library zips (downloaded by hand) -> data/clean/*.parquet
src/build_yahoo.py       Yahoo download disabled; --universe-only rebuilds the S&P 1500 list from Wikipedia
src/build_stocks.py      frozen Yahoo panels -> data/clean/stk_*.parquet
src/build_io_network.py  FF49 x FF49 supplier->customer flows from BEA Use tables 1997-2023 (file downloaded by hand)
experiments/             experiment scripts (E1-E8, R1-R5, N1-N16, P1-P4, X1-X3), their verifiers and audits (N*V,
                         N*A, OPENA, SCANA, P*V, V1-V4, X1V-X3V), data checks (D1V-D3V, D5V), two one-off checks
                         (leverage_rescan, sim_entropy_sharpe), helper modules and pilots/
results/                 JSON outputs + figures (aggregates only; status per file in data_provenance.json)
report/                  write-up
```

`data/` is not committed, and no third-party data are redistributed. To re-create the parts that can be re-created:

* French library: download the zips by hand from the library page, unzip them into `data/raw/french/unz/`, then run
  `python3 src/build_french.py`.
* BEA: download `AllTablesIO.zip` by hand from BEA, put `IOUse_Before_Redefinitions_PRO_1997-2023_Summary.xlsx` in
  `data/raw/other/bea_io/`, then run `python3 src/build_io_network.py`.
* JKP and OSAP: download the files into `data/raw/jkp/` and `data/raw/osap/`, then run `python3 src/build_extra.py`
  (it also needs the French momentum CSVs).
* Yahoo panels (`yahoo_*`, `stk_*`, `etf_ret_d`, `etf_dollarvol_d` and the round-3 `y3_*` price files): these cannot
  be re-created. The download is disabled, and the frozen local copies are not used for new work.
  `python3 src/build_yahoo.py --universe-only` rebuilds only the S&P 1500 list from Wikipedia. It needs
  `WIKI_USER_AGENT` in the environment (see DATA_LICENSES.md).

## Data inventory (`data/clean/`)

* `ind{49,30,17,12}_vw_d`, `ind49_ew_d`, `ind49_{vw,ew}_m`: French industry portfolio returns (decimal), daily 1926-07-01..2026-10-30, monthly to 2026-10. Use `core.industries(n, weight, freq, excess=True)`; `freq='w'` compounds to weekly (W-FRI).
* `ind49_nfirms_m`, `ind49_size_m`: number of firms and average firm size ($M) per industry (monthly). Industry market cap = product.
* `me_{vw,ew}_d` (size-sorted portfolios: deciles + quintiles + terciles), `sbm25_vw_d`, `sbm100_vw_d`, `sbm25_{nfirms,size}_d`.
* `factors_d`, `factors_m`: MKT(=Mkt-RF), SMB, HML, RMW, CMA (from 1963-07), UMD, STR, LTR, RF.
* `core.vix()`: Cboe VIX close 1990-01-02..2026-12-29 from `data/raw/cboe_indices/VIX_History.csv`. `core.cboe_csv(name)` reads the other Cboe index history files in that folder (VIX3M, VIX9D, VVIX, SKEW, BFLY, CNDR, PUT, BXM and the round-4 indices). Both stop at 2026-12-29 by default (`core.CBOE_ROUND3_END`), so round 1-3 inputs stay the same as long as Cboe does not revise older rows: `src/fetch_cboe_indices.py` overwrites these files in place, and `core.cboe_csv()` warns if a file no longer starts with the bytes of its round 1-3 copy (`core.CBOE_ROUND3_PREFIX`); `end=None` gives the whole file. One private copy under the Cboe website terms; not redistributed, only statistics are published.
* `io_ff49_flows.npz`: keys `industries` and `y1997`..`y2023`; `F[a,b]` = $ of FF industry a's output used by FF industry b. Coarse hand crosswalk; use table for year Y-2 when forming signals in year Y (Y-2 clipped to [1997, 2023]; pre-1999 use of 1997 table is a mild look-ahead on *fundamentals*, flag it).
* `stk_ret_d` (8050 x 1486, 1995-01-04..2026-12-29), `stk_dollarvol_d`, `stk_close_d`, `stk_hlrange_d`, `stk_universe.csv` (ticker, name, GICS sector, sub-industry, index). **Survivorship-biased** (current S&P 1500 members only; no delisted firms; membership is look-ahead). Treat all stock-level results as exploratory; they need CRSP validation. Source: Yahoo Finance via yfinance (frozen; results provisional, see Data terms above).

* `jkp_m`, `jkp_d` (date x 153 JKP US factors, capped value-weighted long-short returns, signed so the original paper's predicted direction is long; monthly 1926-01..2025-12, daily 1926-01-02..2025-12-31), `jkp_meta.csv` (direction), `jkp_themes_m` (13 theme portfolios). Source: jkpfactors.com (CC BY-NC 4.0, see attribution below).
* `osap_ls_m` (date x 212 Open Source Asset Pricing predictors, monthly long-short returns, original-paper method, decimal), `osap_ls_hold{1,3,6,12}_m` (holding-period variants), `osap_ls_liq20_m` (ME > NYSE 20th pct screen), `osap_signaldoc.csv` (SampleStartYear, SampleEndYear, publication Year, category, sign, original t-stat). Source: huggingface.co/datasets/OpenSourceAP/CrossSection (release 2026.10, CC BY 4.0, see attribution below).
* `mom10_vw_d`, `mom10_vw_m`: French 10 momentum (prior 12-2) decile portfolios.
* `etf_ret_d`, `etf_dollarvol_d`: daily returns of 38 tradable sector/industry/size ETFs (SPDR XL* sectors since 1998-12, SPDR/iShares industry ETFs since 2001-2011, SPY, IWM, QQQ, MDY, IJR). Tradable twins for industry-level signals. Source: Yahoo Finance via yfinance (frozen; results provisional). No surviving script builds these two files.

## Data sources and attribution

Full terms, status and attribution for every source are in [DATA_LICENSES.md](DATA_LICENSES.md). Short versions:

* **Ken French Data Library.** Portfolio and factor returns: Ken French Data Library (https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), used under the library's academic-use permission; not redistributed. Only summary statistics and charts are published.
* **BEA.** Source: U.S. Bureau of Economic Analysis, Input-Output Accounts, Use Tables before redefinitions (producer prices), summary level, 1997-2023, retrieved 2026-12-30. BEA does not endorse this work. The FF49 flow matrices are our own crosswalk of these tables.
* **JKP.** Strategy returns derived from JKP factor returns ("Is There a Replication Crisis in Finance?", Journal of Finance 78(5), 2023), data from jkpfactors.com, licensed CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/). Modified: combined into long-short strategy returns. Non-commercial use only. See [results/R1_factor_space_propagator_returns_m.LICENSE.md](results/R1_factor_space_propagator_returns_m.LICENSE.md).
* **Open Source Asset Pricing.** "Open Source Cross-Sectional Asset Pricing", Critical Finance Review 11(2): 207-264 (2022); data release 2026.10 from https://huggingface.co/datasets/OpenSourceAP/CrossSection, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); modified (aggregated; selected SignalDoc fields). See [results/R2_rg_relevance_filter_predictors.LICENSE.md](results/R2_rg_relevance_filter_predictors.LICENSE.md).
* **Binance Vision.** Contains data from Binance Vision (https://data.binance.vision), licensed under CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/) under the Binance Vision Dataset Terms v1.1 (21 Dec 2026). BTCUSDT 5-minute klines were resampled to New York clock times and converted to returns. results/fig_N7_binned.png, results/fig_N7_gated_propagator.png and the N7 statistics in results/*.json are derived from these data and are licensed CC BY-NC-SA 4.0. Binance does not endorse this project.
* **Bitstamp.** BTC/USD hourly OHLC from Bitstamp's public API (https://www.bitstamp.net/api/), retrieved 2026-12-30, used for non-commercial research.
* **Cboe.** Source: Cboe. VIX® is a registered trademark of Cboe Exchange, Inc. One private copy; only statistics are published.
* **Wikipedia.** S&P 1500 constituent lists, GICS sectors and S&P 500 "Date added" from Wikipedia (CC BY-SA 4.0), retrieved 2026-12-30; GICS is a proprietary classification of MSCI and S&P Dow Jones Indices.
* **SqueezeMetrics.** DIX and GEX: SqueezeMetrics public DIX.csv (squeezemetrics.com), used for research and not redistributed.
* **CFTC.** Source: CFTC Commitments of Traders.
* SEC EDGAR, the Federal Reserve Board, Shiller data, the GitHub lists and the ETF issuer files: see DATA_LICENSES.md.

## Evaluation protocol (pre-registered)

1. **Past-only estimation.** Any parameter estimated from returns uses data strictly before the forecast date (rolling/expanding windows; `diagrams.rolling_propagator_forecast` refits every `refit` periods on the trailing `window`).
2. **Hyper-parameters** (window, ridge λ, network λ, horizons) are fixed a priori or chosen on the **design period ≤ 1989** only. 1990-2026 is validation; 2015-2026 is "recent" and the most relevant for whether alpha exists *today*.
3. **Daily portfolio data has stale-price lead-lag.** Every daily result is reported with `skip=0` and `skip=1` (one-day implementation lag). Only `skip=1` or weekly/monthly results count as evidence.
4. **Report**: Sharpe, NW t-stat, factor alpha vs MKT, SMB, HML, RMW, CMA, UMD, STR (NW t), turnover and break-even one-way cost in bps (`core.perf(pr, freq, W=W, R=R)`), by subperiod (`core.subperiod_perf`).
5. **Incremental value**: a new diagram must add alpha over the lower-order diagrams (regress its returns on the baseline strategies' returns + factors).
6. **Multiple testing**: every experiment logs how many variants it tried. A finding needs t > 3 (Harvey-Liu-Zhu) on the validation period, a positive recent period, and break-even cost above a realistic cost (≈5-10 bp one-way for industry/sector ETFs; 10-30 bp for mid/small stocks).

## Fix log

* 2026-12-30: `core.factors('w')` compounded the *monthly* factor file into weeks (only ~1 in 4 weeks populated, holding a whole
  month's factor return). Weekly factor alphas computed before this fix are invalid; weekly factors are now compounded from the
  daily file. Any results JSON produced before this commit must be regenerated by re-running its script.
* Benchmark choice: monthly strategies are evaluated against French *monthly* factors (monthly-rebalanced STR). A compounded
  daily STR is a daily-rebalanced reversal strategy and is not a fair benchmark for a monthly strategy.
