# Data sources, terms of use and attribution

This file lists every third-party data source this project used or checked, what its terms allow, and what we do now.
It follows a terms-of-use audit finished on 2027-01-02. It records our reading of the terms. It is not legal advice.

* The status of each file in `results/` is in [results/data_provenance.json](results/data_provenance.json).
* The code that enforces the decisions below is [src/data_terms.py](src/data_terms.py).
* `data/` is git-ignored. No raw third-party data are in this repository.
* Files that had to leave the public tree were moved, not deleted. Results went to `data/private_results/`, 23 figures
  to `data/private_results/figures/`, and the raw Dukascopy and Coinbase files to `data/quarantine/`. Files removed
  from the current tree are still in the git history. Whether to purge the history is the owner's decision.
* The attribution texts cite works by title, journal and link. The linked pages name the creators. CC BY 4.0 and
  CC BY-NC 4.0 (section 3(a)(2)) allow attribution through such a link. Links are cited as they are, even when the
  address holds a user name or a product name (for example the WRDS AI-policy pages).

## Status labels

| Label | Meaning |
|---|---|
| ok | Allowed. Cite the source. |
| attribution | Allowed if the attribution text below goes with the published results. |
| frozen pending licensed replacement | The local copy stays on disk, unused. Results built on it stay published, labelled provisional, until they are re-run on licensed data. |
| quarantined | Raw files moved to `data/quarantine/`. No code may read them. They are deleted unless the provider gives written consent. |
| withdrawn | Results and figures removed from the public tree. |
| not used | Nothing was downloaded, or nothing downloaded is used. |

## Summary

| Source | What we used | Status |
|---|---|---|
| [Yahoo Finance](#yahoo-finance) | Daily, hourly and 5-minute prices, fund data and earnings dates (rounds 1-3) | frozen pending licensed replacement |
| [Dukascopy](#dukascopy) | S&P 500 and Nasdaq-100 CFD minute and hourly candles (round 3) | quarantined; numbers provisional [CFD] |
| [Coinbase Exchange](#coinbase-exchange) | BTC-USD hourly candles for BTC16 (N10, N10V) | withdrawn; cache quarantined |
| [Bitstamp](#bitstamp) | BTC/USD hourly candles (N12, N12V) | attribution |
| [Binance Vision](#binance-vision) | BTCUSDT 5-minute klines (N7, round-4 crypto archive) | attribution (CC BY-NC-SA 4.0) |
| [Tardis.dev](#tardisdev) | One free sample trade file and exchange metadata (D4V check) | attribution; derived statistics only |
| [Cboe](#cboe) | Index closes, VX futures settlements, put/call archive | attribution; one private copy, statistics only |
| [ProShares](#proshares) | Daily NAV, AUM and split files (N1, D1) | attribution; aggregates only |
| [Direxion](#direxion) | Daily holdings files (N1, D1) | attribution; aggregates only |
| [SSGA and other ETF issuers](#ssga-and-other-etf-issuers-round-4) | SPDR and VanEck fund history files (D1) | attribution; aggregates only |
| [SqueezeMetrics](#squeezemetrics) | DIX.csv (D2) | attribution; statistics only |
| [CFTC](#cftc) | Commitments of Traders history (D3) | attribution |
| [SEC EDGAR](#sec-edgar) | Fund filings for leveraged ETF AUM (N1) | attribution |
| [Federal Reserve Board](#federal-reserve-board) | FOMC meeting calendars | attribution |
| [BLS](#bls) | Nothing (one refused request) | not used |
| [Ken French Data Library](#ken-french-data-library) | Industry, size, size-BM and factor returns | attribution; statistics and charts only |
| [BEA](#bea) | Input-output Use tables 1997-2023 | attribution |
| [JKP](#jkp) | 153 US factor returns and 13 themes | attribution (CC BY-NC 4.0) |
| [Open Source Asset Pricing](#open-source-asset-pricing) | 212 predictors, release 2026.10 | attribution (CC BY 4.0) |
| [GitHub lists](#github-lists) | S&P 500 membership history, Nasdaq-100 removals | attribution |
| [Shiller data](#shiller-data) | S&P composite dividends 1871-2026 | attribution |
| [Wikipedia](#wikipedia) | S&P 1500 constituent lists, GICS sectors, S&P 500 dates added | attribution |
| [WRDS](#wrds) | Nothing yet | not used |

## Yahoo Finance

**Used.** Everything came through the unofficial yfinance library, which sends browser-like requests.

* Round 1: daily OHLCV of the current S&P 1500 members, 1995-2026 (`src/build_yahoo.py`). The stock panels `stk_*`
  are built from it (`src/build_stocks.py`).
* Daily returns of 38 sector, industry and size ETFs (`etf_ret_d`, `etf_dollarvol_d`). No surviving script builds them.
* Round 3: daily bars back to 1928, hourly bars for the last 730 days and 5-minute bars for the last 60 days, for 237
  instruments (`src/build_round3.py`). Also fund total assets, shares, splits and BTC-USD closes.
* Earnings dates scraped from finance.yahoo.com calendar pages (N9, N11A).
* Reference closes, session dates and cross-checks in the round-4 data sets and their checks of 2027-01-01 (D1,
  D1V, D2, D2V, D3, D3V, D5, D5V), and reference reads in `src/fetch_binance.py` (D4, still being built; see rule 8
  under [Rules for scripts](#rules-for-scripts)).

**Terms.** The Yahoo Terms of Service (last updated 11 December 2026), section 2(d), forbid collecting data "from our
Services using any automated means ... for any purpose without our express, prior permission". Section 2(h) forbids
reproducing, distributing or creating derivative works without explicit written permission. robots.txt disallows
every path on query1 and query2.finance.yahoo.com. There is no research exception. An honest User-Agent or slower
pacing would not change this.

**Status.** Frozen pending licensed replacement.

* Every Yahoo download path raises `DataTermsBlocked` (`yahoo_blocked()` in `src/data_terms.py`). The Yahoo hosts are
  on the do-not-fetch list below.
* The local panels stay where they are. No new analysis runs on them. Unless Yahoo gives written permission, they are
  deleted once licensed replacements exist and the headline results have been re-run.
* Aggregate results built on them stay published and are labelled provisional.
* Since 2027-01-02 round-4 code does not read the Yahoo panels (rule 8 below). The D1 and D3 builders take NYSE
  sessions from the rules-based calendar `nyse_sessions()` in `src/fetch_cboe_indices.py`, D1 checks premiums only
  against closes in the issuers' own files, D2 uses Cboe's own index files as the reference, and D5 skips the checks
  that need a reference close. D1 and D2 were regenerated on 2027-01-02 and hold no Yahoo-derived figure. The other
  round-4 results files of 2027-01-01 (D1V, D2V, D3, D3V, D5 and D5V) still hold Yahoo-based checks and stay labelled
  provisional until they are regenerated (`results/data_provenance.json`).
* Near-raw series left the public tree: the N3 and N5 daily return files, the N9 event file, the `etf_*` columns of
  the R5 event file, the E7 `series_skip1` series, the N4V yearly return series, raw values in the D1V and D2V checks,
  and single-instrument figures. No Yahoo data are redistributed.
* Replacement routes: CRSP daily stock and ETF files through WRDS, run by the account holder (see [WRDS](#wrds)); a
  licensed end-of-day and intraday vendor; SEC EDGAR; the issuer files below; Cboe indices; Binance Vision for crypto.

**Label for results built on Yahoo data.** "Yahoo Finance data were retrieved with the unofficial yfinance library;
Yahoo's Terms of Service 2(d) prohibit automated collection without permission; no Yahoo data are redistributed;
results are provisional until re-run on licensed data."

## Dukascopy

**Used.** S&P 500 (`USA500IDXUSD`) and Nasdaq-100 (`USATECHIDXUSD`) CFD minute and hourly candles, 2012-2026: 5,270
`.bi5` files and 6 price panels. N2, N2V, N7V and N12V downloaded them from datafeed.dukascopy.com on 2026-12-30. N2,
N2V and N12V sent a browser-like User-Agent. In round 4, D5 sent 2 candle requests on 2027-01-01 as a connection test
and stored nothing.

**Terms.** The Dukascopy Terms of Use forbid using any automated tool "to access, acquire, copy, or monitor ... any
data or content found on or accessed through the WEBSITE ... without the prior express written consent of
DUKASCOPY". The data may not be used "to construct a database of any kind". Downloads are licensed "ONLY for your own
personal, non-commercial use".

**Status.** Quarantined.

* The raw files are in `data/quarantine/dukascopy/` (5,276 files, 74,722,380 bytes). They are deleted unless Dukascopy
  gives written consent.
* Every Dukascopy download path raises `DataTermsBlocked` before any request. This covers the round-3 download code
  and the `download` and `update` commands of `src/fetch_dukascopy.py`, which call `dukascopy_blocked()`
  unconditionally and check every URL with `check_fetch_allowed()`. No command-line flag or consent string opens
  them. If Dukascopy ever gives written consent, the block is lifted in one reviewed change: record the consent
  reference in `src/data_terms.py`, remove datafeed.dukascopy.com from `DO_NOT_FETCH` there, and remove those calls.
* Figures with any Dukascopy panel were moved to `data/private_results/figures/`.
* Numbers built on these data are marked [CFD] and are provisional until re-run on licensed data
  (`report/REPORT.md`, section 6.2). The same label is used everywhere: in the report, the page, the dashboard rows
  (`report/dashboard_data/`, per-row `data_terms` field) and the N2, N2V, N7V and N12V results files. The archived
  agent summaries (`results/round3_agent_summaries.json`) do not repeat these numbers and mark them "[CFD]
  provisional, not repeated here".

## Coinbase Exchange

**Used.** About 190 requests for BTC-USD hourly candles from api.exchange.coinbase.com. N10 and N10V used them to build
BTC16, the BTC price at 16:00 New York, for the MSTR/BTC16 and COIN/BTC16 pairs.

**Terms.** The Coinbase Market Data Terms (last updated 7 August 2026) are made binding by the API documentation.
Without written consent they forbid sharing "data, charts, analytics, research, or other works based on, referring
to, or derived from the Market Data" with third parties. They also forbid building fixings or reference prices from
the data, and using it to "develop, train, fine-tune, teach, validate, benchmark, or otherwise improve" any AI or
machine-learning model, algorithm or other automated system.

**Status.** Withdrawn.

* The BTC16 and BTCUTC entries were removed from the public N10 and N10V results. `fig_N10_young.png` and
  `fig_N10V_verify.png` were moved to `data/private_results/figures/`.
* BTCUTC, the UTC-day BTC-USD close from Yahoo Finance, was reported together with BTC16 in N10 and N10V and was
  withdrawn with it, as the audit decided. The other Yahoo crypto series (the BTC-USD, ETH-USD and SOL-USD closes in
  P2, and the Yahoo BTC-USD cross-checks in N7 and N12V) stay published as aggregates and are provisional like all
  other Yahoo Finance data.
* The candle cache is in `data/quarantine/coinbase/`. The download code raises `DataTermsBlocked`.
* N10 and N10V need a re-run with a licensed BTC series: `--btc-source bitstamp` or `--btc-source binance`
  (`licensed_btc_bars()` in `src/data_terms.py`).

## Bitstamp

**Used.** BTC/USD hourly OHLC from the public API (`/api/v2/ohlc/`), 2011-09 to 2026-12, retrieved 2026-12-30 with
about 240 sequential requests, for N12 and N12V.

**Terms.** The API documentation invites programmatic access (400 requests per second, 10,000 per 10 minutes). It
asks companies that want the data for commercial purposes to sign a Data License Agreement. The general terms of use
could not be read by script because the site shows a bot challenge. Read them in a browser before any wider
publication. Do not try to get past the challenge.

**Status.** Attribution. Non-commercial research only. Aggregates are published, and one rolling entropy-production
curve that includes BTC (`results/fig_N12_ep_rolling.png`). No candles are committed. Commercial use needs Bitstamp's
Data License Agreement first.

**Attribution.** "BTC/USD hourly OHLC from Bitstamp's public API (https://www.bitstamp.net/api/), retrieved
2026-12-30, used for non-commercial research."

## Binance Vision

**Used.** 141 monthly zip files of BTCUSDT 5-minute klines from data.binance.vision (2026-12-30), resampled to New
York clock times for N7. The round-4 crypto archive (`src/fetch_binance.py`, D4) uses the same source under the same
terms.

**Terms.** The Binance Vision Dataset Terms v1.1 (21 December 2026) license the data under CC BY-NC-SA 4.0. Permitted
uses include academic research and personal, non-production backtesting. Shared derivative works must credit Binance
Vision and stay under CC BY-NC-SA 4.0. Hosting the datasets for others is not allowed. A storage, computing or AI
service provider may process the data only on our behalf, and must not keep it or train on it (terms 4.6, FAQ 13).
Managing other people's money or selling signals needs an enterprise licence.

**Status.** Attribution (CC BY-NC-SA 4.0). No klines are committed. The N7 statistics and two figures are published
under CC BY-NC-SA 4.0.

**Attribution.** "Contains data from Binance Vision (https://data.binance.vision), licensed under CC BY-NC-SA 4.0
(https://creativecommons.org/licenses/by-nc-sa/4.0/) under the Binance Vision Dataset Terms v1.1 (21 Dec 2026).
BTCUSDT 5-minute klines were resampled to New York clock times and converted to returns.
results/fig_N7_binned.png, results/fig_N7_gated_propagator.png and the N7 statistics in results/*.json are derived
from these data and are licensed CC BY-NC-SA 4.0. Binance does not endorse this project."

## Tardis.dev

**Used.** One free first-of-month CSV file (SOLUSDT spot trades of 2023-06-01) from datasets.tardis.dev, and the
public exchange metadata from api.tardis.dev, in the check of the round-4 crypto archive
(`experiments/D4V_data_check.py`, 2027-01-02). They serve as an independent record of Binance's bars and symbol
listings. The free tier then answered HTTP 429 with a Retry-After of about 13.5 days, so the other planned files were
not fetched. The first run still sent 33 requests for other files after the first 429, before the script recorded the
block. This departs from rule 3. No request has been sent since. The host that answered 429 stays blocked in
`data/cache_D4V/_host_blocks.json` until 2027-01-15 20:32 UTC. The script allows one request per second to these
hosts.

**Terms.** The robots.txt of tardis.dev allows all paths. The robots.txt files of datasets.tardis.dev and
api.tardis.dev, the two hosts that served data, were not read, although rule 5 asks for it. Read them before any
further request to these hosts. The Tardis.dev Licence Agreement (last modification 2026-12-31) covers sample and
trial data. Permitted use is internal business, research, educational or personal purposes. Clause 9.2 forbids
redistribution, 9.3 allows derived statistics in charts, research reports, academic papers and similar work, and 9.5
allows AI tools and agents as processing tools. The CSV documentation says the first day of each month is free
without an API key.

**Status.** Attribution. Derived statistics only. The CSV stays in `data/cache_D4V/tardis/` (git-ignored).
`results/D4V_data_check.json`, which holds these statistics, and for now `experiments/D4V_data_check.py` are not
committed until the owner decides whether Binance Vision terms 4.6 allow it.

**Attribution.** "Derived statistics from one Tardis.dev free sample file (https://tardis.dev), used under the
Tardis.dev Licence Agreement for internal research; no Tardis data are redistributed."

## Cboe

**Used.** Daily closes of VIX, VIX3M, VIX9D, VVIX, SKEW, BFLY, CNDR, PUT and BXM; 255 CFE VX futures settlement
files (N5); in round 4, index history files, the put/call ratio archive and daily options market statistics (D2).

**Terms.** The Cboe website terms (last updated 16 November 2022) allow downloading "one copy of the Materials for
your personal non-commercial use". Without Cboe's written consent, users may not store, display, publish or
distribute the materials, or "create a derivative work (for example, a financial product, service or index)" from
them, except as fair use. The materials are "not intended for trading purposes".

**Status.** Attribution; one private copy; statistics only.

* Only summary statistics are published: aggregates, counts, flags, size classes and rounded relative differences.
  Since 2027-01-02 the public D2V check (`results/D2V_data_check.json`) gives single-session put/call volumes and
  per-date one-day changes only as size classes or bounds. `experiments/D2V_data_check.py --check-public FILE` lists
  the single values of its full output that appear in FILE. The public D2 report (`results/D2_data.json`) and the
  public D2V check carry the attribution text below under the key `attribution`.
* Daily derived series (the N3 and N5 daily return files, the E5 rolling VIX means) and figures that trace index paths
  were moved to `data/private_results/`.
* The code reads Cboe index history files only from `data/raw/cboe_indices/`: the round-4 fetcher
  `src/fetch_cboe_indices.py`, and `core.cboe_csv()` and `core.vix()` in `src/core.py` for rounds 1-3. The two core
  functions stop at 2026-12-29 by default (`core.CBOE_ROUND3_END`, the last date of the old copies), so round 1-3
  inputs are unchanged as long as Cboe does not revise older rows. Caveat: `src/fetch_cboe_indices.py` overwrites
  these files in place on every update, so a revision of an older row by Cboe would change round 1-3 inputs too; the
  old copies listed below are byte-for-byte prefixes of the current files (checked 2027-01-02), and `core.cboe_csv()`
  warns when a file no longer starts with the bytes of its round 1-3 copy (`core.CBOE_ROUND3_PREFIX`). BFLY and CNDR
  were moved there from `data/cache_N3/cboe/` on 2027-01-02.
* The only exceptions are two round-4 vintage checks, `check_cboe_indices()` in `src/report_d2_data.py` and
  `vintage_check()` in `experiments/D2V_data_check.py`. They compare the old copies in `data/raw/other/` with these
  files and skip a file once its old copy is gone.
* The remaining duplicates wait for the owner's OK before deletion. Each is a byte-for-byte prefix of the file of
  the same name in `data/raw/cboe_indices/`, which adds 2026-12-30 and 2026-12-31:
  * `data/raw/other/`: `VIX_History.csv` (476,440 bytes), `VIX3M_History.csv` (221,671), `VIX9D_History.csv`
    (204,212), `VVIX_History.csv` (110,186) and `SKEW_History.csv` (204,610);
  * `data/cache_N3/cboe/`: `BXM_History.csv` (140,347) and `PUT_History.csv` (114,963). No code reads them.
* Any commercial use needs licensed data.

**Attribution.** "Source: Cboe. VIX® is a registered trademark of Cboe Exchange, Inc."

## ProShares

**Used.** Daily NAV/AUM files for 31 funds (N1). In round 4, the bulk `historical_nav.csv` and `etf_splits.csv`
files from the Data Downloads page (D1).

**Terms.** The ProShares terms say the content is "provided for information, education and non-commercial purposes
only". They grant no permission to "copy, publish, reproduce, distribute, modify, post, 'mirror' on any server" any
of it without written permission. Hyperlinks to ProShares.com need permission. So the public results and the report
do not link to ProShares.com. `results/D1_data.json` and `results/D1V_data_check.json` name the page instead (for
example the Data Downloads page or a fund page), and the addresses stay in the private copies in
`data/private_results/`. The attribution text names proshares.com without a link, and the D1V check quotes one
robots.txt line that holds the name. Only code holds addresses on the site: `experiments/D1V_data_check.py` holds the
pages it requests, and `src/build_etf_flows.py` holds the source notes of its private report. The two bulk files
come from accounts.profunds.com. They are ProShares data, so the public D1 and D1V files name the page on that host
instead, and the addresses stay in the private copies.

**Status.** Attribution. Private, non-commercial research; aggregates only. No NAV, AUM or shares series is committed.

**Attribution.** "ProShares daily NAV/AUM files (proshares.com Data Downloads), used for non-commercial research and
not redistributed."

## Direxion

**Used.** Daily holdings files, whose header gives shares outstanding: 37 funds in round 3 (N1, about 76 requests)
and 67 funds in round 4 (D1). `data/cache_N11/direxion_shares_out.json` has no recorded source.

**Terms.** The Direxion legal page says the information is "for informational, educational and non-commercial
purposes only". It forbids copying, publishing or mirroring the contents without written permission. robots.txt
allows generic agents.

**Status.** Attribution; aggregates only. Holdings files and daily shares or AUM series are not committed. If the site
answers with a bot challenge, stop.

**Attribution.** "Direxion daily holdings files, used for non-commercial research."

## SSGA and other ETF issuers (round 4)

**Used (D1).**

* State Street (SPDR ETFs): 190 NAV history files from ssga.com, including GLD and GLDM. The terms allow personal use
  only and forbid redistribution.
* VanEck: history files for SMH, GDX, GDXJ and OIH. The terms allow storing copies for personal use. robots.txt asks
  for 25 s between requests.
* Files a person downloads in a web browser (for example iShares spreadsheets) can be put in
  `data/raw/etf_issuers/manual/`. The script never downloads them.

**Skipped.** iShares/BlackRock, Invesco, SPDR Gold Shares, GraniteShares, REX Shares, Tradr and USCF: their terms
forbid automated access. KraneShares: the data path is disallowed in robots.txt. Grayscale: bot check. Defiance,
Volatility Shares, ARK and a few others offered no usable history file. Details are in `results/D1_data.json`.

**Status.** Attribution. Private, non-commercial research; aggregates only, with the issuer named; honest
User-Agent. Single observations (NAVs, closes, share counts) were removed from the public D1 and D1V reports. Since
2027-01-02 `src/build_etf_flows.py` writes its full report to `data/private_results/D1_data.json` and the public copy
through `public_report()`, which drops such values on every run. Its premium and NAV-versus-price checks use only
closes printed in the issuers' own files (VanEck today) and are skipped for the other funds.
`experiments/D1V_data_check.py` writes its public copy the same way. Its `public_report()` also replaces values per
fund and date that give a price, a return or a one-day change (premiums, NAV and share differences, flow gaps in USD)
with pass/fail flags, size classes or counts. The public D1 and D1V reports carry the ProShares, Direxion and issuer
attribution texts under the key `attribution`.

**Attribution.** "Daily NAV, shares outstanding and AUM from the issuers' public fund files (State Street SPDR,
VanEck, ProShares, Direxion), used for non-commercial research and not redistributed."

## SqueezeMetrics

**Used.** The public `DIX.csv` file (daily DIX and GEX) in D2.

**Terms.** The SqueezeMetrics terms give written permission "to download and retain the public DIX.csv, including
through automated requests, and to use its data in your own research". They forbid republishing, mirroring, selling
or offering "the complete or substantially complete file as a download, API, or substitute data feed".

**Status.** Attribution; statistics only. The series is not republished. Single GEX values were removed from the
public D2 reports. Since 2027-01-02 `src/report_d2_data.py` writes its full report to
`data/private_results/D2_data.json` and the public copy through `public_report()`, which drops single values on
every run. Both copies carry the attribution text below under the key `attribution`. Since 2027-01-02 so do the
output of `experiments/D2V_data_check.py` and its public snapshot `results/D2V_data_check.json`.

**Attribution.** "DIX and GEX: SqueezeMetrics public DIX.csv (squeezemetrics.com), used for research and not
redistributed."

## CFTC

**Used.** 66 Commitments of Traders history zip files, 1986-2026 (D3).

**Terms.** Information on the CFTC website is in the public domain. The CFTC asks to be credited. Its robots.txt sets
the content signal `ai-train=no`, so the data must not be used to train or fine-tune AI models. The CFTC robots.txt
also disallows named AI training crawlers site-wide. Our fetcher (`src/fetch_cftc_cot.py`) is a research script, run
in this project's sessions on the user's instruction (the 2027-01-01 download was made during the D3 workflow step).
It sends the generic User-Agent `research-script/1.0` and downloads only the 66 published history zip files under
`www.cftc.gov/files/dea/history/`, which robots.txt allows for generic agents (`User-agent: *`, `Allow: /`). The data
are not used to train models. The same robots.txt also sets `use=reference` ("how AI systems may consume the
content"), leaves `ai-input` unset (for an unset signal the site "neither grants nor restricts permission"), and says
that restrictions expressed through content signals are express reservations of rights under Article 4 of EU
Directive 2019/790.

**Status.** Attribution.

**Attribution.** "Source: CFTC Commitments of Traders."

## SEC EDGAR

**Used.** Fund filings (N-PORT, N-Q, N-CSR, N-CSRS, N-SAR) to rebuild leveraged ETF AUM in N1: about 1,080 cached
requests plus 50 browse-edgar feeds.

**Terms.** Information on sec.gov may be copied or further distributed without the SEC's permission. Automated
access must declare a User-Agent with contact details and stay at or below 10 requests per second in total.

**Status.** Attribution. Round 3 sent a placeholder contact. That is fixed: scripts read the contact from
`SEC_USER_AGENT` and refuse to run if it is unset, share one limit of 5 requests per second, and stop on HTTP 429 or
on the SEC refusal page.

**Attribution.** "Source: U.S. SEC EDGAR filings (N-PORT, N-Q, N-CSR, N-CSRS, N-SAR)."

## Federal Reserve Board

**Used.** 28 FOMC calendar pages, for the meeting dates in R5 and the FOMC event masks of other experiments.

**Terms.** Information on the Board's website is in the public domain unless marked otherwise. The Board asks to be
cited as the source.

**Status.** Attribution. `results/R5_fomc_retarded_propagator_events.csv` now holds only the calendar.

**Attribution.** "Board of Governors of the Federal Reserve System, FOMC meeting calendars (federalreserve.gov)."

## BLS

**Used.** Nothing. N8 asked once for the CPI release archive and got HTTP 403: www.bls.gov blocks robots that do not
identify their owner. It was not retried.

**Terms.** BLS publications are in the public domain, and BLS asks to be cited. Excessive robot activity is
prohibited, and robots without owner contact details may be blocked.

**Status.** Not used. If CPI release dates are needed, save the archive page by hand and cite "U.S. Bureau of Labor
Statistics".

## Ken French Data Library

**Used.** 22 zip files (2026-12-30): 49/30/17/12 industry portfolios, size portfolios, 25 and 100 size-BM portfolios,
momentum deciles, and the FF5, UMD, STR and LTR factors, daily from 1926.

**Terms.** The library allows others "to use it as academics would, to produce summary statistics, charts, and
figures". It does not allow "redistribution of the data in any form, including in software that is distributed".
The permission "may be rescinded in the future". Commercial use and trading are not clearly covered.

**Status.** Attribution; statistics and charts only.

* Derived return series are not posted. The E2 strategy return files and the `ff49_*`/`ffsec_*` columns of the R5
  event file were moved to `data/private_results/`.
* Get the zips from the library itself. `src/build_french.py` only parses zips that are already unpacked in
  `data/raw/french/unz/`.

**Attribution.** "Portfolio and factor returns: Ken French Data Library
(https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), used under the library's academic-use
permission; not redistributed."

## BEA

**Used.** `AllTablesIO.zip` (16.3 MB): Use tables before redefinitions, producer prices, summary level, 1997-2023,
mapped to FF49 industries by `src/build_io_network.py`.

**Terms.** BEA information is in the public domain, and a citation is appreciated. References must not suggest that
BEA endorses the work. The apps.bea.gov robots.txt does not allow the static-files path, so refresh the zip by hand
(Interactive Data) or through the BEA API with a registered UserID read from an environment variable.

**Status.** Attribution.

**Attribution.** "Source: U.S. Bureau of Economic Analysis, Input-Output Accounts, Use Tables before redefinitions
(producer prices), summary level, 1997-2023, retrieved 2026-12-30. BEA does not endorse this work. The FF49 flow
matrices are our own crosswalk of these tables."

## JKP

**Used.** Three parquet files from jkpfactors.com: 153 US factor returns (daily and monthly) and 13 theme portfolios.

**Terms.** "Data is licensed under CC BY-NC 4.0." Adapted material may be shared for non-commercial purposes with
credit, a licence link and a note of changes. The site asks users to cite the paper.

**Status.** Attribution (CC BY-NC 4.0). `results/R1_factor_space_propagator_returns_m.csv` is adapted material and
carries the notice in [results/R1_factor_space_propagator_returns_m.LICENSE.md](results/R1_factor_space_propagator_returns_m.LICENSE.md).
If this repository gets a licence file, JKP-derived files must not be put under terms that allow commercial reuse.

**Attribution.** "Strategy returns derived from JKP factor returns ("Is There a Replication Crisis in Finance?",
Journal of Finance 78(5), 2023), data from jkpfactors.com, licensed CC BY-NC 4.0
(https://creativecommons.org/licenses/by-nc/4.0/). Modified: combined into long-short strategy returns.
Non-commercial use only."

## Open Source Asset Pricing

**Used.** Nine files of data release 2026.10 from huggingface.co/datasets/OpenSourceAP/CrossSection: 212 long-short
predictor returns, holding-period and liquidity-screened variants, and the SignalDoc table.

**Terms.** "The data are licensed under CC BY 4.0." Reuse, including commercial reuse, is allowed with credit, a
licence link and a note of changes. The Hugging Face terms keep the licence attached to the content.

**Status.** Attribution (CC BY 4.0). `results/R2_rg_relevance_filter_predictors.csv` copies some SignalDoc fields and
carries the notice in [results/R2_rg_relevance_filter_predictors.LICENSE.md](results/R2_rg_relevance_filter_predictors.LICENSE.md).

**Attribution.** "Open Source Asset Pricing, "Open Source Cross-Sectional Asset Pricing", Critical Finance Review
11(2): 207-264 (2022); data release 2026.10 from https://huggingface.co/datasets/OpenSourceAP/CrossSection, CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/); modified (aggregated; selected SignalDoc fields)."

## GitHub lists

**Used.** Seven files (2.2 MB) from two public repositories:

* `fja05680/sp500`: S&P 500 membership history, MIT licence (N16, N9A).
* `AveCeasar/nasdaq-100-removals`: Nasdaq-100 removals derived from Wikipedia, CC BY-SA 4.0 (N16). N16 uses only its
  dates and reasons, not its Yahoo return columns.

**Terms.** The MIT licence allows any use if its copyright and permission notice go with copies. CC BY-SA 4.0 needs
attribution, and shared adaptations must stay under the same licence. GitHub allows research use of public
information if the resulting publications are open access.

**Status.** Attribution. Only aggregates are published. If event lists are published later, include the MIT notice
with lists derived from `fja05680/sp500`, and put lists derived from the removals file under CC BY-SA 4.0.

**Attribution.** "S&P 500 membership history: github.com/fja05680/sp500 (MIT licence). Nasdaq-100 removals:
github.com/AveCeasar/nasdaq-100-removals (CC BY-SA 4.0, derived from Wikipedia)."

## Shiller data

**Used.** A 125 KB monthly CSV, 1871-2026 (S&P composite price, dividends, earnings, CPI), for the dividend yield in
N4 and N4V. The host was not recorded. The columns match the `datasets/s-and-p-500` data package, which mirrors the
workbook at shillerdata.com.

**Terms.** The data package is released under ODC-PDDL-1.0, a public domain dedication. Its README asks users to
credit the original source.

**Status.** Attribution.

**Attribution.** "S&P composite dividends: Shiller data (shillerdata.com), via the datasets/s-and-p-500 data package
(ODC-PDDL-1.0)."

## Wikipedia

**Used.** The S&P 500, S&P 400 and S&P 600 list pages (constituents and GICS sectors) and the S&P 500 "Date added"
column, retrieved 2026-12-30.

**Terms.** Wikipedia text is CC BY-SA 4.0. Facts may be reused. GICS is a proprietary classification of MSCI and
S&P Dow Jones Indices. The Wikimedia User-Agent policy asks scripts to identify themselves with contact details and
never to send a browser User-Agent.

**Status.** Attribution.

* No constituent table or GICS mapping is committed.
* `src/build_yahoo.py --universe-only` fetches the lists through `wiki_get()`, with the contact read from
  `WIKI_USER_AGENT`.
* The pageviews fetcher `src/fetch_wiki_pageviews.py` has not been run. It reads its contact from `WIKI_USER_AGENT`
  through `wiki_user_agent()` and has no command-line override.
* `experiments/D3V_data_check.py` requests Wikimedia policy pages only with `WIKI_USER_AGENT` and skips them without
  it. Its run of 2027-01-01 opened them with the generic User-Agent, which the Wikimedia policy does not allow (noted
  in `results/D3V_data_check.json`).

**Attribution.** "S&P 1500 constituent lists, GICS sectors and S&P 500 "Date added" from Wikipedia (CC BY-SA 4.0),
retrieved 2026-12-30; GICS is a proprietary classification of MSCI and S&P Dow Jones Indices."

## WRDS

**Used.** Nothing yet. `src/wrds_pull.py` and `src/build_crsp.py` have not been run.

**Terms.** WRDS data are for academic, non-commercial research only. The WRDS AI policy says "loading Data retrieved
from WRDS into LLMs and other Generative A.I. tools is prohibited". Its vendor exceptions cover only some data sets in
protected enterprise tools. CRSP and OptionMetrics have no exception. The WRDS website terms forbid scripted logins,
scripted downloads from the website and automated fetching of its pages. Automation is allowed on the WRDS Cloud
server.

**Status.** Not used. When the data arrive:

* The account holder runs all code on WRDS systems (WRDS Cloud or WRDS JupyterHub).
* WRDS data never go into AI tools.
* Only aggregates that cannot be reverse-engineered leave WRDS, with the WRDS citation.
* WRDS web pages are read by hand.

The checked rules and their sources are in `results/wrds_access_check.json`.

## Do-not-fetch list

No script may contact these hosts. The column "In code" shows which ones `check_fetch_allowed()` in
`src/data_terms.py` refuses (`DO_NOT_FETCH`, and `DO_NOT_FETCH_PATHS` for the KraneShares path).

| Host | Why | In code |
|---|---|---|
| finance.yahoo.com, query1.finance.yahoo.com, query2.finance.yahoo.com, fc.yahoo.com | Yahoo ToS 2(d) forbid automated collection. | yes |
| datafeed.dukascopy.com | Written consent is needed. None has been given. | yes |
| api.exchange.coinbase.com | The Market Data Terms forbid derived works, fixings and algorithm or AI use without written consent. | yes |
| nasdaq.com, including api.nasdaq.com | The site terms forbid any process to capture data. | yes |
| wsj.com and dowjones.com | The Dow Jones terms forbid automated access. wsj.com robots.txt disallows every path. | yes |
| FINRA short-volume and short-interest files (finra.org, cdn.finra.org) | The website terms forbid building databases, bulk copying and use with predictive analytics. The FINRA API would need the user's own account. | yes |
| iShares/BlackRock, Invesco, SPDR Gold Shares and GraniteShares sites | Their terms forbid automated access (`results/D1_data.json`). | yes |
| REX Shares, Tradr and USCF sites | Same reason (`results/D1_data.json`). | yes |
| KraneShares `/product-json/` | Disallowed in robots.txt. | yes |
| Grayscale, theocc.com | They answer scripts with a bot check. Never try to get past a bot check. | yes |

Since 2027-01-02 `DO_NOT_FETCH` lists every host above, subdomains included. The hosts added then are finra.org,
blackrock.com, ishares.com, invesco.com, spdrgoldshares.com, graniteshares.com, rexshares.com, tradretfs.com,
uscfinvestments.com, grayscale.com and theocc.com. A path rule refuses KraneShares `/product-json/`. The lists match
host names; they do not look up addresses.

`check_fetch_allowed()` in `src/data_terms.py` judges the URL that requests will really send. It prepares the URL the
way requests does and reads the host of the result with both urllib3 and urllib. It applies `DO_NOT_FETCH` to that
host. It applies the path rule to the path after percent escapes are decoded, a decoded backslash is read as `/`,
`//` is merged and `.` and `..` segments are resolved. It refuses a URL as unsafe if it is not an absolute http or
https URL, if it holds a backslash, whitespace, a control character or an invisible format character, if its host
part holds `%`, non-ASCII text or a character other than letters, digits and `. - : @ [ ] _ ~`, if urllib3 and urllib
read different hosts, or if preparing changes the host or gives a different result a second time. On a host with a
path rule it also refuses a path that holds or decodes to a backslash or to non-ASCII text (invalid or overlong UTF-8
included), a path with a `%u` escape, and a path that is still encoded after 6 rounds of decoding. Servers read such
paths in different ways. It returns the prepared URL, and that string is the one that is sent. The scripts below
send every request and every redirect hop through one of these:

* `get_checked()` follows redirects by hand and sends the checked URL on each hop. The CFTC, Cboe index, Cboe
  put/call, SqueezeMetrics and Wikipedia pageviews fetchers use it, and so does `wiki_get()`, which
  `src/build_yahoo.py` and `experiments/E7_fetch_sp500_added.py` call. `experiments/N5_lib.py` uses it through the
  Cboe index fetcher. `experiments/N1_fetch_aum.py`, `experiments/N7_crypto_to_gated_equities.py`,
  `experiments/R5_fomc_retarded_propagator.py`, `experiments/D2V_data_check.py` and `experiments/D5V_data_check.py`
  use it directly. Since 2027-01-02 it also checks each redirect target in a response hook, which runs before
  requests reads the Location. So a Location that requests cannot parse is refused (`DataTermsBlocked`) instead of
  raising another error. Response hooks of the caller and of the session still run.
* `urlopen_checked()` does the same for urllib. Its redirect handler checks every target and requests the checked URL.
  A Location it cannot parse is refused.
  `experiments/N12_cross_asset_thermometer.py` and `experiments/N12V_verify.py` use it for the Bitstamp API.
* Hand-written redirect loops run `u = check_fetch_allowed(u)` before every hop and send `u`. The ETF issuer fetcher,
  `experiments/D1V_data_check.py` and `experiments/D3V_data_check.py` use them. The ETF issuer fetcher and D1V run
  their loops on a `guard_session()` session, and D3V adds a response hook of its own. So a Location that cannot be
  parsed is refused there too, instead of raising another error.
* `guard_session()` adds a response hook that checks each redirect target before requests follows it. It is a second
  line of defence, behind `get_checked()` in `wiki_get()` and behind the hand-written loops of the ETF issuer fetcher
  and D1V.

Not covered yet: `src/fetch_binance.py` (D4, still being built) sends its requests without these checks and lets
requests follow redirects. It must send them through `get_checked()` before D4 is final. The download in
`src/fetch_dukascopy.py` stays disabled: it raises before any request, and its request code uses `get_checked()`. The
offline self-test `src/selftest_data_terms.py` tries several thousand bypass forms of the listed hosts and path (paths
a server may read as `/product-json/` included), checks that the URLs the fetch scripts use still pass, follows
redirects through fake transports (Locations that cannot be parsed included), and scans the fetch scripts for network
calls that skip these guards. It reports the unguarded call in `src/fetch_binance.py` separately. Section N of
`experiments/D1V_data_check.py` never requests a page on these hosts, with or without `--refresh`: it reads a copy
saved earlier in `data/cache_D1V/tou/` if there is one and otherwise marks the page not_checked. Its other pages are
read from the cache, and requested when no cached copy exists or with `--refresh`. `experiments/D2V_data_check.py`
requests pages only with `--network`, and then skips theocc.com. `experiments/D3V_data_check.py` refuses finra.org
through the same list.

## Rules for scripts

1. **Identity.** Send `User-Agent: research-script/1.0` (`DEFAULT_UA` in `src/data_terms.py`). Never send a browser
   User-Agent, and never retry with one.
2. **Contacts.** Where a source needs contact details, read them from an environment variable at run time:
   `SEC_USER_AGENT` for SEC EDGAR and `WIKI_USER_AGENT` for Wikipedia. Refuse to run if the variable is unset. Never
   write a contact into the repository.
3. **Pacing.** One connection per host, with one shared `RateLimiter`.
   * Wikipedia: at least 1 s between requests.
   * SEC EDGAR: at most 5 requests per second in total. After HTTP 429 or the refusal page, stop for at least 10
     minutes.
   * Cboe: at least 0.5 s between requests. Stop after 3 HTTP 403 answers in a row.
   * ProShares, Direxion and CFTC: at least 1 s between requests.
   * Binance Vision: at most 4 requests per second.
   * VanEck: 25 s between requests (its robots.txt).
   * Everywhere: honour HTTP 429 and `Retry-After`. Never retry from another IP address.
4. **Caching.** Download each file once. Re-check it with conditional requests (`If-None-Match`,
   `If-Modified-Since`). Record the URL, date and checksum in a manifest.
5. **New hosts.** Read the host's terms and robots.txt first and add the host to this file. Send every request
   through `get_checked()` (or `urlopen_checked()` with urllib), so that the first URL and every redirect hop pass
   `check_fetch_allowed()` and the checked URL is the one sent.
6. **What goes into the repository.**
   * `data/` stays git-ignored.
   * No raw or near-raw third-party series: no prices, closes, NAVs, AUM, share counts, index levels,
     single-instrument return series or per-event returns. Write such files with `private_path()` and their figures
     with `private_figure()` (both in `data/private_results/`).
   * `results/` holds only aggregates: Sharpe ratios, t-statistics, regression coefficients, counts and
     portfolio-level statistics. From round 4 on, a strategy's worst day, week or month is given to 3 significant
     digits, because when the strategy holds one fund, a single return of that fund can be recovered from the full
     value.
   * No figure may show a Dukascopy or Coinbase panel, or a daily path of a third-party series.
   * Nothing in `data/quarantine/` may be read.
7. **WRDS.** WRDS data never go into AI tools. The account holder processes them on WRDS systems and exports only
   aggregates.
8. **Yahoo panels.** Round-4 code does not read the frozen Yahoo panels (`stk_*`, `etf_ret_d`, `etf_dollarvol_d`,
   `yahoo_*` and `y3_*` in `data/clean/`, and the Yahoo caches in `data/cache_D1V/`).
   * The one opt-in: `experiments/D1V_data_check.py` and `experiments/D2V_data_check.py` re-run their old Yahoo
     cross-checks only with `--use-frozen-yahoo`, print a warning and mark the output provisional. Without the flag
     these parts are skipped with a note.
   * `src/fetch_dukascopy.py build` ignores reference files with these names and skips the checks that need one.
   * Pending: `src/fetch_binance.py` (D4) is still being built and still reads Yahoo panels as references:
     `y3_meta.csv`, `y3_daily_ret.parquet` and `stk_ret_d.parquet` in `_us_reference_returns()`,
     `y3_daily_close.parquet` and `stk_close_d.parquet` in `_us_reference_prices()`, and `y3_daily_close.parquet` and
     `y3_hourly_close.parquet` in `consistency_checks()`. These reads must be removed, or made opt-in and
     provisional like the D1V and D2V cross-checks, before D4 is final.
9. **Verification scripts.** Verification scripts write their full output to `data/private_results/` by default
   (`private_path()`), refuse any full-output path under `results/` or `report/`, and check this again right before
   the write. `experiments/D1V_data_check.py`, `D2V_data_check.py`, `D3V_data_check.py` and `D5V_data_check.py` do so
   today. D2V, D3V and D5V never write to `results/`: their public snapshots there are edited by hand.
   `experiments/D2V_data_check.py --check-public results/D2V_data_check.json` checks its snapshot for single values of
   the full output. Since 2027-01-02 D1V also writes a public copy through `public_report()`: a run without `--out`
   writes it to `results/D1V_data_check.json`, and a run with `--out` writes it next to the full output.
   `--public-out` names another file, and `--public-out none` skips the copy. The snapshot in `results/` of the run of
   2027-01-01 was edited by hand with the same rules; a default run replaces it. The D1 and D2 report writers
   (`src/build_etf_flows.py`, `src/report_d2_data.py`) write the full report to `data/private_results/` and the public
   copy through `public_report()`. The round-4 experiment scripts X1-X3 and their verifiers X1V-X3V take no output
   path argument (X3V has only `--run-agent`).
   `experiments/X1_dealer_gamma.py`, `X2_volatility_premia.py` and `X3_flows_positioning.py` write statistics only to
   `results/`, and their series and figures to `data/private_results/` (`private_path()`, `private_figure()`). The
   round-4 verifiers `experiments/X1V_verify.py` and `X2V_verify.py` write a statistics-only copy to `results/` and
   their full output and series to `data/private_results/`. `X3V_verify.py` writes its full output to
   `data/private_results/X3V_verify_full.json`, a statistics-only copy to `results/X3V_verify.json` and its series
   to `data/private_results/`. Since 2027-01-02 the copies these six scripts write to `results/` give worst-day,
   worst-week and worst-month values to 3 significant digits (rule 6), and their key `public_rounding` says so.
   The copies in `data/private_results/` are written without this rounding, and the full values can be recomputed
   from the private series. So the two X3V files are no longer the same document.
