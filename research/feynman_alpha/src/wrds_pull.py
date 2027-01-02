"""Pull the WRDS data needed for stock-level validation of the diagrammatic signals.

STATUS (checked 2027-01-01): do not run as is. A check against current WRDS/CRSP documentation found
about twenty issues, listed under "script_check" in results/wrds_access_check.json. Examples: the ETF
query can fail when crsp.dsf_v2 has no ticker column (and tickers are reused over time); the
OptionMetrics block cannot give a 25-delta skew (stdopd holds only at-the-money values); delisting-day
rows put a delisting value, not a traded price, into the close panel; the legacy branch turns missing
returns into 0 and silently takes over when a CIZ table is not found, although legacy SIZ data end in
December 2024.

RULES: WRDS data are for academic, non-commercial research only. The WRDS AI policy prohibits loading
data retrieved from WRDS into LLM or generative AI tools (CRSP has no exception), so run this yourself
on the WRDS Cloud or WRDS JupyterHub and export only aggregate results. Do not share your login.
Harvard Library asks users to contact its e-resources team before scripted bulk downloads. It needs the
`wrds` package (pip install wrds) and your WRDS login with Duo approval on your phone (it prompts once
and can save a ~/.pgpass). Output: parquet files in --out (default data/wrds/ under the project root, which is
git-ignored through data/: WRDS data must never be committed).

    python3 src/wrds_pull.py --user YOUR_WRDS_USERNAME --start 1963-01-01

What it pulls (priority order; each block is skipped gracefully if your subscription lacks it):
  1. CRSP daily + monthly stock files, US common stocks on NYSE/AMEX/NASDAQ, with price, shares,
     volume, returns INCLUDING delisting returns, SIC code.  (CIZ "_v2" tables if present, else legacy SIZ.)
  2. CRSP-Compustat link table (ccmxpf_lnkhist).
  3. Compustat segment CUSTOMER file (supplier -> customer links, Cohen-Frazzini style).
  4. IBES detail EPS estimates reduced to (analyst, firm, year) pairs -> analyst co-coverage network.
  5. (optional, --optionm) OptionMetrics standardized 30-day ATM implied vol + 25-delta skew.
  6. (optional, --etf or --etf-only) daily price and shares outstanding of ~175 ETFs and leveraged ETFs, for
     leveraged-ETF AUM / rebalancing demand and ETF flows:
         python3 src/wrds_pull.py --user YOUR_WRDS_USERNAME --etf-only
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "wrds"    # git-ignored (data/); never write WRDS data into the public tree


ETF_TICKERS = """
    AAPD AAPU AGQ AMDL AMZD AMZU ARKK AVL BITO BOIL CONL CURE DBC DDM DFEN DIA DPST DRIP DRN DRV DUST DXD EEM
    EFA EMB ERX ERY ETHA EWG EWJ EWZ FAS FAZ FBTC FXB FXE FXI FXY GBTC GDX GDXJ GGLL GGLS GLD GLL GUSH HYG IBB
    IBIT IEF IGV IJR INDA ITA ITB IWM JDST JNK JNUG KBE KOLD KRE KWEB LABD LABU LQD MDY METD METU MIDU MSFD
    MSFU MSTU MSTX MSTZ MTUM MVV NAIL NFXL NUGT NVD NVDD NVDL NVDQ NVDU NVDX OIH PLTU PSQ QID QLD QQQ QUAL RETL
    ROM RSP RWM SCO SDOW SDS SH SHY SKF SLV SMH SOXL SOXS SOXX SPHB SPLV SPXL SPXS SPXU SPY SQQQ SSG SSO SVIX
    SVXY TBT TECL TECS TIP TLT TMF TMV TNA TQQQ TSLL TSLQ TSLR TSLS TSLT TSLZ TWM TZA UBT UCO UDOW UGL UNG UPRO
    USD USMV USO UTSL UUP UVIX UVXY UWM UYG VIXM VIXY VLUE VNQ VXX WANT XBI XHB XLB XLC XLE XLF XLI XLK XLP
    XLRE XLU XLV XLY XOP XRT YANG YINN ZSL
""".split()


def cols_of(db, lib, table):
    try:
        d = db.describe_table(lib, table)
        return set(d["name"].str.lower())
    except Exception:
        return set()


def has_table(db, lib, table):
    try:
        return table in db.list_tables(library=lib)
    except Exception:
        return False


def pull_crsp(db, out: Path, start: str, end: str):
    if has_table(db, "crsp", "dsf_v2"):
        c = cols_of(db, "crsp", "dsf_v2")
        want = ["permno", "permco", "dlycaldt", "dlyret", "dlyretx", "dlyprc", "dlyvol", "shrout", "dlycap",
                "siccd", "naics", "primaryexch", "ticker", "dlydelflg"]
        sel = ", ".join(x for x in want if x in c)
        filt = []
        for col, cond in [("sharetype", "= 'NS'"), ("securitytype", "= 'EQTY'"), ("securitysubtype", "= 'COM'"),
                          ("usincflg", "= 'Y'"), ("issuertype", "in ('ACOR','CORP')"),
                          ("primaryexch", "in ('N','A','Q')"), ("conditionaltype", "in ('RW','NW')"),
                          ("tradingstatusflg", "in ('A','D','H','S')")]:
            if col in c:
                filt.append(f"{col} {cond}")
        where = " and ".join(filt + [f"dlycaldt between '{start}' and '{end}'"])
        for y0 in range(int(start[:4]), int(end[:4]) + 1, 5):
            y1 = min(y0 + 4, int(end[:4]))
            q = (f"select {sel} from crsp.dsf_v2 where {where} "
                 f"and dlycaldt between '{y0}-01-01' and '{y1}-12-31'")
            df = db.raw_sql(q, date_cols=["dlycaldt"])
            df.to_parquet(out / f"crsp_dsf_{y0}_{y1}.parquet")
            print("dsf_v2", y0, y1, df.shape)
        if has_table(db, "crsp", "msf_v2"):
            cm = cols_of(db, "crsp", "msf_v2")
            wantm = ["permno", "permco", "mthcaldt", "mthret", "mthretx", "mthprc", "mthvol", "shrout", "mthcap",
                     "siccd", "primaryexch", "ticker"]
            selm = ", ".join(x for x in wantm if x in cm)
            wherem = " and ".join([f.replace("dlycaldt", "mthcaldt") for f in filt] +
                                  [f"mthcaldt between '{start}' and '{end}'"])
            dm = db.raw_sql(f"select {selm} from crsp.msf_v2 where {wherem}", date_cols=["mthcaldt"])
            dm.to_parquet(out / "crsp_msf.parquet")
            print("msf_v2", dm.shape)
    else:  # legacy SIZ tables
        names = db.raw_sql("select permno, namedt, nameendt, shrcd, exchcd, siccd, ticker from crsp.dsenames",
                           date_cols=["namedt", "nameendt"])
        names.to_parquet(out / "crsp_dsenames.parquet")
        dl = db.raw_sql("select permno, dlstdt, dlret, dlstcd from crsp.dsedelist", date_cols=["dlstdt"])
        dl.to_parquet(out / "crsp_dsedelist.parquet")
        for y0 in range(int(start[:4]), int(end[:4]) + 1, 5):
            y1 = min(y0 + 4, int(end[:4]))
            q = (f"select a.permno, a.date, a.ret, a.retx, a.prc, a.vol, a.shrout, a.cfacpr, a.cfacshr "
                 f"from crsp.dsf a join crsp.dsenames b on a.permno=b.permno "
                 f"and a.date between b.namedt and b.nameendt "
                 f"where b.shrcd in (10,11) and b.exchcd in (1,2,3) "
                 f"and a.date between '{y0}-01-01' and '{y1}-12-31'")
            df = db.raw_sql(q, date_cols=["date"])
            df.to_parquet(out / f"crsp_dsf_{y0}_{y1}.parquet")
            print("dsf", y0, y1, df.shape)
        dm = db.raw_sql(f"select a.permno, a.date, a.ret, a.retx, a.prc, a.vol, a.shrout from crsp.msf a "
                        f"where a.date between '{start}' and '{end}'", date_cols=["date"])
        dm.to_parquet(out / "crsp_msf.parquet")
        print("msf", dm.shape)


def pull_etfs(db, out: Path, start: str, end: str):
    """Daily price, return, volume and shares outstanding of the ETFs and leveraged ETFs used in round 3.

    AUM = |price| x shares outstanding gives the leveraged-ETF rebalancing demand L(L-1) AUM r_t and ETF
    creations/redemptions (changes in shares outstanding). Rows are selected by ticker, so check the permno
    history for reused tickers. Legacy shrout is in thousands of shares.
    """
    start = max(start, "1993-01-01")
    tick = ", ".join(f"'{t}'" for t in ETF_TICKERS)
    if has_table(db, "crsp", "dsf_v2"):
        c = cols_of(db, "crsp", "dsf_v2")
        want = ["permno", "dlycaldt", "ticker", "dlyprc", "dlyret", "dlyvol", "shrout", "dlycap",
                "securitytype", "securitysubtype", "primaryexch"]
        sel = ", ".join(x for x in want if x in c)
        df = db.raw_sql(f"select {sel} from crsp.dsf_v2 where ticker in ({tick}) "
                        f"and dlycaldt between '{start}' and '{end}'", date_cols=["dlycaldt"])
    else:
        df = db.raw_sql("select a.permno, a.date, b.ticker, b.shrcd, a.prc, a.ret, a.vol, a.shrout "
                        "from crsp.dsf a join crsp.dsenames b on a.permno=b.permno "
                        "and a.date between b.namedt and b.nameendt "
                        f"where b.ticker in ({tick}) and a.date between '{start}' and '{end}'", date_cols=["date"])
    df.to_parquet(out / "crsp_etf_daily.parquet")
    print("etf daily", df.shape)


def pull_links(db, out: Path):
    try:
        lk = db.raw_sql("select gvkey, lpermno as permno, linktype, linkprim, linkdt, linkenddt "
                        "from crsp.ccmxpf_lnkhist where linktype in ('LU','LC') and linkprim in ('P','C')",
                        date_cols=["linkdt", "linkenddt"])
        lk.to_parquet(out / "ccm_link.parquet")
        print("ccm link", lk.shape)
    except Exception as e:
        print("ccm link skipped:", e)


def pull_customers(db, out: Path):
    for lib, tab in [("compseg", "seg_customer"), ("compsegd", "seg_customer")]:
        if has_table(db, lib, tab):
            c = cols_of(db, lib, tab)
            want = ["gvkey", "srcdate", "datadate", "cid", "cnms", "ctype", "salecs", "sid", "stype", "gareac", "gareat"]
            sel = ", ".join(x for x in want if x in c)
            df = db.raw_sql(f"select {sel} from {lib}.{tab}")
            df.to_parquet(out / "comp_seg_customer.parquet")
            print("segment customers", df.shape)
            # company names for fuzzy-matching customer names -> gvkey
            nm = db.raw_sql("select gvkey, conm, conml, tic, cusip, sic, naics from comp.company")
            nm.to_parquet(out / "comp_company.parquet")
            print("comp.company", nm.shape)
            return
    print("Compustat segment customer table not found (ask WRDS support for 'Compustat Segments')")


def pull_ibes(db, out: Path, start: str):
    if not has_table(db, "ibes", "det_epsus"):
        print("IBES det_epsus not found; skipped")
        return
    q = (f"select distinct ticker, analys, extract(year from anndats) as yr from ibes.det_epsus "
         f"where measure='EPS' and fpi in ('1','2') and anndats >= '{max(start, '1983-01-01')}' and analys is not null")
    df = db.raw_sql(q)
    df.to_parquet(out / "ibes_coverage_pairs.parquet")
    print("ibes coverage pairs", df.shape)
    for lib, tab in [("wrdsapps_link_crsp_ibes", "ibcrsphist"), ("wrdsapps", "ibcrsphist")]:
        if has_table(db, lib, tab):
            lk = db.raw_sql(f"select * from {lib}.{tab}")
            lk.to_parquet(out / "ibes_crsp_link.parquet")
            print("ibes-crsp link", lk.shape)
            return
    print("IBES-CRSP link not found; can be built from CUSIP via ibes.idsum + crsp names")


def pull_optionm(db, out: Path, start: str):
    if not has_table(db, "optionm", "stdopd"):
        # table names are by year in some installs (vsurfdYYYY); keep it simple and report
        print("OptionMetrics std option table not found under that name; skipped")
        return
    q = (f"select secid, date, days, delta, cp_flag, impl_volatility from optionm.stdopd "
         f"where days=30 and date >= '{max(start, '1996-01-01')}'")
    df = db.raw_sql(q, date_cols=["date"])
    df.to_parquet(out / "optionm_std30.parquet")
    print("optionm", df.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output folder (default: data/wrds/, git-ignored)")
    ap.add_argument("--start", default="1963-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--optionm", action="store_true")
    ap.add_argument("--etf", action="store_true", help="also pull daily ETF / leveraged-ETF shares outstanding (AUM, flows)")
    ap.add_argument("--etf-only", action="store_true", help="pull only the ETF file")
    a = ap.parse_args()
    import wrds  # noqa: import here so --help works without it
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    db = wrds.Connection(wrds_username=a.user)
    if a.etf or a.etf_only:
        pull_etfs(db, out, a.start, a.end)
    if not a.etf_only:
        pull_crsp(db, out, a.start, a.end)
        pull_links(db, out)
        pull_customers(db, out)
        pull_ibes(db, out, a.start)
        if a.optionm:
            pull_optionm(db, out, a.start)
    db.close()
    print("done ->", out.resolve())


if __name__ == "__main__":
    main()
