"""Fetch live Korean ETF snapshots (Naver Finance), 5-year domestic ETF adjusted price
histories (yfinance .KS with FDR fallback), and 12-year long-term proxy histories (2015-2026).
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import FinanceDataReader as fdr
import numpy as np
import pandas as pd
import requests
import yfinance as yf

from src.universe import ETF_UNIVERSE, PROXY_TICKERS, get_universe_df

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


def ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def fetch_naver_etf_snapshot() -> pd.DataFrame:
    """Fetch live KRX ETF snapshot (price, NAV, AUM, trading value, 3M return) from Naver Finance."""
    url = "https://finance.naver.com/api/sise/etfItemList.nhn"
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    items = resp.json()["result"]["etfItemList"]
    df = pd.DataFrame(items)
    df = df.rename(
        columns={
            "itemcode": "ticker",
            "itemname": "live_name",
            "nowVal": "price_krw",
            "nav": "nav_krw",
            "amonut": "trade_value_m_krw",  # 백만 원
            "marketSum": "aum_100m_krw",    # 억 원
            "quant": "volume",
            "threeMonthEarnRate": "return_3m_pct",
        }
    )
    df["disparity_pct"] = np.where(
        df["nav_krw"] > 0, (df["price_krw"] - df["nav_krw"]) / df["nav_krw"] * 100.0, np.nan
    )
    df["snapshot_date"] = datetime.now().strftime("%Y-%m-%d")
    return df[
        [
            "ticker",
            "live_name",
            "price_krw",
            "nav_krw",
            "disparity_pct",
            "aum_100m_krw",
            "trade_value_m_krw",
            "volume",
            "return_3m_pct",
            "snapshot_date",
        ]
    ]


def fetch_domestic_etf_histories(
    start: str = "2020-01-01",
    end: str = "2026-12-31",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch daily adjusted close (total return) and raw close for all 47 domestic ETFs.

    Uses yfinance (`<ticker>.KS`, `auto_adjust=True`) for dividend-adjusted total return,
    and falls back to FinanceDataReader (Naver sise) for any ticker missing on Yahoo Finance.
    Also records trailing 12M dividend yield and average 60-day daily trading value.
    """
    tickers = [e.ticker for e in ETF_UNIVERSE]
    ks_symbols = [f"{t}.KS" for t in tickers]

    print(f"[fetch_data] Downloading yfinance adjusted histories for {len(tickers)} KRX ETFs...")
    raw_yf = yf.download(
        ks_symbols,
        start=start,
        end=end,
        auto_adjust=True,
        actions=True,
        progress=False,
        threads=True,
    )

    adj_close_dict: Dict[str, pd.Series] = {}
    div_yield_1y: Dict[str, float] = {}
    avg_val_60d: Dict[str, float] = {}
    data_source_map: Dict[str, str] = {}

    is_multi = isinstance(raw_yf.columns, pd.MultiIndex)
    for t in tickers:
        sym = f"{t}.KS"
        s_close = None
        s_div = None
        s_vol = None
        if is_multi and ("Close", sym) in raw_yf.columns:
            s_close = raw_yf[("Close", sym)].dropna()
            if ("Dividends", sym) in raw_yf.columns:
                s_div = raw_yf[("Dividends", sym)].fillna(0.0)
            if ("Volume", sym) in raw_yf.columns:
                s_vol = raw_yf[("Volume", sym)].dropna()

        # Check if yfinance returned valid recent data (within last 60 days and >= 30 rows)
        if s_close is not None and len(s_close) >= 30 and s_close.index.max() >= pd.Timestamp("2026-10-01"):
            adj_close_dict[t] = s_close
            data_source_map[t] = "yfinance_adj"
            # Compute trailing 12M dividend yield using unadjusted approximate price (last close)
            if s_div is not None and len(s_close) > 0:
                cutoff = s_close.index.max() - pd.DateOffset(years=1)
                recent_div = float(s_div.loc[s_div.index > cutoff].sum())
                last_p = float(s_close.iloc[-1])
                div_yield_1y[t] = (recent_div / last_p * 100.0) if last_p > 0 else 0.0
            else:
                div_yield_1y[t] = np.nan
            if s_vol is not None and len(s_vol) >= 20:
                common = s_close.index.intersection(s_vol.index)[-60:]
                avg_val_60d[t] = float((s_close.loc[common] * s_vol.loc[common]).mean() / 1e6)  # 백만 원
            else:
                avg_val_60d[t] = np.nan
        else:
            # Fallback to FinanceDataReader (Naver KRX price history)
            try:
                df_fdr = fdr.DataReader(t, start, end)
                if df_fdr is not None and len(df_fdr) >= 20 and "Close" in df_fdr.columns:
                    s_c = df_fdr["Close"].dropna()
                    adj_close_dict[t] = s_c
                    data_source_map[t] = "fdr_close"
                    div_yield_1y[t] = np.nan
                    if "Volume" in df_fdr.columns:
                        recent = df_fdr.tail(60)
                        avg_val_60d[t] = float((recent["Close"] * recent["Volume"]).mean() / 1e6)
                    else:
                        avg_val_60d[t] = np.nan
                else:
                    print(f"  [WARN] No history found for {t}")
            except Exception as exc:
                print(f"  [WARN] FDR fallback failed for {t}: {exc}")
            time.sleep(0.05)

    prices_df = pd.DataFrame(adj_close_dict).sort_index()
    prices_df.index.name = "Date"

    stats_rows = []
    for t in tickers:
        s = prices_df[t].dropna() if t in prices_df.columns else pd.Series(dtype=float)
        stats_rows.append(
            {
                "ticker": t,
                "history_start": s.index.min().strftime("%Y-%m-%d") if len(s) else None,
                "history_end": s.index.max().strftime("%Y-%m-%d") if len(s) else None,
                "trading_days": len(s),
                "avg_daily_val_60d_m_krw": round(avg_val_60d.get(t, np.nan), 2)
                if pd.notna(avg_val_60d.get(t, np.nan))
                else np.nan,
                "yf_div_yield_1y_pct": round(div_yield_1y.get(t, np.nan), 2)
                if pd.notna(div_yield_1y.get(t, np.nan))
                else np.nan,
                "price_source": data_source_map.get(t, "missing"),
            }
        )
    stats_df = pd.DataFrame(stats_rows)
    return prices_df, stats_df


def fetch_proxy_histories(
    start: str = "2015-01-01",
    end: str = "2026-12-31",
) -> pd.DataFrame:
    """Fetch 12-year (2015-2026) daily adjusted close prices sequentially with retry."""
    symbols = list(PROXY_TICKERS.keys())
    print(f"[fetch_data] Downloading 12-year proxy histories ({len(symbols)} symbols, sequential with retry)...")
    series_map: Dict[str, pd.Series] = {}

    for sym in symbols:
        fetched = None
        for attempt in range(1, 4):
            try:
                hist = yf.Ticker(sym).history(start=start, end=end, auto_adjust=True, timeout=20)
                if hist is not None and len(hist) >= 500 and "Close" in hist.columns:
                    s = hist["Close"].dropna()
                    s.index = pd.to_datetime(s.index).tz_localize(None)
                    fetched = s
                    break
            except Exception as exc:
                print(f"  [WARN] Attempt {attempt} failed for {sym}: {exc}")
            time.sleep(0.5 * attempt)

        if fetched is None:
            # Fallback to FinanceDataReader for KRX or US symbols
            fdr_sym = sym.replace(".KS", "") if sym.endswith(".KS") else ("USD/KRW" if sym == "KRW=X" else sym)
            try:
                df_f = fdr.DataReader(fdr_sym, start, end)
                if df_f is not None and len(df_f) >= 200 and "Close" in df_f.columns:
                    fetched = df_f["Close"].dropna()
                    print(f"  [INFO] {sym} fetched via FDR fallback ({len(fetched)} rows)")
            except Exception as exc:
                print(f"  [ERR] All fetch attempts failed for {sym}: {exc}")

        if fetched is not None:
            series_map[sym] = fetched
            print(f"  [OK] {sym:10s}: {len(fetched):4d} rows ({fetched.index.min().date()} ~ {fetched.index.max().date()})")
        time.sleep(0.15)

    close = pd.DataFrame(series_map).sort_index()
    close.index.name = "Date"
    return close


def run_fetch() -> None:
    ensure_dirs()
    uni_df = get_universe_df()
    snap_df = fetch_naver_etf_snapshot()
    merged_meta = uni_df.merge(snap_df, on="ticker", how="left")

    dom_prices, dom_stats = fetch_domestic_etf_histories(start="2020-01-01", end="2026-12-31")
    merged_meta = merged_meta.merge(dom_stats, on="ticker", how="left")

    proxy_prices = fetch_proxy_histories(start="2015-01-01", end="2026-12-31")

    # Persist raw datasets
    merged_meta.to_csv(RAW_DIR / "etf_universe_live.csv", index=False, encoding="utf-8-sig")
    dom_prices.to_csv(RAW_DIR / "domestic_etf_prices.csv", encoding="utf-8-sig")
    proxy_prices.to_csv(RAW_DIR / "proxy_prices_2015_2026.csv", encoding="utf-8-sig")

    summary = {
        "fetched_at": datetime.now().isoformat(),
        "universe_count": len(merged_meta),
        "live_matched_count": int(merged_meta["price_krw"].notna().sum()),
        "domestic_price_cols": len(dom_prices.columns),
        "domestic_date_range": [
            str(dom_prices.index.min().date()),
            str(dom_prices.index.max().date()),
        ],
        "proxy_cols": list(proxy_prices.columns),
        "proxy_date_range": [
            str(proxy_prices.index.min().date()),
            str(proxy_prices.index.max().date()),
        ],
    }
    (RAW_DIR / "fetch_metadata.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[fetch_data] Done! Summary:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_fetch()
