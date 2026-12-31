"""Dynamic Promising Sector ETF Watchlist & Monthly Macro-Regime Analyzer (Option 2).

Implements the conservative watch-only (0% core allocation) sector intelligence layer:
  1. Diagnoses the current monthly macro & market environment live:
       - US 10Y Treasury Yield (^TNX) level & 1M/3M trend
       - USD/KRW (KRW=X) 1M/3M direction
       - CBOE VIX (^VIX) & S&P500 risk-appetite regime
       - Style rotation (QQQ Growth vs SCHD Value/Dividend)
       - Regional leadership (US SPY in KRW vs KR KOSPI200)
  2. Evaluates the curated 15-ETF pension-eligible sector pool across 4 balanced pillars (100 pts):
       - Relative Strength & Trend (30 pts, with 1M/RSI overheat guard against FOMO chasing)
       - Risk-Adjusted Quality & Core Diversification (25 pts; rewards low 6M corr vs S&P500)
       - Dynamic Monthly Macro-Regime Fit (25 pts; adapts automatically as rates/FX/risk shift)
       - Pension Account Suitability (20 pts; real expense ratio, AUM, 60D liquidity, disparity)
  3. Runs a Live KRX Emerging Sector Radar across all 1,200+ KRX-listed ETFs (Naver Finance)
     to automatically surface newly rising liquid sector themes (AUM >= 1,500억, non-leveraged/inverse).
  4. Renders concise Markdown sections for both `monthly_analysis.py` and `quarterly_review.py`
     (which also render cleanly in HTML Gmail reports via `send_email.py`).
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import FinanceDataReader as fdr
import numpy as np
import pandas as pd
import yfinance as yf

from src.fetch_data import fetch_naver_etf_snapshot

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
SIM_DIR = ROOT_DIR / "data" / "simulation"

RISK_FREE_RATE = 0.03  # Consistent with src/screen_etfs.py

MACRO_SYMBOLS = ["^TNX", "^VIX", "KRW=X", "SPY", "QQQ", "SCHD", "069500.KS", "TLT"]

# Exclusion keywords for Live KRX Sector Radar (pure sector/thematic equity ETFs only)
RADAR_EXCL_KEYWORDS = (
    "레버리지", "인버스", "선물", "2X", "3X", "곱버스",
    "국채", "국고채", "회사채", "채권", "금융채", "전단채", "특수은행채", "하이일드", "단기",
    "CD금리", "CD1년", "KOFR", "SOFR", "머니마켓", "파킹", "금리",
    "커버드콜", "타겟", "프리미엄", "위클리",
    "S&P500", "나스닥100", "다우존스", "코스피", "코스닥", "200", "KRX300", "MSCI", "유로스톡스", "닛케이", "항셍",
    "TDF", "혼합", "배당다우존스", "고배당", "배당", "리츠", "밸류업", "ESG", "대형성장", "대형가치", "3개지수",
    "금현물", "은현물", "원유", "구리", "농산물", "달러",
    "삼성그룹", "현대차그룹", "코리아TOP10", "Top5Plus", "서학개미",
)


def _fetch_single_history(symbol: str, start: str, end: str, fdr_fallback: Optional[str] = None) -> pd.Series:
    """Fetch adjusted close series via yfinance with retries and optional FDR fallback."""
    for attempt in range(1, 3):
        try:
            hist = yf.Ticker(symbol).history(start=start, end=end, auto_adjust=True, timeout=15)
            if hist is not None and len(hist) >= 15 and "Close" in hist.columns:
                s = hist["Close"].dropna()
                s.index = pd.to_datetime(s.index).tz_localize(None)
                return s
        except Exception:
            time.sleep(0.3 * attempt)

    if fdr_fallback:
        try:
            df_f = fdr.DataReader(fdr_fallback, start, end)
            if df_f is not None and len(df_f) >= 15 and "Close" in df_f.columns:
                s = df_f["Close"].dropna()
                s.index = pd.to_datetime(s.index).tz_localize(None)
                return s
        except Exception:
            pass
    return pd.Series(dtype=float)


def _pct_change_n(s: pd.Series, n: int) -> float:
    if len(s) <= n or float(s.iloc[-n - 1]) == 0:
        return np.nan
    return float((s.iloc[-1] / s.iloc[-n - 1] - 1.0) * 100.0)


def _diff_n(s: pd.Series, n: int) -> float:
    if len(s) <= n:
        return np.nan
    return float(s.iloc[-1] - s.iloc[-n - 1])


def _calc_rsi14(s: pd.Series) -> float:
    if len(s) < 20:
        return np.nan
    delta = s.diff().dropna()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean()
    last_loss = float(loss.iloc[-1])
    last_gain = float(gain.iloc[-1])
    if pd.isna(last_gain) or pd.isna(last_loss):
        return np.nan
    if last_loss == 0:
        return 100.0
    rs = last_gain / last_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def diagnose_market_regime(as_of_end: Optional[str] = None) -> dict:
    """Fetch live macro indicators and classify the current monthly market environment."""
    end_dt = pd.Timestamp(as_of_end) if as_of_end else pd.Timestamp.now()
    fetch_end = (end_dt + timedelta(days=2)).strftime("%Y-%m-%d")
    fetch_start = (end_dt - timedelta(days=300)).strftime("%Y-%m-%d")

    series: Dict[str, pd.Series] = {}
    for sym in MACRO_SYMBOLS:
        fb = sym.replace(".KS", "") if sym.endswith(".KS") else ("USD/KRW" if sym == "KRW=X" else None)
        s = _fetch_single_history(sym, fetch_start, fetch_end, fdr_fallback=fb)
        if len(s) > 0:
            s = s.loc[: end_dt.strftime("%Y-%m-%d")]
            series[sym] = s

    # Fallback to local cached proxy CSV if any core series failed
    proxy_csv = RAW_DIR / "proxy_prices_2015_2026.csv"
    if proxy_csv.exists():
        px_cache = pd.read_csv(proxy_csv, index_col="Date", parse_dates=True)
        for sym in ["KRW=X", "SPY", "QQQ", "SCHD", "069500.KS", "TLT"]:
            if (sym not in series or len(series[sym]) < 65) and sym in px_cache.columns:
                series[sym] = px_cache[sym].dropna().loc[: end_dt.strftime("%Y-%m-%d")]

    def _last(sym: str) -> float:
        return float(series[sym].iloc[-1]) if sym in series and len(series[sym]) else np.nan

    us10y = _last("^TNX")
    us10y_1m_bp = _diff_n(series["^TNX"], 21) * 100.0 if "^TNX" in series else np.nan
    us10y_3m_bp = _diff_n(series["^TNX"], 63) * 100.0 if "^TNX" in series else np.nan

    vix = _last("^VIX")
    vix_1m_chg = _diff_n(series["^VIX"], 21) if "^VIX" in series else np.nan

    usdkrw = _last("KRW=X")
    usdkrw_1m = _pct_change_n(series["KRW=X"], 21) if "KRW=X" in series else np.nan
    usdkrw_3m = _pct_change_n(series["KRW=X"], 63) if "KRW=X" in series else np.nan

    spy_1m = _pct_change_n(series["SPY"], 21) if "SPY" in series else np.nan
    spy_3m = _pct_change_n(series["SPY"], 63) if "SPY" in series else np.nan
    qqq_3m = _pct_change_n(series["QQQ"], 63) if "QQQ" in series else np.nan
    schd_3m = _pct_change_n(series["SCHD"], 63) if "SCHD" in series else np.nan
    k200_3m = _pct_change_n(series["069500.KS"], 63) if "069500.KS" in series else np.nan
    tlt_3m = _pct_change_n(series["TLT"], 63) if "TLT" in series else np.nan

    if pd.notna(spy_3m) and pd.notna(usdkrw_3m):
        spy_krw_3m = ((1.0 + spy_3m / 100.0) * (1.0 + usdkrw_3m / 100.0) - 1.0) * 100.0
    else:
        spy_krw_3m = spy_3m

    style_spread = (qqq_3m - schd_3m) if (pd.notna(qqq_3m) and pd.notna(schd_3m)) else 0.0
    region_spread = (spy_krw_3m - k200_3m) if (pd.notna(spy_krw_3m) and pd.notna(k200_3m)) else 0.0

    # Classify 5 macro axes
    if pd.notna(us10y_3m_bp) and us10y_3m_bp <= -25.0:
        rates_code, rates_label = "falling", "금리 하락 (완화)"
    elif pd.notna(us10y_3m_bp) and us10y_3m_bp >= 25.0:
        rates_code, rates_label = "rising", "금리 상승 (긴축 압박)"
    elif pd.notna(us10y) and us10y >= 4.25:
        rates_code, rates_label = "high_flat", "고금리 유지 (4.25%+)"
    else:
        rates_code, rates_label = "stable", "금리 안정 (중립)"

    if pd.notna(usdkrw_3m) and usdkrw_3m >= 2.0:
        fx_code, fx_label = "usd_strong", "달러 강세 (원화 약세)"
    elif pd.notna(usdkrw_3m) and usdkrw_3m <= -2.0:
        fx_code, fx_label = "krw_strong", "원화 강세 (달러 약세)"
    else:
        fx_code, fx_label = "neutral", "환율 박스권 (중립)"

    if (pd.notna(vix) and vix >= 24.0) or (pd.notna(spy_3m) and spy_3m <= -5.0):
        risk_code, risk_label = "risk_off", "Risk-Off (변동성 경계·방어)"
    elif (pd.notna(vix) and vix < 18.0) and (pd.notna(spy_3m) and spy_3m > 0.0):
        risk_code, risk_label = "risk_on", "Risk-On (안정적 위험선호)"
    else:
        risk_code, risk_label = "neutral", "혼조·순환매 (선별 장세)"

    if style_spread >= 3.0:
        style_code, style_label = "growth", "성장·빅테크 주도"
    elif style_spread <= -3.0:
        style_code, style_label = "value", "가치·배당 순환매"
    else:
        style_code, style_label = "balanced", "성장·가치 균형"

    if region_spread >= 3.0:
        region_code, region_label = "us", "미국 증시 상대 강세"
    elif region_spread <= -3.0:
        region_code, region_label = "kr", "한국 증시 상대 강세"
    else:
        region_code, region_label = "balanced", "한·미 증시 균형"

    # Build human-readable regime playbook
    favorable_traits = []
    caution_traits = []
    if rates_code in ("rising", "high_flat"):
        favorable_traits.append("고금리 내성 섹터(금융·방산·조선·실적 가치주)")
        caution_traits.append("고밸류 금리민감 성장주(밸류에이션 부담 점검)")
    elif rates_code == "falling":
        favorable_traits.append("금리 하락 수혜 섹터(바이오·AI 소프트웨어·로봇)")
    else:
        favorable_traits.append("실적 가시성 높은 구조적 성장(AI 전력·인프라·헬스케어)")

    if fx_code == "usd_strong":
        favorable_traits.append("달러 강세 수혜(미국 UH 섹터·국내 수출주)")
    elif fx_code == "krw_strong":
        favorable_traits.append("원화 강세 국면(국내 주도 섹터·내수/금융·밸류업)")
        caution_traits.append("환노출(UH) 해외 테마의 원화 환산 수익률 둔화")

    if risk_code == "risk_off":
        favorable_traits.append("저변동·방어형 섹터(바이오/헬스케어·방산·고배당 금융)")
        caution_traits.append("고베타 집중 테마(반도체·신규 테마) 추격 매수 자제")
    elif risk_code == "risk_on":
        favorable_traits.append("위험선호 우호(AI 인프라·로봇·반도체/성장 테마 선별)")

    if style_code == "value":
        favorable_traits.append("빅테크 외 순환매 섹터(금융·자동차·방산·인프라)")
    elif style_code == "growth":
        favorable_traits.append("AI·테크 실적 성장 리더십 지속")

    headline = f"{rates_label} · {fx_label} · {risk_label} · {region_label}"

    return {
        "as_of_date": end_dt.strftime("%Y-%m-%d"),
        "indicators": {
            "us10y_pct": round(us10y, 2) if pd.notna(us10y) else None,
            "us10y_1m_chg_bp": round(us10y_1m_bp, 1) if pd.notna(us10y_1m_bp) else None,
            "us10y_3m_chg_bp": round(us10y_3m_bp, 1) if pd.notna(us10y_3m_bp) else None,
            "vix_level": round(vix, 2) if pd.notna(vix) else None,
            "vix_1m_chg": round(vix_1m_chg, 2) if pd.notna(vix_1m_chg) else None,
            "usdkrw_level": round(usdkrw, 1) if pd.notna(usdkrw) else None,
            "usdkrw_1m_pct": round(usdkrw_1m, 2) if pd.notna(usdkrw_1m) else None,
            "usdkrw_3m_pct": round(usdkrw_3m, 2) if pd.notna(usdkrw_3m) else None,
            "spy_1m_pct": round(spy_1m, 2) if pd.notna(spy_1m) else None,
            "spy_3m_pct": round(spy_3m, 2) if pd.notna(spy_3m) else None,
            "qqq_3m_pct": round(qqq_3m, 2) if pd.notna(qqq_3m) else None,
            "schd_3m_pct": round(schd_3m, 2) if pd.notna(schd_3m) else None,
            "kospi200_3m_pct": round(k200_3m, 2) if pd.notna(k200_3m) else None,
            "tlt_3m_pct": round(tlt_3m, 2) if pd.notna(tlt_3m) else None,
            "style_spread_3m_pctp": round(style_spread, 2),
            "region_spread_3m_pctp": round(region_spread, 2),
        },
        "regime": {
            "rates_code": rates_code,
            "rates_label": rates_label,
            "fx_code": fx_code,
            "fx_label": fx_label,
            "risk_code": risk_code,
            "risk_label": risk_label,
            "style_code": style_code,
            "style_label": style_label,
            "region_code": region_code,
            "region_label": region_label,
            "headline": headline,
        },
        "favorable_traits": favorable_traits,
        "caution_traits": caution_traits,
    }


def _score_regime_fit(profile: dict, regime: dict) -> Tuple[float, List[str], List[str]]:
    """Compute dynamic 0~25pt macro-regime fit score with separate positive and headwind tags."""
    pts = 0.0
    pos_tags: List[str] = []
    caut_tags: List[str] = []

    # 1. Interest rate axis (max 5)
    r_now = regime["rates_code"]
    r_pref = profile.get("rates", "neutral_or_falling")
    rate_matrix = {
        "falling": {"falling": 5.0, "neutral_or_falling": 4.5, "high_or_rising": 2.0},
        "stable": {"falling": 4.0, "neutral_or_falling": 4.5, "high_or_rising": 3.5},
        "high_flat": {"falling": 2.0, "neutral_or_falling": 3.0, "high_or_rising": 5.0},
        "rising": {"falling": 1.0, "neutral_or_falling": 2.0, "high_or_rising": 5.0},
    }
    r_pt = rate_matrix.get(r_now, {}).get(r_pref, 3.0)
    pts += r_pt
    if r_pt >= 4.5:
        pos_tags.append("금리환경 우호")
    elif r_pt <= 2.0:
        caut_tags.append("고금리 부담")

    # 2. FX axis (max 5)
    f_now = regime["fx_code"]
    f_pref = profile.get("fx", "neutral")
    fx_matrix = {
        "usd_strong": {"usd_strong": 5.0, "neutral": 3.0, "krw_strong": 1.5},
        "neutral": {"usd_strong": 3.5, "neutral": 4.0, "krw_strong": 3.5},
        "krw_strong": {"usd_strong": 1.5, "neutral": 3.5, "krw_strong": 5.0},
    }
    f_pt = fx_matrix.get(f_now, {}).get(f_pref, 3.0)
    pts += f_pt
    if f_pt >= 4.5:
        pos_tags.append("환율 수혜")
    elif f_pt <= 2.0:
        caut_tags.append("환율 역풍")

    # 3. Risk appetite axis (max 5)
    k_now = regime["risk_code"]
    k_pref = profile.get("risk", "risk_on_or_neutral")
    risk_matrix = {
        "risk_on": {"risk_on": 5.0, "risk_on_or_neutral": 4.5, "risk_off_or_neutral": 3.0},
        "neutral": {"risk_on": 3.0, "risk_on_or_neutral": 4.0, "risk_off_or_neutral": 4.0},
        "risk_off": {"risk_on": 1.0, "risk_on_or_neutral": 2.0, "risk_off_or_neutral": 5.0},
    }
    k_pt = risk_matrix.get(k_now, {}).get(k_pref, 3.0)
    pts += k_pt
    if k_pt >= 4.5:
        pos_tags.append("위험선호 부합")
    elif k_pt <= 2.0:
        caut_tags.append("변동성 경계")

    # 4. Style rotation axis (max 5)
    s_now = regime["style_code"]
    s_pref = profile.get("style", "balanced")
    style_matrix = {
        "growth": {"growth": 5.0, "growth_or_balanced": 4.5, "balanced": 3.5, "value_or_balanced": 2.5, "value": 1.5},
        "balanced": {"growth": 3.5, "growth_or_balanced": 4.0, "balanced": 4.5, "value_or_balanced": 4.0, "value": 3.5},
        "value": {"growth": 1.5, "growth_or_balanced": 2.5, "balanced": 3.5, "value_or_balanced": 4.5, "value": 5.0},
    }
    s_pt = style_matrix.get(s_now, {}).get(s_pref, 3.0)
    pts += s_pt
    if s_pt >= 4.5:
        pos_tags.append("스타일 순환매 부합")
    elif s_pt <= 2.0:
        caut_tags.append("스타일 비우호")

    # 5. Regional leadership axis (max 5)
    g_now = regime["region_code"]
    g_pref = profile.get("region_tilt", "us")
    reg_matrix = {
        "us": {"us": 5.0, "kr": 2.0},
        "balanced": {"us": 3.5, "kr": 3.5},
        "kr": {"us": 2.0, "kr": 5.0},
    }
    g_pt = reg_matrix.get(g_now, {}).get(g_pref, 3.0)
    pts += g_pt
    if g_pt >= 4.5:
        pos_tags.append("지역 주도권 우호")
    elif g_pt <= 2.0:
        caut_tags.append("지역 상대약세")

    return round(pts, 1), pos_tags, caut_tags


def scan_krx_emerging_sectors(
    snap_df: pd.DataFrame,
    watchlist_tickers: set[str],
    min_aum_100m: float = 1500.0,
    min_trade_val_m: float = 1000.0,
    top_n: int = 5,
) -> List[dict]:
    """Scan all 1,200+ KRX ETFs from Naver Finance to spot newly rising pure sector themes."""
    if snap_df is None or len(snap_df) == 0:
        return []

    df = snap_df.copy()
    df["return_3m_pct"] = pd.to_numeric(df["return_3m_pct"], errors="coerce")
    df["aum_100m_krw"] = pd.to_numeric(df["aum_100m_krw"], errors="coerce")
    df["trade_value_m_krw"] = pd.to_numeric(df["trade_value_m_krw"], errors="coerce")

    def _is_pure_sector(name: str) -> bool:
        if not isinstance(name, str):
            return False
        return not any(kw in name for kw in RADAR_EXCL_KEYWORDS)

    mask = (
        (df["aum_100m_krw"] >= min_aum_100m)
        & (df["trade_value_m_krw"] >= min_trade_val_m)
        & df["return_3m_pct"].notna()
        & df["live_name"].apply(_is_pure_sector)
    )
    cand = df[mask].sort_values("return_3m_pct", ascending=False).head(top_n)
    rows = []
    for _, r in cand.iterrows():
        t = str(r["ticker"])
        rows.append(
            {
                "ticker": t,
                "name": str(r["live_name"]),
                "price_krw": int(r["price_krw"]) if pd.notna(r["price_krw"]) else 0,
                "aum_100m_krw": int(r["aum_100m_krw"]) if pd.notna(r["aum_100m_krw"]) else 0,
                "trade_value_m_krw": int(r["trade_value_m_krw"]) if pd.notna(r["trade_value_m_krw"]) else 0,
                "return_3m_pct": round(float(r["return_3m_pct"]), 2),
                "status": "워치리스트 포함" if t in watchlist_tickers else "신규 레이더 포착",
            }
        )
    return rows


def evaluate_sector_watchlist(
    strategy_cfg: dict,
    as_of_end: Optional[str] = None,
    label: Optional[str] = None,
) -> dict:
    """Run full monthly dynamic sector watchlist evaluation and persist JSON/CSV snapshots."""
    wl_cfg = strategy_cfg.get("sector_watchlist", {})
    if not wl_cfg.get("enabled", False):
        return {"enabled": False}

    gov = wl_cfg.get("governance", {})
    candidates = wl_cfg.get("candidates", [])
    overheat_1m = float(gov.get("overheat_1m_return_pct", 15.0))
    overheat_rsi = float(gov.get("overheat_rsi14", 75.0))

    end_dt = pd.Timestamp(as_of_end) if as_of_end else pd.Timestamp.now()
    fetch_end = (end_dt + timedelta(days=2)).strftime("%Y-%m-%d")
    fetch_start = (end_dt - timedelta(days=560)).strftime("%Y-%m-%d")

    # 1. Diagnose current macro regime
    macro = diagnose_market_regime(as_of_end=end_dt.strftime("%Y-%m-%d"))

    # 2. Fetch live KRX snapshot from Naver Finance
    try:
        snap_df = fetch_naver_etf_snapshot()
    except Exception as exc:
        print(f"  [WARN] Naver ETF snapshot failed in sector_watchlist: {exc}")
        snap_df = pd.DataFrame()
    snap_map = snap_df.set_index("ticker") if len(snap_df) else pd.DataFrame()

    # 3. Fetch daily adjusted close histories for benchmarks + 15 sector ETFs
    bm_tickers = ["360200", "367380", "148020"]
    all_tickers = sorted(set(bm_tickers + [c["ticker"] for c in candidates]))

    price_map: Dict[str, pd.Series] = {}
    vol_map: Dict[str, float] = {}

    for t in all_tickers:
        sym = f"{t}.KS"
        s_close = pd.Series(dtype=float)
        avg_val = np.nan
        try:
            hist = yf.Ticker(sym).history(start=fetch_start, end=fetch_end, auto_adjust=True, timeout=15)
            if hist is not None and len(hist) >= 30 and "Close" in hist.columns:
                idx = pd.to_datetime(hist.index).tz_localize(None)
                s_c = pd.Series(hist["Close"].values, index=idx).dropna().loc[: end_dt.strftime("%Y-%m-%d")]
                s_close = s_c
                if "Volume" in hist.columns:
                    s_v = pd.Series(hist["Volume"].values, index=idx).dropna().loc[: end_dt.strftime("%Y-%m-%d")]
                    common = s_c.index.intersection(s_v.index)[-60:]
                    if len(common) >= 10:
                        avg_val = float((s_c.loc[common] * s_v.loc[common]).mean() / 1e6)
        except Exception:
            pass

        if len(s_close) < 30:
            try:
                df_f = fdr.DataReader(t, fetch_start, fetch_end)
                if df_f is not None and len(df_f) >= 20 and "Close" in df_f.columns:
                    df_f.index = pd.to_datetime(df_f.index).tz_localize(None)
                    df_f = df_f.loc[: end_dt.strftime("%Y-%m-%d")]
                    s_close = df_f["Close"].dropna()
                    if "Volume" in df_f.columns:
                        rec = df_f.tail(60)
                        avg_val = float((rec["Close"] * rec["Volume"]).mean() / 1e6)
            except Exception:
                pass

        if len(s_close) > 0:
            price_map[t] = s_close
        vol_map[t] = avg_val
        time.sleep(0.04)

    sp500_s = price_map.get("360200", pd.Series(dtype=float))
    k200_s = price_map.get("148020", pd.Series(dtype=float))
    sp500_3m = _pct_change_n(sp500_s, 63)
    sp500_1y = _pct_change_n(sp500_s, 250)
    k200_3m = _pct_change_n(k200_s, 63)

    # S&P500 1Y Sharpe for promotion governance comparison
    sp500_sharpe_1y = np.nan
    if len(sp500_s) >= 120:
        sp_ret = sp500_s.tail(252).pct_change().dropna()
        ann_r = (sp500_s.iloc[-1] / sp500_s.iloc[-min(len(sp500_s), 252)] ) ** (252.0 / max(len(sp_ret), 1)) - 1.0
        ann_v = float(sp_ret.std() * np.sqrt(252))
        sp500_sharpe_1y = round(float((ann_r - RISK_FREE_RATE) / ann_v), 3) if ann_v > 0 else np.nan

    sp500_daily_6m = sp500_s.tail(126).pct_change().dropna() if len(sp500_s) >= 60 else pd.Series(dtype=float)

    rows = []
    for c in candidates:
        t = c["ticker"]
        s = price_map.get(t, pd.Series(dtype=float))
        if len(s) < 30:
            continue

        snap_row = snap_map.loc[t] if (len(snap_map) and t in snap_map.index) else None
        price_krw = int(snap_row["price_krw"]) if (snap_row is not None and pd.notna(snap_row["price_krw"])) else int(round(float(s.iloc[-1])))
        aum_100m = int(snap_row["aum_100m_krw"]) if (snap_row is not None and pd.notna(snap_row["aum_100m_krw"])) else 0
        disparity = round(float(snap_row["disparity_pct"]), 2) if (snap_row is not None and pd.notna(snap_row["disparity_pct"])) else 0.0
        liq_60d = vol_map.get(t, np.nan)
        if pd.isna(liq_60d) and snap_row is not None and pd.notna(snap_row["trade_value_m_krw"]):
            liq_60d = float(snap_row["trade_value_m_krw"])

        ret_1m = _pct_change_n(s, 21)
        ret_3m = _pct_change_n(s, 63)
        ret_6m = _pct_change_n(s, 126)
        ret_1y = _pct_change_n(s, 250) if len(s) > 250 else _pct_change_n(s, len(s) - 1)

        bm_ticker = c.get("benchmark", "360200")
        bm_3m = sp500_3m if bm_ticker == "360200" else k200_3m
        excess_3m_sp500 = (ret_3m - sp500_3m) if (pd.notna(ret_3m) and pd.notna(sp500_3m)) else np.nan
        excess_3m_bm = (ret_3m - bm_3m) if (pd.notna(ret_3m) and pd.notna(bm_3m)) else np.nan

        # 1Y risk metrics
        s_1y = s.tail(252)
        dret_1y = s_1y.pct_change().dropna()
        ann_vol = float(dret_1y.std() * np.sqrt(252)) if len(dret_1y) >= 20 else np.nan
        ann_ret = float((s_1y.iloc[-1] / s_1y.iloc[0]) ** (252.0 / max(len(dret_1y), 1)) - 1.0) if len(dret_1y) >= 20 else np.nan
        sharpe_1y = float((ann_ret - RISK_FREE_RATE) / ann_vol) if (pd.notna(ann_vol) and ann_vol > 0) else np.nan
        mdd_1y = float((s_1y / s_1y.cummax() - 1.0).min() * 100.0) if len(s_1y) >= 20 else np.nan

        # 6M correlation vs core S&P500 (360200)
        dret_6m = s.tail(126).pct_change().dropna()
        corr_sp500 = np.nan
        if len(dret_6m) >= 30 and len(sp500_daily_6m) >= 30:
            aligned = pd.concat([dret_6m, sp500_daily_6m], axis=1).dropna()
            if len(aligned) >= 30:
                corr_sp500 = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))

        # Technical trend & overheat check
        ma60 = float(s.tail(60).mean()) if len(s) >= 60 else float(s.mean())
        ma120 = float(s.tail(120).mean()) if len(s) >= 120 else float(s.mean())
        above_ma60 = float(s.iloc[-1]) >= ma60
        above_ma120 = float(s.iloc[-1]) >= ma120
        rsi14 = _calc_rsi14(s)
        overheated = (pd.notna(ret_1m) and ret_1m >= overheat_1m) or (pd.notna(rsi14) and rsi14 >= overheat_rsi)

        # --- Pillar 1: Relative Strength & Trend (30 pts, with overheat guard) ---
        ex_bm_pt = float(np.clip(7.5 + (excess_3m_bm if pd.notna(excess_3m_bm) else 0.0) * 0.5, 0.0, 15.0))
        ex_sp_pt = float(np.clip(4.0 + (excess_3m_sp500 if pd.notna(excess_3m_sp500) else 0.0) * 0.27, 0.0, 8.0))
        trend_pt = (4.0 if above_ma60 else 0.0) + (3.0 if above_ma120 else 0.0)
        overheat_pen = 6.0 if overheated else 0.0
        momentum_score = round(max(0.0, ex_bm_pt + ex_sp_pt + trend_pt - overheat_pen), 1)

        # --- Pillar 2: Risk-Adjusted Quality & Core Diversification (25 pts) ---
        sh_pt = float(np.clip(5.0 + (sharpe_1y if pd.notna(sharpe_1y) else 0.0) * 4.5, 0.0, 12.0))
        mdd_pt = float(np.clip(6.0 + ((mdd_1y if pd.notna(mdd_1y) else -30.0) + 15.0) * 0.17, 0.0, 6.0))
        if pd.isna(corr_sp500):
            div_pt = 3.5
        elif corr_sp500 <= 0.35:
            div_pt = 7.0
        elif corr_sp500 <= 0.55:
            div_pt = 5.5
        elif corr_sp500 <= 0.75:
            div_pt = 3.5
        else:
            div_pt = 1.0
        quality_div_score = round(sh_pt + mdd_pt + div_pt, 1)

        # --- Pillar 3: Dynamic Monthly Macro-Regime Fit (25 pts) ---
        regime_fit_score, pos_tags, caut_tags = _score_regime_fit(c.get("regime_profile", {}), macro["regime"])
        if pd.notna(corr_sp500) and corr_sp500 <= 0.45:
            pos_tags.append(f"저상관({corr_sp500:.2f})")

        # --- Pillar 4: Pension Suitability: Cost, AUM, Liquidity, Disparity (20 pts) ---
        exp_pct = float(c["real_expense_pct"])
        cost_pt = float(np.clip(8.0 - max(0.0, exp_pct - 0.35) * 10.0, 0.5, 8.0))
        if aum_100m >= 10000:
            aum_pt = 6.0
        elif aum_100m >= 5000:
            aum_pt = 5.0
        elif aum_100m >= 2000:
            aum_pt = 3.5
        elif aum_100m >= 1000:
            aum_pt = 2.0
        else:
            aum_pt = 0.5
        liq_val = float(liq_60d) if pd.notna(liq_60d) else 0.0
        if liq_val >= 10000:
            liq_pt = 4.0
        elif liq_val >= 3000:
            liq_pt = 3.0
        elif liq_val >= 1000:
            liq_pt = 2.0
        elif liq_val >= 500:
            liq_pt = 1.2
        else:
            liq_pt = 0.5
        disp_pt = 2.0 if abs(disparity) <= 0.30 else (1.2 if abs(disparity) <= 0.70 else 0.0)
        pension_fit_score = round(cost_pt + aum_pt + liq_pt + disp_pt, 1)

        total_score = round(momentum_score + quality_div_score + regime_fit_score + pension_fit_score, 1)

        rows.append(
            {
                "ticker": t,
                "name": c["name"],
                "theme": c["theme"],
                "region": c["region"],
                "fx_hedged": c["fx_hedged"],
                "price_krw": price_krw,
                "aum_100m_krw": aum_100m,
                "liq_60d_m_krw": round(liq_val, 1),
                "disparity_pct": disparity,
                "real_expense_pct": exp_pct,
                "expense_verified_kofia": bool(c.get("expense_verified_kofia", False)),
                "ret_1m_pct": round(ret_1m, 2) if pd.notna(ret_1m) else None,
                "ret_3m_pct": round(ret_3m, 2) if pd.notna(ret_3m) else None,
                "ret_6m_pct": round(ret_6m, 2) if pd.notna(ret_6m) else None,
                "ret_1y_pct": round(ret_1y, 2) if pd.notna(ret_1y) else None,
                "excess_3m_vs_sp500_pctp": round(excess_3m_sp500, 2) if pd.notna(excess_3m_sp500) else None,
                "excess_3m_vs_bm_pctp": round(excess_3m_bm, 2) if pd.notna(excess_3m_bm) else None,
                "sharpe_1y": round(sharpe_1y, 2) if pd.notna(sharpe_1y) else None,
                "mdd_1y_pct": round(mdd_1y, 1) if pd.notna(mdd_1y) else None,
                "corr_sp500_6m": round(corr_sp500, 2) if pd.notna(corr_sp500) else None,
                "rsi_14": round(rsi14, 1) if pd.notna(rsi14) else None,
                "above_ma60": above_ma60,
                "above_ma120": above_ma120,
                "overheated": overheated,
                "momentum_score": momentum_score,
                "quality_div_score": quality_div_score,
                "regime_fit_score": regime_fit_score,
                "pension_fit_score": pension_fit_score,
                "total_score": total_score,
                "regime_tags": pos_tags,
                "caution_tags": caut_tags,
                "thesis": c.get("thesis", ""),
                "beats_sp500_sharpe": bool(pd.notna(sharpe_1y) and pd.notna(sp500_sharpe_1y) and sharpe_1y > sp500_sharpe_1y),
            }
        )

    # Sort descending by total_score and assign rank & monthly actionable signal
    rows.sort(key=lambda x: (-x["total_score"], -(x["regime_fit_score"])))
    top_pick_count = 0
    for idx, r in enumerate(rows, start=1):
        r["rank"] = idx
        trend_ok = r["above_ma60"] or (r["ret_3m_pct"] is not None and r["ret_3m_pct"] >= -5.0) or (
            r["ret_1m_pct"] is not None and r["ret_1m_pct"] > 0.0
        )
        if r["overheated"]:
            r["signal"] = "과열 주의 (추격 금지)"
        elif top_pick_count < 3 and r["total_score"] >= 58.0 and r["regime_fit_score"] >= 16.0 and trend_ok:
            r["signal"] = "유망 관심 (Top Pick)"
            top_pick_count += 1
        elif (
            r["ret_3m_pct"] is not None
            and r["ret_3m_pct"] <= -15.0
            and r["ret_1m_pct"] is not None
            and r["ret_1m_pct"] > 0.0
            and r["regime_fit_score"] >= 15.0
        ):
            r["signal"] = "역발상 관심 (조정 반등)"
        elif r["total_score"] >= 58.0 and r["regime_fit_score"] >= 16.0 and not trend_ok:
            r["signal"] = "조정 대기 (추세 확인)"
        elif r["total_score"] >= 50.0:
            r["signal"] = "중립 관찰"
        else:
            r["signal"] = "관망 (비적합)"

    # 4. Live KRX Emerging Sector Radar
    wl_tickers = {c["ticker"] for c in candidates}
    radar = scan_krx_emerging_sectors(
        snap_df,
        watchlist_tickers=wl_tickers,
        min_aum_100m=float(gov.get("radar_min_aum_100m_krw", 1500)),
        min_trade_val_m=float(gov.get("radar_min_trade_val_m_krw", 1000)),
        top_n=5,
    )

    result = {
        "enabled": True,
        "mode": wl_cfg.get("mode", "watch_only_option2"),
        "core_allocation_pct": 0.0,
        "generated_at": datetime.now().isoformat(),
        "as_of_date": end_dt.strftime("%Y-%m-%d"),
        "benchmarks": {
            "sp500_360200_3m_pct": round(sp500_3m, 2) if pd.notna(sp500_3m) else None,
            "sp500_360200_1y_pct": round(sp500_1y, 2) if pd.notna(sp500_1y) else None,
            "sp500_360200_sharpe_1y": sp500_sharpe_1y if pd.notna(sp500_sharpe_1y) else None,
            "kospi200_148020_3m_pct": round(k200_3m, 2) if pd.notna(k200_3m) else None,
        },
        "macro": macro,
        "rankings": rows,
        "top_picks": [r for r in rows if r["signal"].startswith("유망 관심")][:3],
        "contrarian_picks": [r for r in rows if r["signal"].startswith("역발상 관심")][:2],
        "overheated_alerts": [r for r in rows if r["overheated"]],
        "krx_emerging_radar": radar,
        "promotion_rule": gov.get("promotion_rule", ""),
    }

    # Persist artifacts
    SIM_DIR.mkdir(parents=True, exist_ok=True)
    if label:
        (SIM_DIR / f"sector_watchlist_{label}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    if rows:
        pd.DataFrame(rows).to_csv(SIM_DIR / "sector_watchlist_latest.csv", index=False, encoding="utf-8-sig")

    return result


def summarize_watchlist_continuity(is_live: bool = False) -> dict:
    """Scan saved monthly watchlist JSONs to check multi-month Top-3 persistence for quarterly review."""
    files = sorted(SIM_DIR.glob("sector_watchlist_*.json"))
    relevant = []
    for f in files:
        name = f.stem
        # Only count monthly snapshots so quarterly snapshots do not double-count the same month
        if "_Q" in name:
            continue
        if is_live and ("rehearsal" in name or "test" in name):
            continue
        if not is_live and not ("rehearsal" in name or "test" in name):
            continue
        try:
            relevant.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            continue

    recent = relevant[-6:]  # up to 6 months (2 quarters)
    counts: Dict[str, dict] = {}
    for snap in recent:
        for r in snap.get("rankings", [])[:3]:
            t = r["ticker"]
            entry = counts.setdefault(
                t,
                {"ticker": t, "name": r["name"], "theme": r["theme"], "top3_months": 0, "sharpe_beats_months": 0},
            )
            entry["top3_months"] += 1
            if r.get("beats_sp500_sharpe"):
                entry["sharpe_beats_months"] += 1

    ranked = sorted(counts.values(), key=lambda x: (-x["top3_months"], -x["sharpe_beats_months"]))
    promotion_candidates = [x for x in ranked if x["top3_months"] >= 6 and x["sharpe_beats_months"] >= 4]
    return {
        "months_tracked": len(recent),
        "recurring_top3": ranked[:5],
        "promotion_candidates": promotion_candidates,
    }


def _fmt_pct(val: Optional[float], signed: bool = True) -> str:
    if val is None or pd.isna(val):
        return "-"
    return f"{val:+.1f}%" if signed else f"{val:.1f}%"


def _fmt_num(val: Optional[float], fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or pd.isna(val):
        return "-"
    return f"{val:{fmt}}{suffix}"


def render_watchlist_markdown(
    wl: dict,
    section_num: int = 4,
    is_quarterly: bool = False,
    is_live: bool = False,
) -> List[str]:
    """Render email-safe Markdown section for monthly_analysis or quarterly_review."""
    if not wl or not wl.get("enabled"):
        return []

    macro = wl["macro"]
    ind = macro["indicators"]
    reg = macro["regime"]
    bm = wl["benchmarks"]
    rows = wl["rankings"]
    top_picks = wl["top_picks"]
    wait_picks = [r for r in rows if r["signal"].startswith("조정 대기")][:2]
    contrarian = wl["contrarian_picks"]
    overheated = wl["overheated_alerts"]
    radar = wl["krx_emerging_radar"]

    title = (
        f"## {section_num}. 유망 섹터 ETF 워치리스트 분기 점검 (관찰 전용 · 코어 비중 0%)"
        if is_quarterly
        else f"## {section_num}. 유망 섹터 ETF 동적 워치리스트 (월간 환경 맞춤 분석 · 관찰 전용)"
    )

    lines = [
        "",
        "---",
        "",
        title,
        "",
        "> **운영 원칙 (안 2 · 관찰 전용)**: 코어 포트폴리오(모델 A/B/C)의 섹터 비중은 **0%를 유지**합니다. 본 섹션은 매월 변화하는 거시·시장 환경과 KRX 전 종목 수급을 반영해 **현재 국면에서 유리한 섹터와 추격 금지 과열 섹터**를 객관적으로 기록·검증합니다.",
        "",
        f"### {section_num}-1. {'분기말' if is_quarterly else '이달의'} 거시·시장 환경 진단",
        "",
        f"- **종합 국면**: **{reg['headline']}**",
        f"- **금리·채권**: 미국채 10년물 **{_fmt_num(ind.get('us10y_pct'), '.2f', '%')}** (1M `{_fmt_num(ind.get('us10y_1m_chg_bp'), '+.0f', 'bp')}`; 3M `{_fmt_num(ind.get('us10y_3m_chg_bp'), '+.0f', 'bp')}`) · TLT 3M `{_fmt_pct(ind.get('tlt_3m_pct'))}` → **{reg['rates_label']}**",
        f"- **환율·변동성**: 원/달러 **{_fmt_num(ind.get('usdkrw_level'), ',.1f', '원')}** (3M `{_fmt_pct(ind.get('usdkrw_3m_pct'))}`) · VIX **{_fmt_num(ind.get('vix_level'), '.2f')}** (1M `{_fmt_num(ind.get('vix_1m_chg'), '+.1f')}`) → **{reg['fx_label']} / {reg['risk_label']}**",
        f"- **스타일·지역 주도**: QQQ vs SCHD 3M 스프레드 `{_fmt_num(ind.get('style_spread_3m_pctp'), '+.1f', '%p')}` ({reg['style_label']}) ; S&P500(원화) vs 코스피200 3M `{_fmt_num(ind.get('region_spread_3m_pctp'), '+.1f', '%p')}` ({reg['region_label']})",
        f"- **이달 환경 유리 성향**: {'; '.join(macro['favorable_traits'])}",
    ]
    if macro["caution_traits"]:
        lines.append(f"- **이달 환경 유의 사항**: {'; '.join(macro['caution_traits'])}")

    sp_3m_s = _fmt_pct(bm.get("sp500_360200_3m_pct"))
    sp_sh_s = f"{bm['sp500_360200_sharpe_1y']:.2f}" if bm.get("sp500_360200_sharpe_1y") is not None else "-"
    k2_3m_s = _fmt_pct(bm.get("kospi200_148020_3m_pct"))

    sub2 = (
        f"### {section_num}-2. 섹터 ETF 워치리스트 분기말 순위 (15종 · 100점 스코어)"
        if is_quarterly
        else f"### {section_num}-2. 섹터 ETF 워치리스트 종합 순위 (15종 · 100점 스코어)"
    )
    lines += [
        "",
        sub2,
        "",
        f"> *비교 기준선(코어): ACE 미국S&P500(`360200`) 3M `{sp_3m_s}` (1Y 샤프 `{sp_sh_s}`) · RISE 200(`148020`) 3M `{k2_3m_s}` · 비용 열 `*` 표기는 표기총보수 기반 추정치*",
        "",
        "| 순위 | 테마 | 종목명 (`코드`) | 1M | 3M (vs S&P) | 1Y 샤프 | S&P 상관 | 비용 | 환경적합 | **총점** | **월간 시그널** |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in rows:
        exp_str = f"{r['real_expense_pct']:.2f}%" + ("" if r["expense_verified_kofia"] else "*")
        ex_sp = f"({r['excess_3m_vs_sp500_pctp']:+.1f}%p)" if r["excess_3m_vs_sp500_pctp"] is not None else ""
        sh_str = f"{r['sharpe_1y']:.2f}" if r["sharpe_1y"] is not None else "-"
        corr_str = f"{r['corr_sp500_6m']:.2f}" if r["corr_sp500_6m"] is not None else "-"
        lines.append(
            f"| #{r['rank']} | {r['theme']} | {r['name']} (`{r['ticker']}`) "
            f"| {_fmt_pct(r['ret_1m_pct'])} | {_fmt_pct(r['ret_3m_pct'])} {ex_sp} "
            f"| {sh_str} | {corr_str} | {exp_str} | {r['regime_fit_score']:.1f}/25 "
            f"| **{r['total_score']:.1f}** | **{r['signal']}** |"
        )

    sub3 = (
        f"### {section_num}-3. 분기 환경 기반 관심 종목 & 위성 편입 승격 검증"
        if is_quarterly
        else f"### {section_num}-3. 이달의 환경 변화 기반 관심 종목 제안 & KRX 신규 급부상 레이더"
    )
    lines += ["", sub3, ""]

    if top_picks:
        lines.append("- **이달의 환경 적합 관심 종목 (Top Pick — 비과열·추세 안정 확인)**:")
        for p in top_picks:
            pos_str = ", ".join(p.get("regime_tags", [])) or "균형 적합"
            caut_list = p.get("caution_tags", [])
            caut_str = f" / 유의: {', '.join(caut_list)}" if caut_list else ""
            lines.append(
                f"  - **{p['theme']} — {p['name']} (`{p['ticker']}`, 현재가 {p['price_krw']:,}원)**: "
                f"총점 **{p['total_score']:.1f}점** (환경적합 {p['regime_fit_score']:.1f}/25; 3M `{_fmt_pct(p['ret_3m_pct'])}`; 1Y 샤프 `{p['sharpe_1y']}`; S&P500 상관 `{p['corr_sp500_6m']}`). "
                f"적합 근거: *{pos_str}*{caut_str} — {p['thesis']}."
            )
    else:
        lines.append("- **이달의 환경 적합 Top Pick**: 기준(58점 이상 · 비과열 · 추세 안정) 충족 종목 없음 → **전 섹터 관망 및 코어 적립 집중 권고**.")

    if wait_picks:
        lines.append("- **환경 우호·추세 확인 대기 종목 (거시 적합도 높으나 단기 하락 추세 지속)**:")
        for w in wait_picks:
            pos_str = ", ".join(w.get("regime_tags", [])) or "환경 우호"
            lines.append(
                f"  - **{w['theme']} — {w['name']} (`{w['ticker']}`, 현재가 {w['price_krw']:,}원)**: "
                f"총점 {w['total_score']:.1f}점 (환경적합 {w['regime_fit_score']:.1f}/25; *{pos_str}*)이나 3M `{_fmt_pct(w['ret_3m_pct'])}`, 1M `{_fmt_pct(w['ret_1m_pct'])}`로 하락 추세 잔존 → 바닥 다지기 확인 후 관심."
            )

    if contrarian:
        lines.append("- **역발상 조정 반등 관찰 종목 (3M -15% 이상 조정 후 1M 반등 전환 + 환경 적합)**:")
        for c in contrarian:
            lines.append(
                f"  - **{c['theme']} — {c['name']} (`{c['ticker']}`)**: 3M `{_fmt_pct(c['ret_3m_pct'])}` 조정 후 1M `{_fmt_pct(c['ret_1m_pct'])}` 반등 시도 (환경적합 {c['regime_fit_score']:.1f}/25). 추세 안착 여부(60일선 돌파) 추가 확인 필요."
            )

    if overheated:
        ov_list = "; ".join(f"{o['name']}({o['ticker']}: 1M {_fmt_pct(o['ret_1m_pct'])}, RSI {o['rsi_14']})" for o in overheated)
        lines.append(f"- **단기 과열 주의 (추격 매수 금지 경보)**: {ov_list}")

    if radar:
        lines += [
            "",
            "**KRX 전 종목 실시간 급부상 섹터 레이더 Top 5** *(AUM 1,500억+ · 거래대금 10억+ · 레버리지/인버스/채권/대표지수 제외)*:",
            "",
            "| 순위 | 종목명 (`코드`) | 현재가 | AUM (억) | 당일 거래대금 | **3M 수익률** | 워치리스트 상태 |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for idx, rd in enumerate(radar, start=1):
            lines.append(
                f"| #{idx} | {rd['name']} (`{rd['ticker']}`) | {rd['price_krw']:,}원 | {rd['aum_100m_krw']:,}억 "
                f"| {rd['trade_value_m_krw']:,}백만 | **{_fmt_pct(rd['return_3m_pct'])}** | {rd['status']} |"
            )

    if is_quarterly:
        cont = summarize_watchlist_continuity(is_live=is_live)
        prom = cont["promotion_candidates"]
        lines += [
            "",
            f"- **위성(Model D) 승격 거버넌스 점검**: {wl.get('promotion_rule', '')}",
            f"  - 최근 누적 관찰 개월 수: `{cont['months_tracked']}개월` · 승격 요건 충족 테마: "
            + (
                ", ".join(f"{x['theme']}({x['ticker']})" for x in prom)
                if prom
                else "**없음 → 코어 100% 패시브 유지 (워치리스트 관찰 지속)**"
            ),
        ]
    else:
        lines += [
            "",
            f"> *거버넌스 가드레일: {wl.get('promotion_rule', '')}*",
        ]

    return lines


if __name__ == "__main__":
    from src.paper_portfolio import load_strategy

    cfg = load_strategy()
    res = evaluate_sector_watchlist(cfg, as_of_end="2026-12-30", label="preview_2026_12")
    md = "\n".join(render_watchlist_markdown(res, section_num=4, is_quarterly=False, is_live=False))
    print(md)
