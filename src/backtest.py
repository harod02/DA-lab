"""Dual Backtesting Engine for Korean Personal Pension (연금저축 600만원 + IRP 300만원 = 연 900만원).

Engine A: 12-Year Long-Term Proxy Stress Test (2015-01 ~ 2026-12)
  - Simulates Monthly DCA (₩750,000/mo = 연금저축 ₩500k + IRP ₩250k) with Semi-Annual Rebalancing
  - Simulates Lump-Sum (₩10,000,000) for pure CAGR / MDD / Sharpe / Sortino benchmarking
  - Compares 6 Account-Separated Pension Model Portfolios (IRP Aggressive TDF/BondMix50 vs Pure Bond Defense)
  - Evaluates Stress Periods (2020 COVID, 2022 Rate Hike Shock, 2023-2025 AI Bull, 2026 Volatility)
  - Runs Targeted Validations:
      1) FX Unhedged (UH) vs Hedged (H) for US Equity & US 30Y Treasury
      2) Covered Call (QYLD/XYLD) vs Underlying Growth (QQQ/SPY) on 12Y Total Return
      3) After-Tax Wealth Simulation: General Taxable Account vs Pension Account (with 2026.07 Foreign Tax Credit rule)

Engine B: Actual Domestic KRX ETF Validation (Recent ~3.5-Year Common Window: 2023-07 ~ 2026-12)
  - Runs identical portfolio logic using REAL KRX-listed ETF total-return histories!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

MONTHLY_CONTRIBUTION_KRW = 750_000.0  # 연금저축 50만 + IRP 25만 = 월 75만 (연 900만 원)
RISK_FREE_ANNUAL = 0.03


# =============================================================================
# Helper Functions: Portfolio Metrics & DCA/Lump-Sum Simulators
# =============================================================================

def calc_xirr(cashflows: List[Tuple[pd.Timestamp, float]]) -> float:
    """Compute annualized money-weighted return (XIRR) via Newton-Raphson / Brent fallback."""
    from scipy.optimize import brentq

    t0 = cashflows[0][0]
    times = np.array([(d - t0).days / 365.25 for d, _ in cashflows], dtype=float)
    amounts = np.array([a for _, a in cashflows], dtype=float)

    def npv(rate: float) -> float:
        return float(np.sum(amounts / ((1.0 + rate) ** times)))

    try:
        return float(brentq(npv, -0.90, 5.0, maxiter=200))
    except Exception:
        return np.nan


def simulate_lump_sum(
    returns_df: pd.DataFrame,
    weights: Dict[str, float],
    rebalance_freq: str = "2QE",  # Semi-annual (June/Dec)
    initial_capital: float = 10_000_000.0,
) -> pd.Series:
    """Simulate a buy-and-rebalance lump-sum portfolio value series."""
    cols = list(weights.keys())
    w_arr = np.array([weights[c] for c in cols], dtype=float)
    w_arr = w_arr / w_arr.sum()

    sub = returns_df[cols].dropna()
    rebal_dates = set(sub.resample(rebalance_freq).last().index)

    holdings = w_arr * initial_capital
    values = []
    for dt, row in sub.iterrows():
        holdings = holdings * (1.0 + row.values)
        total_val = float(holdings.sum())
        values.append(total_val)
        if dt in rebal_dates:
            holdings = w_arr * total_val

    return pd.Series(values, index=sub.index)


def simulate_dca(
    returns_df: pd.DataFrame,
    weights: Dict[str, float],
    monthly_amount: float = MONTHLY_CONTRIBUTION_KRW,
    rebalance_months: Tuple[int, ...] = (6, 12),
) -> Tuple[pd.DataFrame, dict]:
    """Simulate monthly DCA portfolio with semi-annual rebalancing on real daily returns."""
    cols = list(weights.keys())
    w_arr = np.array([weights[c] for c in cols], dtype=float)
    w_arr = w_arr / w_arr.sum()

    sub = returns_df[cols].dropna()
    # Identify first trading day of each month for monthly deposit
    month_keys = sub.index.to_period("M")
    first_days = set(sub.groupby(month_keys).apply(lambda g: g.index[0]))

    # Identify last trading day of rebalance months (June, Dec)
    rebal_days = set()
    for (yr, mo), g in sub.groupby([sub.index.year, sub.index.month]):
        if mo in rebalance_months:
            rebal_days.add(g.index[-1])

    holdings = np.zeros(len(cols), dtype=float)
    total_invested = 0.0
    cashflows: List[Tuple[pd.Timestamp, float]] = []
    records = []

    for dt, row in sub.iterrows():
        if dt in first_days:
            holdings += w_arr * monthly_amount
            total_invested += monthly_amount
            cashflows.append((dt, -monthly_amount))

        holdings = holdings * (1.0 + row.values)
        val = float(holdings.sum())

        if dt in rebal_days and val > 0:
            holdings = w_arr * val

        records.append((dt, val, total_invested))

    res_df = pd.DataFrame(records, columns=["Date", "value_krw", "invested_krw"]).set_index("Date")
    final_val = float(res_df["value_krw"].iloc[-1])
    cashflows.append((res_df.index[-1], final_val))
    xirr = calc_xirr(cashflows)

    # Calculate drawdown on value vs peak value (and profit/loss ratio)
    # Note: for DCA, time-weighted drawdown is better measured on the lump-sum NAV series!
    stats = {
        "total_invested_krw": round(total_invested, 0),
        "final_value_krw": round(final_val, 0),
        "total_profit_krw": round(final_val - total_invested, 0),
        "cumulative_return_pct": round((final_val / total_invested - 1.0) * 100.0, 2),
        "xirr_pct": round(xirr * 100.0, 2) if pd.notna(xirr) else np.nan,
        "months": len(first_days),
    }
    return res_df, stats


def compute_nav_metrics(nav: pd.Series) -> dict:
    """Compute CAGR, annualized volatility, MDD, Sharpe, Sortino, Calmar from a NAV series."""
    ret = nav.pct_change().dropna()
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1.0 / years) - 1.0
    vol = float(ret.std() * np.sqrt(252))
    dd = nav / nav.cummax() - 1.0
    mdd = float(dd.min())
    sharpe = (cagr - RISK_FREE_ANNUAL) / vol if vol > 1e-6 else 0.0
    down = ret[ret < 0]
    down_std = float(down.std() * np.sqrt(252)) if len(down) > 5 else vol
    sortino = (cagr - RISK_FREE_ANNUAL) / down_std if down_std > 1e-6 else sharpe
    calmar = cagr / abs(mdd) if abs(mdd) > 1e-6 else np.nan
    return {
        "cagr_pct": round(cagr * 100.0, 2),
        "vol_pct": round(vol * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3) if pd.notna(calmar) else np.nan,
    }


# =============================================================================
# Engine A: 12-Year Long-Term Proxy Stress Test (2015-01 ~ 2026-12)
# =============================================================================

def build_12y_krw_returns() -> pd.DataFrame:
    """Construct clean daily KRW total-return series for 2015-2026 from proxy prices."""
    px = pd.read_csv(RAW_DIR / "proxy_prices_2015_2026.csv", index_col="Date", parse_dates=True)
    # Business-day forward-fill to align US & KR holidays cleanly
    px = px.ffill().dropna(subset=["SPY", "QQQ", "SCHD", "TLT", "IEF", "KRW=X", "069500.KS", "148070.KS", "161510.KS"])

    fx = px["KRW=X"]
    fx_ret = fx.pct_change().fillna(0.0)

    # Dynamic realistic annualized USD->KRW FX hedge cost (reflecting US-KR policy rate differential)
    # 2015-2017: ~0.0%p, 2018-2019: ~0.8%p, 2020-2021: ~0.0%p, 2022-2024: ~1.8%p, 2025-2026: ~1.1%p
    def daily_hedge_drag(idx: pd.DatetimeIndex) -> pd.Series:
        ann = pd.Series(0.005, index=idx)
        ann.loc[(idx.year >= 2015) & (idx.year <= 2017)] = 0.001
        ann.loc[(idx.year >= 2018) & (idx.year <= 2019)] = 0.008
        ann.loc[(idx.year >= 2020) & (idx.year <= 2021)] = 0.002
        ann.loc[(idx.year >= 2022) & (idx.year <= 2024)] = 0.018
        ann.loc[idx.year >= 2025] = 0.011
        return ann / 252.0

    h_drag = daily_hedge_drag(px.index)

    # Realistic KRW parking / CD / MMF daily yield curve (2015-2026)
    kr_cash_ann = pd.Series(0.020, index=px.index)
    kr_cash_ann.loc[(px.index.year >= 2015) & (px.index.year <= 2019)] = 0.017
    kr_cash_ann.loc[(px.index.year >= 2020) & (px.index.year <= 2021)] = 0.009
    kr_cash_ann.loc[(px.index.year >= 2022) & (px.index.year <= 2024)] = 0.034
    kr_cash_ann.loc[px.index.year >= 2025] = 0.028

    def usd_to_krw_uh(col: str, fee_ann: float) -> pd.Series:
        r_usd = px[col].pct_change().fillna(0.0)
        return (1.0 + r_usd) * (1.0 + fx_ret) - 1.0 - (fee_ann / 252.0)

    def usd_to_krw_h(col: str, fee_ann: float) -> pd.Series:
        r_usd = px[col].pct_change().fillna(0.0)
        return r_usd - h_drag - (fee_ann / 252.0)

    def krw_asset(col: str, fee_ann: float) -> pd.Series:
        return px[col].pct_change().fillna(0.0) - (fee_ann / 252.0)

    rets = pd.DataFrame(index=px.index)
    rets["US_SP500_UH"] = usd_to_krw_uh("SPY", 0.0009)
    rets["US_SP500_H"] = usd_to_krw_h("SPY", 0.0016)
    rets["US_NDX100_UH"] = usd_to_krw_uh("QQQ", 0.0013)
    rets["US_NDX100_H"] = usd_to_krw_h("QQQ", 0.0017)
    rets["US_DIV_SCHD_UH"] = usd_to_krw_uh("SCHD", 0.0011)
    rets["GLOBAL_DEV_UH"] = usd_to_krw_uh("URTH", 0.0037)
    rets["US_BOND30Y_H"] = usd_to_krw_h("TLT", 0.0006)
    rets["US_BOND30Y_UH"] = usd_to_krw_uh("TLT", 0.0013)
    rets["US_BOND10Y_UH"] = usd_to_krw_uh("IEF", 0.0010)
    rets["US_BOND10Y_H"] = usd_to_krw_h("IEF", 0.0010)
    rets["KR_BOND10Y"] = krw_asset("148070.KS", 0.0004)
    rets["KR_PARKING"] = (kr_cash_ann - 0.0005) / 252.0
    rets["KR_KOSPI200"] = krw_asset("069500.KS", 0.0005)
    rets["KR_HIGHDIV"] = krw_asset("161510.KS", 0.0034)
    rets["US_NDX_CC_UH"] = usd_to_krw_uh("QYLD", 0.0045)
    rets["US_SPX_CC_UH"] = usd_to_krw_uh("XYLD", 0.0043)

    # Construct IRP Safe-Asset Mixed ETFs (rebalanced internally)
    # 1. TDF 2050 Proxy (~78% Global/US Equity + 22% Bonds, 실부담 0.31%)
    rets["IRP_TDF2050"] = (
        0.55 * rets["US_SP500_UH"]
        + 0.15 * rets["US_NDX100_UH"]
        + 0.08 * rets["GLOBAL_DEV_UH"]
        + 0.11 * rets["KR_BOND10Y"]
        + 0.11 * rets["US_BOND10Y_UH"]
        - (0.0020 / 252.0)  # additional active TDF fee spread
    )
    # 2. US S&P500 + US Bond 50:50 Proxy (ACE 미국S&P500미국채혼합50액티브, 실부담 0.24%)
    rets["IRP_SPX_BOND50"] = (
        0.50 * rets["US_SP500_UH"] + 0.50 * rets["US_BOND10Y_UH"] - (0.0014 / 252.0)
    )
    # 3. US Nasdaq100 + US Bond 50:50 Proxy (ACE 미국나스닥100미국채혼합50액티브, 실부담 0.27%)
    rets["IRP_NDX_BOND50"] = (
        0.50 * rets["US_NDX100_UH"] + 0.50 * rets["US_BOND10Y_UH"] - (0.0015 / 252.0)
    )

    return rets.iloc[1:]  # Drop first zero-return row


# 6 Portfolio Definitions (Total Account = 2/3 연금저축 + 1/3 IRP)
# 연금저축 (66.67% of total): 100% risky allowed
# IRP (33.33% of total): max 70% risky (=23.33% of total) + min 30% safe (=10.00% of total)
PORTFOLIOS_12Y: Dict[str, dict] = {
    "P1_초장기성장_TDF": {
        "label": "P1. 초장기 성장형 (IRP 안전자산: TDF2050)",
        "irp_safe_type": "공격적 혼합형 (TDF)",
        "effective_equity_pct": 97.8,
        "weights": {
            # 연금저축(66.7%): S&P500 33.33% + NDX100 33.33%
            # IRP 위험(23.3%): S&P500 13.33% + NDX100 10.00%
            # IRP 안전(10.0%): TDF2050 10.00%
            "US_SP500_UH": 0.4667,
            "US_NDX100_UH": 0.4333,
            "IRP_TDF2050": 0.1000,
        },
    },
    "P2_핵심성장_채권혼합50": {
        "label": "P2. 핵심 성장·채권혼합형 (IRP 안전자산: S&P500채권혼합50)",
        "irp_safe_type": "공격적 혼합형 (채권혼합50)",
        "effective_equity_pct": 95.0,
        "weights": {
            # 연금저축(66.7%): S&P500 36.67% + NDX100 16.67% + SCHD 13.33%
            # IRP 위험(23.3%): S&P500 16.67% + KOSPI200 6.66%
            # IRP 안전(10.0%): IRP_SPX_BOND50 10.00%
            "US_SP500_UH": 0.5334,
            "US_NDX100_UH": 0.1667,
            "US_DIV_SCHD_UH": 0.1333,
            "KR_KOSPI200": 0.0666,
            "IRP_SPX_BOND50": 0.1000,
        },
    },
    "P3_핵심방어_국고채10년": {
        "label": "P3. 핵심 성장·국고채 방어형 (IRP 안전자산: 국내 국고채10년)",
        "irp_safe_type": "순수 채권 방어형 (국고채10년)",
        "effective_equity_pct": 90.0,
        "weights": {
            "US_SP500_UH": 0.5334,
            "US_NDX100_UH": 0.1667,
            "US_DIV_SCHD_UH": 0.1333,
            "KR_KOSPI200": 0.0666,
            "KR_BOND10Y": 0.1000,
        },
    },
    "P4_핵심방어_미국30년채H": {
        "label": "P4. 핵심 성장·미30년채(H) 방어형 (IRP 안전자산: 미30년국채H)",
        "irp_safe_type": "순수 채권 방어형 (미30년국채H)",
        "effective_equity_pct": 90.0,
        "weights": {
            "US_SP500_UH": 0.5334,
            "US_NDX100_UH": 0.1667,
            "US_DIV_SCHD_UH": 0.1333,
            "KR_KOSPI200": 0.0666,
            "US_BOND30Y_H": 0.1000,
        },
    },
    "P5_핵심방어_파킹MMF": {
        "label": "P5. 핵심 성장·파킹 방어형 (IRP 안전자산: 머니마켓/CD)",
        "irp_safe_type": "초단기 파킹 방어형",
        "effective_equity_pct": 90.0,
        "weights": {
            "US_SP500_UH": 0.5334,
            "US_NDX100_UH": 0.1667,
            "US_DIV_SCHD_UH": 0.1333,
            "KR_KOSPI200": 0.0666,
            "KR_PARKING": 0.1000,
        },
    },
    "P6_글로벌국내_배당균형": {
        "label": "P6. 글로벌·국내 배당성장 분산형 (4대 자산군 균형)",
        "irp_safe_type": "하이브리드 (채권혼합50 + 국고채10년)",
        "effective_equity_pct": 92.5,
        "weights": {
            # 연금저축(66.7%): S&P500 30.0% + SCHD 16.67% + KOSPI200 10.0% + KR_HIGHDIV 10.0%
            # IRP 위험(23.3%): NDX100 13.33% + S&P500 10.0%
            # IRP 안전(10.0%): NDX채권혼합50 5.0% + 국고채10년 5.0%
            "US_SP500_UH": 0.4000,
            "US_NDX100_UH": 0.1333,
            "US_DIV_SCHD_UH": 0.1667,
            "KR_KOSPI200": 0.1000,
            "KR_HIGHDIV": 0.1000,
            "IRP_NDX_BOND50": 0.0500,
            "KR_BOND10Y": 0.0500,
        },
    },
}


# Standalone IRP-only comparison (70% Risky S&P500+NDX + 30% Safe Asset variations)
IRP_ONLY_SCENARIOS: Dict[str, Dict[str, float]] = {
    "IRP_TDF2050_30": {"US_SP500_UH": 0.45, "US_NDX100_UH": 0.25, "IRP_TDF2050": 0.30},
    "IRP_NDX_BOND50_30": {"US_SP500_UH": 0.45, "US_NDX100_UH": 0.25, "IRP_NDX_BOND50": 0.30},
    "IRP_SPX_BOND50_30": {"US_SP500_UH": 0.45, "US_NDX100_UH": 0.25, "IRP_SPX_BOND50": 0.30},
    "IRP_KR_BOND10Y_30": {"US_SP500_UH": 0.45, "US_NDX100_UH": 0.25, "KR_BOND10Y": 0.30},
    "IRP_US30Y_UH_30": {"US_SP500_UH": 0.45, "US_NDX100_UH": 0.25, "US_BOND30Y_UH": 0.30},
    "IRP_US30Y_H_30": {"US_SP500_UH": 0.45, "US_NDX100_UH": 0.25, "US_BOND30Y_H": 0.30},
    "IRP_PARKING_30": {"US_SP500_UH": 0.45, "US_NDX100_UH": 0.25, "KR_PARKING": 0.30},
}


def run_stress_periods(nav_df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate portfolio total return and max drawdown across 4 key historical regimes."""
    regimes = [
        ("2020_COVID_Crash", "2020-02-19", "2020-03-31"),
        ("2022_RateHike_Bear", "2022-01-03", "2022-10-31"),
        ("2023_2025_AI_Bull", "2023-01-02", "2025-12-31"),
        ("2026_FX_Volatility", "2026-01-02", "2026-12-31"),
    ]
    rows = []
    for name, s_dt, e_dt in regimes:
        sub = nav_df.loc[s_dt:e_dt]
        if len(sub) < 5:
            continue
        for col in sub.columns:
            ser = sub[col]
            tot_ret = (ser.iloc[-1] / ser.iloc[0] - 1.0) * 100.0
            mdd = ((ser / ser.cummax()) - 1.0).min() * 100.0
            rows.append(
                {
                    "regime": name,
                    "portfolio": col,
                    "period_return_pct": round(float(tot_ret), 2),
                    "period_mdd_pct": round(float(mdd), 2),
                }
            )
    return pd.DataFrame(rows)


def run_hypothesis_validations(rets_12y: pd.DataFrame) -> pd.DataFrame:
    """Quantitatively validate: (1) FX UH vs H, (2) Covered Call vs Growth, (3) Bond H vs UH."""
    pairs = [
        ("FX_Equity", "US_SP500_UH", "미국 S&P500 환노출(UH)"),
        ("FX_Equity", "US_SP500_H", "미국 S&P500 환헤지(H)"),
        ("FX_Bond30Y", "US_BOND30Y_UH", "미국 30년국채 환노출(UH)"),
        ("FX_Bond30Y", "US_BOND30Y_H", "미국 30년국채 환헤지(H)"),
        ("FX_Bond10Y", "US_BOND10Y_UH", "미국 10년국채 환노출(UH)"),
        ("FX_Bond10Y", "US_BOND10Y_H", "미국 10년국채 환헤지(H)"),
        ("CoveredCall_NDX", "US_NDX100_UH", "미국 나스닥100 일반(UH)"),
        ("CoveredCall_NDX", "US_NDX_CC_UH", "미국 나스닥100 커버드콜(QYLD 프록시)"),
        ("CoveredCall_SPX", "US_SP500_UH", "미국 S&P500 일반(UH)"),
        ("CoveredCall_SPX", "US_SPX_CC_UH", "미국 S&P500 커버드콜(XYLD 프록시)"),
    ]
    rows = []
    for group, col, desc in pairs:
        nav = (1.0 + rets_12y[col]).cumprod() * 10_000_000.0
        m = compute_nav_metrics(nav)
        _, dca_m = simulate_dca(rets_12y, {col: 1.0}, monthly_amount=MONTHLY_CONTRIBUTION_KRW)
        rows.append(
            {
                "test_group": group,
                "asset": col,
                "description": desc,
                "lump_sum_final_krw": round(float(nav.iloc[-1]), 0),
                **m,
                "dca_final_krw": dca_m["final_value_krw"],
                "dca_xirr_pct": dca_m["xirr_pct"],
            }
        )
    return pd.DataFrame(rows)


def run_tax_comparison_simulation(annual_return: float = 0.11, div_yield: float = 0.015, years: int = 12) -> pd.DataFrame:
    """Compare 12-year after-tax wealth for ₩9M/yr contribution across account types.

    Reflects 2026.07 Korean Income Tax Act §129(8)-(10) foreign tax credit in pension accounts:
    - US dividend withholding tax (15%) is deducted at fund level from 2025.01.01
    - From 2026.07.01, 0.55x of foreign corporate tax paid is credited against Korean pension
      withholding tax (3.3%~5.5% depending on age) upon withdrawal!
    """
    annual_contrib = 9_000_000.0
    price_growth = annual_return - div_yield

    scenarios = [
        ("일반 과세계좌 (국내상장 해외ETF, 배당·매매차익 15.4%)", "general_kr_etf"),
        ("연금계좌 (세액공제 13.2% 재투자 미포함, 연금수령 5.5% + 2026.7 외납공제)", "pension_no_reinvest_132"),
        ("연금계좌 (세액공제 13.2% 매년 재투자, 연금수령 5.5% + 2026.7 외납공제)", "pension_reinvest_132"),
        ("연금계좌 (총급여 5,500만 이하 16.5% 매년 재투자, 연금수령 4.4% + 외납공제)", "pension_reinvest_165"),
    ]

    rows = []
    for label, mode in scenarios:
        bal = 0.0
        principal = 0.0
        cum_foreign_tax = 0.0
        tax_credit_cash = 0.0

        for _ in range(years):
            if mode == "pension_reinvest_132":
                contrib = annual_contrib * 1.132
                tax_credit_cash += annual_contrib * 0.132
            elif mode == "pension_reinvest_165":
                contrib = annual_contrib * 1.165
                tax_credit_cash += annual_contrib * 0.165
            else:
                contrib = annual_contrib
                if mode == "pension_no_reinvest_132":
                    tax_credit_cash += annual_contrib * 0.132

            bal += contrib
            principal += annual_contrib

            gross_div = bal * div_yield
            foreign_wht = gross_div * 0.15  # 15% US WHT
            if mode == "general_kr_etf":
                # Domestic 15.4% with foreign tax credit offset (net ~0.4% additional local tax on US div)
                net_div = gross_div * (1.0 - 0.154)
            else:
                # Pension account: 15% US WHT deducted at fund level; rest compounds tax-deferred
                net_div = gross_div - foreign_wht
                cum_foreign_tax += foreign_wht

            bal = bal * (1.0 + price_growth) + net_div

        gross_gain = bal - principal
        if mode == "general_kr_etf":
            # Domestic-listed overseas ETF capital gain taxed at 15.4% on redemption
            exit_tax = max(0.0, gross_gain * 0.154)
            net_after_tax = bal - exit_tax
            effective_tax_benefit = 0.0
        else:
            pension_rate = 0.044 if mode == "pension_reinvest_165" else 0.055
            # Entire balance (tax-deducted principal + gains) taxed at low pension rate upon withdrawal
            raw_pension_tax = bal * pension_rate
            # 2026.07 Foreign Tax Credit rule: 0.55 * cum_foreign_tax credited (capped at pension tax)
            ftc_offset = min(raw_pension_tax, cum_foreign_tax * 0.55)
            exit_tax = raw_pension_tax - ftc_offset
            net_after_tax = bal - exit_tax
            if mode == "pension_no_reinvest_132":
                net_after_tax += tax_credit_cash

        rows.append(
            {
                "scenario": label,
                "out_of_pocket_principal_krw": round(principal, 0),
                "pre_tax_balance_krw": round(bal, 0),
                "exit_tax_net_krw": round(exit_tax, 0),
                "foreign_tax_credit_2026_krw": round(min(bal * 0.055, cum_foreign_tax * 0.55) if mode != "general_kr_etf" else 0.0, 0),
                "after_tax_wealth_krw": round(net_after_tax, 0),
                "after_tax_multiple": round(net_after_tax / principal, 3),
            }
        )
    df_tax = pd.DataFrame(rows)
    base_val = df_tax.loc[0, "after_tax_wealth_krw"]
    df_tax["vs_general_gain_krw"] = (df_tax["after_tax_wealth_krw"] - base_val).round(0)
    return df_tax


# =============================================================================
# Engine B: Actual Domestic KRX ETF Validation (2023-07 ~ 2026-12)
# =============================================================================

def run_domestic_real_backtest() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Validate model portfolios & FX/CoveredCall hypotheses on ACTUAL KRX ETF price histories."""
    prices = pd.read_csv(RAW_DIR / "domestic_etf_prices.csv", index_col="Date", parse_dates=True)
    # Use common window starting 2023-07-01 (~3.5 years covering 2023-2026) where core ETFs all exist
    sub_px = prices.loc["2023-07-01":].ffill()
    rets = sub_px.pct_change().iloc[1:]

    # Map real top-ranked KRX tickers to our 6 strategies
    dom_portfolios = {
        "P1_초장기성장_TDF": {"360200": 0.4667, "367380": 0.4333, "434060": 0.1000},
        "P2_핵심성장_채권혼합50": {"360200": 0.5334, "367380": 0.1667, "458730": 0.1333, "148020": 0.0666, "438080": 0.1000},
        "P3_핵심방어_종합채권": {"360200": 0.5334, "367380": 0.1667, "458730": 0.1333, "148020": 0.0666, "273130": 0.1000},
        "P4_핵심방어_미국30년채H": {"360200": 0.5334, "367380": 0.1667, "458730": 0.1333, "148020": 0.0666, "453850": 0.1000},
        "P5_핵심방어_CD파킹": {"360200": 0.5334, "367380": 0.1667, "458730": 0.1333, "148020": 0.0666, "459580": 0.1000},
        "P6_글로벌국내_배당균형": {"360200": 0.4000, "367380": 0.1333, "458730": 0.1667, "148020": 0.1000, "161510": 0.1000, "438100": 0.0500, "273130": 0.0500},
    }

    rows = []
    nav_dict = {}
    for pname, w in dom_portfolios.items():
        if all(c in rets.columns and rets[c].notna().sum() > 200 for c in w):
            nav = simulate_lump_sum(rets, w, rebalance_freq="2QE")
            m = compute_nav_metrics(nav)
            _, dca_m = simulate_dca(rets, w, monthly_amount=MONTHLY_CONTRIBUTION_KRW)
            nav_dict[pname] = nav
            rows.append(
                {
                    "portfolio": pname,
                    "start_date": str(nav.index[0].date()),
                    "end_date": str(nav.index[-1].date()),
                    **m,
                    "dca_invested_krw": dca_m["total_invested_krw"],
                    "dca_final_krw": dca_m["final_value_krw"],
                    "dca_xirr_pct": dca_m["xirr_pct"],
                }
            )
    dom_port_df = pd.DataFrame(rows)

    # Real KRX head-to-head validation: FX Hedged vs Unhedged & Covered Call vs Standard
    real_pairs = [
        ("SP500_UH_vs_H", "379800", "KODEX 미국S&P500 (UH)", "2023-07-01"),
        ("SP500_UH_vs_H", "449180", "KODEX 미국S&P500(H)", "2023-07-01"),
        ("US30Y_UH_vs_H", "476760", "ACE 미국30년국채액티브 (UH)", "2024-03-15"),
        ("US30Y_UH_vs_H", "453850", "ACE 미국30년국채액티브(H)", "2024-03-15"),
        ("SCHD_vs_CC", "458730", "TIGER 미국배당다우존스 (일반)", "2023-07-01"),
        ("SCHD_vs_CC", "458760", "TIGER 미국배당다우존스타겟커버드콜2호", "2023-07-01"),
        ("NDX_vs_CC", "133690", "TIGER 미국나스닥100 (일반)", "2024-07-01"),
        ("NDX_vs_CC", "486290", "TIGER 미국나스닥100타겟데일리커버드콜", "2024-07-01"),
    ]
    pair_rows = []
    for grp, ticker, label, sdate in real_pairs:
        if ticker in prices.columns:
            ser = prices[ticker].loc[sdate:].dropna()
            if len(ser) >= 60:
                nav = ser / ser.iloc[0] * 10_000_000.0
                m = compute_nav_metrics(nav)
                pair_rows.append(
                    {
                        "comparison": grp,
                        "ticker": ticker,
                        "name": label,
                        "start_date": str(ser.index[0].date()),
                        "end_date": str(ser.index[-1].date()),
                        "total_return_pct": round((ser.iloc[-1] / ser.iloc[0] - 1.0) * 100.0, 2),
                        **m,
                    }
                )
    dom_pairs_df = pd.DataFrame(pair_rows)
    return dom_port_df, dom_pairs_df


def run_all_backtests() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    rets_12y = build_12y_krw_returns()

    # 1. 12-Year Portfolio Backtest (Lump-Sum + Monthly DCA ₩750,000)
    port_rows = []
    nav_curves = {}
    dca_curves = {}
    for pname, cfg in PORTFOLIOS_12Y.items():
        w = cfg["weights"]
        nav = simulate_lump_sum(rets_12y, w, rebalance_freq="2QE")
        nav_m = compute_nav_metrics(nav)
        dca_df, dca_m = simulate_dca(rets_12y, w, monthly_amount=MONTHLY_CONTRIBUTION_KRW)
        nav_curves[pname] = nav
        dca_curves[pname] = dca_df["value_krw"]
        dca_curves["원금누적"] = dca_df["invested_krw"]
        port_rows.append(
            {
                "portfolio": pname,
                "label": cfg["label"],
                "irp_safe_type": cfg["irp_safe_type"],
                "effective_equity_pct": cfg["effective_equity_pct"],
                **nav_m,
                "dca_invested_krw": dca_m["total_invested_krw"],
                "dca_final_krw": dca_m["final_value_krw"],
                "dca_profit_krw": dca_m["total_profit_krw"],
                "dca_cum_return_pct": dca_m["cumulative_return_pct"],
                "dca_xirr_pct": dca_m["xirr_pct"],
            }
        )

    port_12y_df = pd.DataFrame(port_rows)
    nav_12y_df = pd.DataFrame(nav_curves)
    dca_12y_df = pd.DataFrame(dca_curves)

    # 2. Standalone IRP-Only 30% Safe Asset Comparison (70% Risky fixed, 30% Safe varies)
    irp_rows = []
    irp_nav_dict = {}
    for sname, w in IRP_ONLY_SCENARIOS.items():
        nav = simulate_lump_sum(rets_12y, w, rebalance_freq="2QE")
        m = compute_nav_metrics(nav)
        _, dca_m = simulate_dca(rets_12y, w, monthly_amount=250_000.0)  # IRP 연 300만 = 월 25만
        irp_nav_dict[sname] = nav
        irp_rows.append(
            {
                "scenario": sname,
                **m,
                "irp_dca_invested_krw": dca_m["total_invested_krw"],
                "irp_dca_final_krw": dca_m["final_value_krw"],
                "irp_dca_xirr_pct": dca_m["xirr_pct"],
            }
        )
    irp_12y_df = pd.DataFrame(irp_rows)

    # 3. Stress Regimes, Hypothesis Validations, Tax Simulation
    stress_df = run_stress_periods(nav_12y_df)
    hyp_df = run_hypothesis_validations(rets_12y)
    tax_df = run_tax_comparison_simulation(annual_return=0.11, div_yield=0.015, years=12)

    # 4. Engine B: Domestic Real KRX ETF Validation
    dom_port_df, dom_pairs_df = run_domestic_real_backtest()

    # Save all outputs
    port_12y_df.to_csv(PROCESSED_DIR / "backtest_12y_portfolios.csv", index=False, encoding="utf-8-sig")
    nav_12y_df.to_csv(PROCESSED_DIR / "backtest_12y_nav_curves.csv", encoding="utf-8-sig")
    dca_12y_df.to_csv(PROCESSED_DIR / "backtest_12y_dca_curves.csv", encoding="utf-8-sig")
    irp_12y_df.to_csv(PROCESSED_DIR / "backtest_12y_irp_scenarios.csv", index=False, encoding="utf-8-sig")
    stress_df.to_csv(PROCESSED_DIR / "backtest_12y_stress_regimes.csv", index=False, encoding="utf-8-sig")
    hyp_df.to_csv(PROCESSED_DIR / "backtest_12y_hypotheses.csv", index=False, encoding="utf-8-sig")
    tax_df.to_csv(PROCESSED_DIR / "backtest_12y_tax_simulation.csv", index=False, encoding="utf-8-sig")
    dom_port_df.to_csv(PROCESSED_DIR / "backtest_domestic_real_portfolios.csv", index=False, encoding="utf-8-sig")
    dom_pairs_df.to_csv(PROCESSED_DIR / "backtest_domestic_real_pairs.csv", index=False, encoding="utf-8-sig")

    print("\n=== [Engine A] 12-Year Proxy Stress Test (2015-2026, 월 75만 적립식) ===")
    print(port_12y_df[["portfolio", "effective_equity_pct", "cagr_pct", "vol_pct", "mdd_pct", "sharpe", "dca_final_krw", "dca_xirr_pct"]].to_string(index=False))

    print("\n=== [IRP 30% Standalone] 12-Year Comparison (월 25만 적립식) ===")
    print(irp_12y_df.to_string(index=False))

    print("\n=== [Hypotheses] FX UH vs H & Covered Call Validation (12Y) ===")
    print(hyp_df[["test_group", "description", "cagr_pct", "mdd_pct", "sharpe", "dca_final_krw"]].to_string(index=False))

    print("\n=== [Engine B] Actual Domestic KRX ETF Validation (2023.07~2026.12) ===")
    print(dom_port_df.to_string(index=False))
    print("\n--- Domestic Real Head-to-Head Pairs ---")
    print(dom_pairs_df.to_string(index=False))

    print("\n=== [Tax Simulation] 12Y After-Tax Wealth (₩9M/yr) ===")
    print(tax_df.to_string(index=False))


if __name__ == "__main__":
    run_all_backtests()
