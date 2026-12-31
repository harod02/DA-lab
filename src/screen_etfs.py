"""Quantitative 4-axis ETF Screening & Scorecard Engine for Korean Personal Pension (연금저축 + IRP).

Scoring Weights (100 pts total):
  1. Real Expense Efficiency (실부담비용 최소화): 35%
  2. Scale & Liquidity (순자산총액 AUM + 거래대금): 25%
  3. Execution & Operational Quality (괴리율 안정성 + 상장 성숙도 + 구조 투명성): 15%
  4. Risk-Adjusted Performance (장기 샤프지수 + MDD 방어력): 25%
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

RISK_FREE_RATE = 0.03  # 3.0% KRW annual baseline


def compute_price_metrics(series: pd.Series) -> dict:
    """Compute 1Y return, 3Y CAGR, full annualized return, volatility, MDD, Sharpe, Sortino."""
    s = series.dropna()
    if len(s) < 20:
        return {
            "ret_1y_pct": np.nan,
            "cagr_3y_pct": np.nan,
            "cagr_full_pct": np.nan,
            "vol_ann_pct": np.nan,
            "mdd_full_pct": np.nan,
            "sharpe": np.nan,
            "sortino": np.nan,
            "history_years": 0.0,
        }

    daily_ret = s.pct_change().dropna()
    n_days = len(daily_ret)
    years = (s.index[-1] - s.index[0]).days / 365.25

    # Full-period annualized return (using up to last 5Y)
    cagr_full = (s.iloc[-1] / s.iloc[0]) ** (1.0 / max(years, 0.1)) - 1.0 if years >= 0.25 else (s.iloc[-1] / s.iloc[0] - 1.0)

    # 1Y trailing return
    one_yr_ago = s.index[-1] - pd.DateOffset(years=1)
    s_1y = s.loc[s.index >= one_yr_ago]
    ret_1y = (s_1y.iloc[-1] / s_1y.iloc[0] - 1.0) if (s.index[0] <= one_yr_ago + pd.DateOffset(days=15) and len(s_1y) >= 20) else np.nan

    # 3Y trailing CAGR
    three_yr_ago = s.index[-1] - pd.DateOffset(years=3)
    s_3y = s.loc[s.index >= three_yr_ago]
    if s.index[0] <= three_yr_ago + pd.DateOffset(days=20) and len(s_3y) >= 200:
        yrs_3 = (s_3y.index[-1] - s_3y.index[0]).days / 365.25
        cagr_3y = (s_3y.iloc[-1] / s_3y.iloc[0]) ** (1.0 / yrs_3) - 1.0
        eval_series = s_3y
    else:
        cagr_3y = np.nan
        eval_series = s

    eval_ret = eval_series.pct_change().dropna()
    vol_ann = float(eval_ret.std() * np.sqrt(252))
    cum_max = eval_series.cummax()
    dd = (eval_series / cum_max) - 1.0
    mdd = float(dd.min())

    # Annualized return over eval window
    eval_yrs = (eval_series.index[-1] - eval_series.index[0]).days / 365.25
    eval_cagr = (eval_series.iloc[-1] / eval_series.iloc[0]) ** (1.0 / max(eval_yrs, 0.25)) - 1.0

    sharpe = (eval_cagr - RISK_FREE_RATE) / vol_ann if vol_ann > 1e-6 else 0.0
    downside = eval_ret[eval_ret < 0]
    downside_std = float(downside.std() * np.sqrt(252)) if len(downside) > 5 else np.nan
    sortino = (eval_cagr - RISK_FREE_RATE) / downside_std if (pd.notna(downside_std) and downside_std > 1e-6) else sharpe

    return {
        "ret_1y_pct": round(ret_1y * 100.0, 2) if pd.notna(ret_1y) else np.nan,
        "cagr_3y_pct": round(cagr_3y * 100.0, 2) if pd.notna(cagr_3y) else np.nan,
        "cagr_full_pct": round(cagr_full * 100.0, 2),
        "vol_ann_pct": round(vol_ann * 100.0, 2),
        "mdd_full_pct": round(mdd * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "history_years": round(years, 2),
    }


def percentile_score(s: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Convert a series to 0-100 score via rank percentile (robust to outliers)."""
    if s.notna().sum() <= 1:
        return pd.Series(50.0, index=s.index)
    ranks = s.rank(pct=True, ascending=higher_is_better)
    # Fill NaN with category median score 50
    return (ranks * 100.0).fillna(50.0)


def score_universe() -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = pd.read_csv(RAW_DIR / "etf_universe_live.csv", dtype={"ticker": str})
    prices = pd.read_csv(RAW_DIR / "domestic_etf_prices.csv", index_col="Date", parse_dates=True)

    # Compute price metrics for every ETF
    metric_rows = []
    for t in meta["ticker"]:
        if t in prices.columns:
            m = compute_price_metrics(prices[t])
        else:
            m = compute_price_metrics(pd.Series(dtype=float))
        m["ticker"] = t
        metric_rows.append(m)
    metrics_df = pd.DataFrame(metric_rows)
    df = meta.merge(metrics_df, on="ticker", how="left")

    # Derived fee gap ("제로보수 함정": 실부담비용 - 표기 총보수)
    df["hidden_cost_gap_pct"] = (df["real_expense_pct"] - df["listed_fee_pct"]).round(4)

    # Liquidity metric: use 60d avg daily trading value if available, fallback to live snapshot trading value
    df["liq_m_krw"] = df["avg_daily_val_60d_m_krw"].fillna(df["trade_value_m_krw"]).fillna(0.0)

    # Hard screening gates (AUM >= 1,000억, 일 거래대금 >= 5억)
    df["pass_aum_1000b"] = df["aum_100m_krw"].fillna(0) >= 1000
    df["pass_liq_500m"] = df["liq_m_krw"] >= 500
    df["hard_filter_pass"] = df["pass_aum_1000b"] & df["pass_liq_500m"]

    # Score within each category so asset classes are evaluated fairly against peers
    df["score_cost"] = np.nan
    df["score_scale_liq"] = np.nan
    df["score_quality"] = np.nan
    df["score_perf"] = np.nan

    for cat, grp in df.groupby("category"):
        idx = grp.index

        # 1. Cost Efficiency (35%): blend absolute low-cost curve + within-category rank
        # Absolute score: 0.04% -> 100, 0.15% -> 85, 0.35% -> 60, 0.70% -> 25, >=1.20% -> 5
        abs_cost = np.clip(105.0 - grp["real_expense_pct"] * 100.0, 5.0, 100.0)
        rel_cost = percentile_score(grp["real_expense_pct"], higher_is_better=False)
        df.loc[idx, "score_cost"] = (0.55 * abs_cost + 0.45 * rel_cost).round(2)

        # 2. Scale & Liquidity (25%): log10(AUM) 60% + log10(Trading Value) 40%
        log_aum = np.log10(grp["aum_100m_krw"].clip(lower=10.0))
        log_liq = np.log10(grp["liq_m_krw"].clip(lower=1.0))
        # Normalize against practical pension benchmarks: AUM 100억(2.0)->20, 1조(4.0)->80, 10조+(5.0)->100
        aum_pts = np.clip((log_aum - 1.5) / 3.5 * 100.0, 10.0, 100.0)
        # Daily trade value: 100M(2.0)->30, 10B(4.0)->80, 100B+(5.0)->100
        liq_pts = np.clip((log_liq - 1.0) / 4.0 * 100.0, 10.0, 100.0)
        df.loc[idx, "score_scale_liq"] = (0.60 * aum_pts + 0.40 * liq_pts).round(2)

        # 3. Operational Quality (15%): low |disparity| + track record maturity + structure clarity
        abs_disp = grp["disparity_pct"].abs().fillna(0.30)
        # 0.0% -> 100, 0.5% -> 60, 1.0%+ -> 20
        disp_pts = np.clip(100.0 - abs_disp * 80.0, 20.0, 100.0)
        maturity_pts = np.clip(grp["history_years"].fillna(0.5) / 3.0 * 100.0, 35.0, 100.0)
        struct_pts = grp["structure"].map(
            {"Passive": 100.0, "Active": 85.0, "Synthetic": 78.0, "CoveredCall": 60.0}
        ).fillna(75.0)
        df.loc[idx, "score_quality"] = (0.45 * disp_pts + 0.30 * maturity_pts + 0.25 * struct_pts).round(2)

        # 4. Risk-Adjusted Performance (25%): Sharpe (60%) + MDD resilience (40%) within category
        # Note: for Parking / KR_Bond with ultra-low vol, clip Sharpe to [-1, 3] before ranking
        sharpe_clean = grp["sharpe"].clip(-1.5, 3.0)
        sharpe_pts = percentile_score(sharpe_clean, higher_is_better=True)
        mdd_pts = percentile_score(grp["mdd_full_pct"], higher_is_better=True)  # less negative = higher
        df.loc[idx, "score_perf"] = (0.60 * sharpe_pts + 0.40 * mdd_pts).round(2)

    df["total_score"] = (
        0.35 * df["score_cost"]
        + 0.25 * df["score_scale_liq"]
        + 0.15 * df["score_quality"]
        + 0.25 * df["score_perf"]
    ).round(2)

    # Category rank & subcategory rank
    df["cat_rank"] = df.groupby("category")["total_score"].rank(ascending=False, method="min").astype(int)
    df["subcat_rank"] = df.groupby("subcategory")["total_score"].rank(ascending=False, method="min").astype(int)

    df = df.sort_values(["category", "total_score"], ascending=[True, False]).reset_index(drop=True)

    # Build top picks per subcategory (Top 2-3 excluding Benchmark_Compare unless noted)
    top_rows = []
    for subcat, grp in df.groupby("subcategory"):
        ranked = grp.sort_values("total_score", ascending=False)
        for _, row in ranked.head(3).iterrows():
            top_rows.append(row)
    top_df = pd.DataFrame(top_rows).sort_values(["category", "subcategory", "subcat_rank"])

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "etf_scorecard.csv", index=False, encoding="utf-8-sig")
    top_df.to_csv(PROCESSED_DIR / "subcategory_top_picks.csv", index=False, encoding="utf-8-sig")

    print("\n=== DA-lab 47-ETF Quantitative Scorecard Summary (Top 5 per Category) ===")
    for cat in ["overseas_equity", "bond_safe", "dividend_income", "domestic_equity"]:
        sub = df[df["category"] == cat].head(6)
        print(f"\n[{cat}]")
        cols = [
            "cat_rank", "ticker", "name", "subcategory", "real_expense_pct",
            "aum_100m_krw", "cagr_3y_pct", "cagr_full_pct", "mdd_full_pct", "sharpe", "total_score"
        ]
        print(sub[cols].to_string(index=False))

    return df, top_df


if __name__ == "__main__":
    score_universe()
