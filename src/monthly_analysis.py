"""Monthly Strategy Analysis & Early-Warning Monitoring Engine.

Runs every month (매월 말 또는 첫 영업일 체결 후) to evaluate:
  1. Month-over-Month (당월) and Cumulative performance of Models A / B / C (TWR, XIRR, MDD, IRP risky ratio).
  2. Monthly ETF health early-warning scan (AUM, liquidity, disparity, real expense ratio drift).
  3. Monthly drift check & next-month DCA priority allocation (현금흐름 우선 매수 가이드).
  4. Saves structured JSON + Markdown monthly report under `docs/monthly/` to feed into the
     formal quarter-end review & strategy revision (`src/quarterly_review.py`).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.paper_portfolio import load_strategy
from src.quarterly_review import (
    audit_holdings_health,
    compute_rebalance_recommendations,
    evaluate_hypotheses,
    _quarter_twr_return,
)
from src.sector_watchlist import evaluate_sector_watchlist, render_watchlist_markdown

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
SIM_DIR = ROOT_DIR / "data" / "simulation"
MONTHLY_DIR = ROOT_DIR / "docs" / "monthly"


def generate_monthly_analysis(
    month_label: str,
    summary_csv: Path,
    daily_nav_csv: Path,
    holdings_csv: Path,
    m_start: str,
    m_end: str,
    cum_start: str,
    is_dress_rehearsal: bool = False,
) -> Path:
    """Produce monthly strategy analysis report (Markdown) and JSON snapshot."""
    MONTHLY_DIR.mkdir(parents=True, exist_ok=True)
    SIM_DIR.mkdir(parents=True, exist_ok=True)

    strategy = load_strategy()
    summary_df = pd.read_csv(summary_csv)
    daily_nav_df = pd.read_csv(daily_nav_csv, parse_dates=["Date"])
    holdings_df = pd.read_csv(holdings_csv, dtype={"ticker": str})
    scorecard_df = pd.read_csv(PROCESSED_DIR / "etf_scorecard.csv", dtype={"ticker": str})
    dom_prices = pd.read_csv(RAW_DIR / "domestic_etf_prices.csv", index_col="Date", parse_dates=True)

    hyp_results = evaluate_hypotheses(dom_prices, m_start, m_end, cum_start)
    health_df = audit_holdings_health(strategy, scorecard_df)
    rebal_df = compute_rebalance_recommendations(holdings_df, strategy)

    model_rows = []
    for _, s in summary_df.iterrows():
        mid = s["model_id"]
        m_twr = _quarter_twr_return(daily_nav_df, mid, m_start, m_end)
        model_rows.append(
            {
                "model_id": mid,
                "month_twr_pct": m_twr,
                "cum_twr_pct": s["twr_total_return_pct"],
                "xirr_pct": s["xirr_pct"],
                "twr_mdd_pct": s["twr_mdd_pct"],
                "twr_sharpe": s["twr_sharpe"],
                "final_value_krw": s["final_value_krw"],
                "total_deposited_krw": s["total_deposited_krw"],
                "ending_irp_risky_pct": s["ending_irp_risky_pct"],
                "cum_net_div_krw": s["cum_net_div_krw"],
            }
        )

    warnings = health_df[health_df["flags"] != "정상"][["ticker", "name", "flags", "verdict"]].to_dict(orient="records")

    watchlist_result: dict = {"enabled": False}
    try:
        watchlist_result = evaluate_sector_watchlist(
            strategy,
            as_of_end=m_end,
            label=month_label,
        )
    except Exception as exc:
        print(f"  [WARN] Sector watchlist evaluation skipped due to error: {exc}")

    payload = {
        "month": month_label,
        "analysis_cycle": "monthly",
        "strategy_version": strategy["strategy_version"],
        "month_window": [m_start, m_end],
        "cumulative_window": [cum_start, m_end],
        "is_dress_rehearsal": is_dress_rehearsal,
        "generated_at": datetime.now().isoformat(),
        "models": model_rows,
        "monthly_hypothesis_pulse": hyp_results,
        "early_warnings": warnings,
        "sector_watchlist": {
            "enabled": watchlist_result.get("enabled", False),
            "macro_headline": watchlist_result.get("macro", {}).get("regime", {}).get("headline"),
            "top_picks": [
                {"ticker": p["ticker"], "name": p["name"], "theme": p["theme"], "total_score": p["total_score"]}
                for p in watchlist_result.get("top_picks", [])
            ],
            "krx_emerging_radar": watchlist_result.get("krx_emerging_radar", []),
        },
    }
    (SIM_DIR / f"monthly_{month_label}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    tag = " [2026-12 드레스 리허설 샘플]" if is_dress_rehearsal else ""
    lines = [
        f"# 월간 전략 분석 리포트: `{month_label}`{tag}",
        "",
        f"> **당월 분석 구간**: `{m_start}` ~ `{m_end}` (누적: `{cum_start}` ~ `{m_end}`)  ",
        f"> **적용 전략 버전**: `{strategy['strategy_version']}` (월간 분석 · 분기말 공식 리밸런싱/전략 개정)  ",
        f"> **생성 시각**: {datetime.now().strftime('%Y-%m-%d %H:%M')}  ",
        "",
        "---",
        "",
        "## 1. 모델별 월간·누적 가상 투자 성과",
        "",
        "| 모델 | 누적 원금 | 평가자산 | **당월 TWR** | 누적 TWR | **적립 XIRR** | 누적 MDD | 샤프 | 수령 분배금 | 기말 IRP 위험비중 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in model_rows:
        m_str = f"{r['month_twr_pct']:+.2f}%" if pd.notna(r["month_twr_pct"]) else "-"
        lines.append(
            f"| **{r['model_id']}** | {r['total_deposited_krw']:,.0f}원 | **{r['final_value_krw']:,.0f}원** "
            f"| **{m_str}** | {r['cum_twr_pct']:+.2f}% | **{r['xirr_pct']:+.2f}%** "
            f"| {r['twr_mdd_pct']:.2f}% | {r['twr_sharpe']:.3f} | {r['cum_net_div_krw']:,.0f}원 | {r['ending_irp_risky_pct']:.1f}% |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. 월간 핵심 가설 펄스 체크 (분기말 판정용 누적 로그)",
        "",
        "| 가설 ID | 검증 항목 | 당월 실현 수치 | 누적 실현 수치 | 당월 신호 |",
        "| :--- | :--- | :--- | :--- | :---: |",
    ]
    for h in hyp_results:
        lines.append(
            f"| `{h['id']}` | {h['title']} | {h['quarter_metric'].replace('당분기', '당월')} "
            f"| {h['cumulative_metric']} | **{h['status']}** |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. 편입 종목 조기경보 및 익월 적립금 우선 배분 (`NEXT_DCA_PRIORITY`)",
        "",
        f"- **종목 건전성 조기경보**: {len(warnings)}건" + (
            " — " + "; ".join(f"{w['name']}({w['ticker']}: {w['flags']})" for w in warnings) if warnings else " (전 종목 정상)"
        ),
        "- **익월(차기 월초) 우선 매수 대상 종목 (목표 비중 하회 종목)**:",
    ]
    prio = rebal_df[rebal_df["action"].isin(["NEXT_DCA_PRIORITY", "BUY_REBALANCE"])].sort_values(
        ["model_id", "account", "drift_pctp"]
    )
    for _, p in prio.iterrows():
        lines.append(
            f"  - `{p['model_id']}` [{p['account']}] **{p['name']} (`{p['ticker']}`)** — 목표 {p['target_weight_pct']:.1f}% vs 현재 {p['actual_weight_pct']:.2f}% (괴리 `{p['drift_pctp']:+.2f}%p`, 부족분 {p['delta_krw']:+,.0f}원)"
        )

    if watchlist_result.get("enabled"):
        lines += render_watchlist_markdown(
            watchlist_result,
            section_num=4,
            is_quarterly=False,
            is_live=not is_dress_rehearsal,
        )

    lines += [
        "",
        "> *참고: 월간 분석에서는 조기경보 탐지, 익월 적립금 우선 배분(현금흐름 리밸런싱), 유망 섹터 워치리스트(관찰 전용)를 수행하며, ±5%p 초과 매매 리밸런싱 및 전략 버전 개정(`v1→v2`)은 분기말(3·6·9·12월) 공식 평가에서 확정합니다.*",
    ]

    out_md = MONTHLY_DIR / f"{month_label}_monthly_analysis.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[monthly_analysis] Generated monthly report: {out_md}")
    return out_md


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DA-lab Monthly Strategy Analysis Engine")
    parser.add_argument("--month", default="2026_12_dress_rehearsal", help="Month label (e.g. 2027_01)")
    parser.add_argument("--m-start", default="2026-12-01", help="Month start YYYY-MM-DD")
    parser.add_argument("--m-end", default="2026-12-30", help="Month end YYYY-MM-DD")
    parser.add_argument("--cum-start", default="2026-01-01", help="Cumulative start YYYY-MM-DD")
    parser.add_argument("--live", action="store_true", help="Evaluate live 2027+ ledger")
    args = parser.parse_args()

    if args.live:
        s_csv = SIM_DIR / "live_2027_summary.csv"
        d_csv = SIM_DIR / "live_2027_daily_nav.csv"
        h_csv = SIM_DIR / "live_2027_holdings.csv"
    else:
        s_csv = SIM_DIR / "rehearsal_2026_summary.csv"
        d_csv = SIM_DIR / "rehearsal_2026_daily_nav.csv"
        h_csv = SIM_DIR / "rehearsal_2026_holdings.csv"

    generate_monthly_analysis(
        month_label=args.month,
        summary_csv=s_csv,
        daily_nav_csv=d_csv,
        holdings_csv=h_csv,
        m_start=args.m_start,
        m_end=args.m_end,
        cum_start=args.cum_start,
        is_dress_rehearsal=not args.live,
    )
