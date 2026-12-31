"""Semi-Annual Re-Analysis, Hypothesis Evaluation & Strategy Feedback Engine.

Designed to run every June 30 (H1) and December 31 (H2) starting 2027-H1:
  1. Audits actual paper-portfolio performance against 2026 baseline expectations (CAGR band, MDD limit, IRP 70% cap).
  2. Re-tests the 4 core investment hypotheses on realized review-period market data:
       - H1: FX Unhedged (UH) vs Hedged (H)
       - H2: IRP 30% Aggressive Mixed (BondMix50 / TDF) vs Pure Bond / Parking
       - H3: Standard Index vs Covered Call Total Return
       - H4: Holdings Health & Peer Replacement Check (AUM, Liquidity, Disparity, Expense Creep, Scorecard Rank)
  3. Generates concrete Rebalance / Strategy Feedback verdicts (`KEEP`, `REBALANCE`, `SWAP_CANDIDATE`, `REWEIGHT_REVIEW`)
     and writes a structured Korean semi-annual review report under `docs/reviews/`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.paper_portfolio import CONFIG_PATH, load_strategy

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
SIM_DIR = ROOT_DIR / "data" / "simulation"
REVIEWS_DIR = ROOT_DIR / "docs" / "reviews"


def _period_return(prices: pd.DataFrame, ticker: str, start: str, end: str) -> float:
    if ticker not in prices.columns:
        return np.nan
    s = prices[ticker].loc[start:end].dropna()
    if len(s) < 5:
        return np.nan
    return round(float((s.iloc[-1] / s.iloc[0] - 1.0) * 100.0), 2)


def evaluate_hypotheses(
    dom_prices: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> List[dict]:
    """Re-test the 4 core investment hypotheses on the realized review window."""
    results = []

    # H1: FX Unhedged vs Hedged (S&P500 & US30Y)
    spx_uh = _period_return(dom_prices, "379800", start_date, end_date)
    spx_h = _period_return(dom_prices, "449180", start_date, end_date)
    b30_uh = _period_return(dom_prices, "476760", start_date, end_date)
    b30_h = _period_return(dom_prices, "453850", start_date, end_date)
    h1_pass = (pd.notna(spx_uh) and pd.notna(spx_h) and spx_uh >= spx_h)
    results.append(
        {
            "id": "H1_FX_UH_vs_H",
            "title": "환노출(UH) vs 환헤지(H) 장기 우위 검증",
            "realized_metric": f"S&P500 UH {spx_uh:+.2f}% vs H {spx_h:+.2f}% ; 미30년채 UH {b30_uh:+.2f}% vs H {b30_h:+.2f}%",
            "status": "PASS (가설 부합)" if h1_pass else "WATCH (단기 원화강세 역전)",
            "action": "환노출 기본 원칙 유지" if h1_pass else "단기 환율 하락 구간 확인 — 1반기 이탈은 원칙 유지, 2반기 연속 역전 시 채권부 환헤지 비중 재검토",
        }
    )

    # H2: IRP 30% Aggressive Mixed vs Pure Bond / Parking
    mix_spx = _period_return(dom_prices, "438080", start_date, end_date)
    mix_ndx = _period_return(dom_prices, "438100", start_date, end_date)
    tdf_45 = _period_return(dom_prices, "0025N0", start_date, end_date)
    kr_10y = _period_return(dom_prices, "471230", start_date, end_date)
    mmf = _period_return(dom_prices, "488770", start_date, end_date)
    best_mix = np.nanmax([mix_spx, mix_ndx, tdf_45])
    best_def = np.nanmax([kr_10y, mmf])
    h2_pass = (pd.notna(best_mix) and pd.notna(best_def) and best_mix >= best_def)
    results.append(
        {
            "id": "H2_IRP_Mixed_vs_Bond",
            "title": "IRP 안전자산 30%: 공격적 혼합형 vs 순수 채권·파킹",
            "realized_metric": f"S&P혼합50 {mix_spx:+.2f}% / 나스닥혼합50 {mix_ndx:+.2f}% / TDF2045 {tdf_45:+.2f}% vs 국고채10년 {kr_10y:+.2f}% / MMF {mmf:+.2f}%",
            "status": "PASS (가설 부합)" if h2_pass else "WATCH (방어형 단기 우위)",
            "action": "IRP 30% 공격적 혼합형 유지" if h2_pass else "약세/환율조정 국면에서 방어형 쿠션 작동 확인 — 모델 B의 하이브리드(혼합50+국고채10년) 유효성 재확인",
        }
    )

    # H3: Standard Index vs Covered Call (Total Return)
    schd_std = _period_return(dom_prices, "458730", start_date, end_date)
    schd_cc = _period_return(dom_prices, "458760", start_date, end_date)
    ndx_std = _period_return(dom_prices, "133690", start_date, end_date)
    ndx_cc = _period_return(dom_prices, "486290", start_date, end_date)
    h3_pass = (pd.notna(schd_std) and pd.notna(schd_cc) and schd_std >= schd_cc) and (
        pd.notna(ndx_std) and pd.notna(ndx_cc) and ndx_std >= ndx_cc
    )
    results.append(
        {
            "id": "H3_Standard_vs_CoveredCall",
            "title": "일반 지수형 vs 커버드콜 총수익(분배금 재투자) 비교",
            "realized_metric": f"미배당 일반 {schd_std:+.2f}% vs 타겟CC {schd_cc:+.2f}% ; 나스닥 일반 {ndx_std:+.2f}% vs 데일리CC {ndx_cc:+.2f}%",
            "status": "PASS (커버드콜 배제 정당)" if h3_pass else "WATCH (횡보장 커버드콜 선방)",
            "action": "자산 증식기 코어에서 커버드콜 배제 원칙 유지" if h3_pass else "횡보/하락장 프리미엄 효과 관찰 — 누적 3년 총수익 기준 우위 유지 시까지 편입 보류",
        }
    )

    return results


def audit_holdings_health(strategy_cfg: dict, scorecard_df: pd.DataFrame) -> pd.DataFrame:
    """Check every unique held ETF across Models A/B/C for AUM, liquidity, disparity, expense creep, and peer challengers."""
    rules = strategy_cfg["rules"]
    sc = scorecard_df.copy()
    sc["ticker"] = sc["ticker"].astype(str)
    sc_map = sc.set_index("ticker")

    held_specs: Dict[str, dict] = {}
    for m in strategy_cfg["models"].values():
        for specs in m["accounts"].values():
            for sp in specs:
                held_specs[sp["ticker"]] = sp

    rows = []
    for t, sp in sorted(held_specs.items()):
        if t not in sc_map.index:
            continue
        r = sc_map.loc[t]
        exp_creep = round(float(r["real_expense_pct"]) - float(sp["baseline_expense_pct"]), 4)
        aum_ok = float(r["aum_100m_krw"]) >= rules["min_aum_100m_krw"]
        liq_ok = float(r["liq_m_krw"]) >= rules["min_daily_val_m_krw"]
        disp_ok = abs(float(r["disparity_pct"])) <= rules["max_disparity_abs_pct"]
        cost_ok = exp_creep <= rules["max_expense_creep_pctp"]

        # Check if any peer in the exact same subcategory significantly beats current holding
        subcat = r["subcategory"]
        peers = sc[(sc["subcategory"] == subcat) & (sc["ticker"] != t) & (sc["hard_filter_pass"] == True)]
        challenger = None
        if len(peers):
            top_peer = peers.sort_values("total_score", ascending=False).iloc[0]
            score_gap = float(top_peer["total_score"]) - float(r["total_score"])
            cost_save = float(r["real_expense_pct"]) - float(top_peer["real_expense_pct"])
            if score_gap >= 5.0 and cost_save >= 0.03:
                challenger = f"{top_peer['name']}({top_peer['ticker']}, 점수 +{score_gap:.1f}, 비용 -{cost_save:.3f}%p)"

        flags = []
        if not aum_ok:
            flags.append("AUM 미달")
        if not liq_ok:
            flags.append("유동성 미달")
        if not disp_ok:
            flags.append("괴리율 초과")
        if not cost_ok:
            flags.append(f"실부담 상승(+{exp_creep:.3f}%p)")
        if challenger:
            flags.append("동종 우위 대안 출현")

        verdict = "KEEP (유지)" if not flags else ("SWAP_CANDIDATE (교체 검토)" if challenger or not aum_ok else "WATCH (주의 관찰)")
        rows.append(
            {
                "ticker": t,
                "name": sp["name"],
                "subcategory": subcat,
                "baseline_expense_pct": sp["baseline_expense_pct"],
                "current_expense_pct": round(float(r["real_expense_pct"]), 4),
                "expense_creep_pctp": exp_creep,
                "aum_100m_krw": int(r["aum_100m_krw"]),
                "liq_m_krw": round(float(r["liq_m_krw"]), 1),
                "disparity_pct": round(float(r["disparity_pct"]), 3),
                "scorecard_pts": round(float(r["total_score"]), 2),
                "subcat_rank": int(r["subcat_rank"]),
                "challenger": challenger or "-",
                "verdict": verdict,
                "flags": ", ".join(flags) if flags else "정상",
            }
        )
    return pd.DataFrame(rows)


def compute_rebalance_recommendations(holdings_df: pd.DataFrame, strategy_cfg: dict) -> pd.DataFrame:
    """Identify positions exceeding the ±5%p drift band and generate concrete rebalance actions."""
    band = strategy_cfg["rules"]["drift_band_pct"]
    rows = []
    for (mid, acc), grp in holdings_df.groupby(["model_id", "account"]):
        non_cash = grp[grp["ticker"] != "CASH"]
        max_drift = float(non_cash["drift_pctp"].abs().max()) if len(non_cash) else 0.0
        needs_rebal = max_drift >= band
        acc_tot = float(grp["market_value_krw"].sum())
        for _, r in non_cash.iterrows():
            target_val = acc_tot * (float(r["target_weight_pct"]) / 100.0)
            delta_krw = target_val - float(r["market_value_krw"])
            p = float(r["price_krw"])
            delta_qty = int(round(delta_krw / p)) if p > 0 else 0
            action = "HOLD"
            if needs_rebal:
                if delta_qty > 0:
                    action = "BUY_REBALANCE"
                elif delta_qty < 0:
                    action = "SELL_REBALANCE"
            elif delta_krw > 0:
                action = "NEXT_DCA_PRIORITY"
            rows.append(
                {
                    "model_id": mid,
                    "account": "연금저축" if acc == "pension_savings" else "IRP",
                    "ticker": r["ticker"],
                    "name": r["name"],
                    "target_weight_pct": r["target_weight_pct"],
                    "actual_weight_pct": r["actual_weight_pct"],
                    "drift_pctp": r["drift_pctp"],
                    "delta_krw": round(delta_krw, 0),
                    "suggested_qty": delta_qty,
                    "action": action,
                }
            )
    return pd.DataFrame(rows)


def generate_semiannual_review(
    period_label: str,
    summary_csv: Path,
    holdings_csv: Path,
    start_date: str,
    end_date: str,
    is_dress_rehearsal: bool = False,
) -> Path:
    """Run full semi-annual evaluation and emit Markdown review + JSON/CSV artifacts."""
    REVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    SIM_DIR.mkdir(parents=True, exist_ok=True)

    strategy = load_strategy()
    summary_df = pd.read_csv(summary_csv)
    holdings_df = pd.read_csv(holdings_csv, dtype={"ticker": str})
    scorecard_df = pd.read_csv(PROCESSED_DIR / "etf_scorecard.csv", dtype={"ticker": str})
    dom_prices = pd.read_csv(RAW_DIR / "domestic_etf_prices.csv", index_col="Date", parse_dates=True)

    hyp_results = evaluate_hypotheses(dom_prices, start_date, end_date)
    health_df = audit_holdings_health(strategy, scorecard_df)
    rebal_df = compute_rebalance_recommendations(holdings_df, strategy)

    # Evaluate each model against its baseline risk/return guardrails
    # Note: Korean IRP 70% risky cap applies at purchase time; temporary intraday/price drift
    # >70% is legal (no new risky buys allowed until back <=70%). Check ending_irp_risky_pct <= 70%.
    model_evals = []
    for _, r in summary_df.iterrows():
        mid = r["model_id"]
        mcfg = strategy["models"][mid]
        mdd_limit = mcfg["expected_mdd_limit_pct"]
        mdd_ok = float(r["twr_mdd_pct"]) >= mdd_limit
        irp_end_ok = float(r["ending_irp_risky_pct"]) <= strategy["rules"]["irp_max_risky_pct"]
        verdict = "KEEP (전략 유지)" if (mdd_ok and irp_end_ok) else "REWEIGHT_REVIEW (리스크 한도 점검)"
        model_evals.append(
            {
                "model_id": mid,
                "model_name": mcfg["name"],
                "period_return_pct": r["simple_return_pct"],
                "xirr_pct": r["xirr_pct"],
                "twr_total_return_pct": r["twr_total_return_pct"],
                "twr_mdd_pct": r["twr_mdd_pct"],
                "mdd_limit_pct": mdd_limit,
                "twr_sharpe": r["twr_sharpe"],
                "ending_irp_risky_pct": r["ending_irp_risky_pct"],
                "max_irp_risky_pct": r["max_irp_risky_pct"],
                "mdd_check": "PASS" if mdd_ok else "BREACH",
                "irp_rule_check": "PASS" if irp_end_ok else "OVER_70_REBAL",
                "verdict": verdict,
            }
        )
    model_eval_df = pd.DataFrame(model_evals)

    # Save structured review outputs
    health_df.to_csv(SIM_DIR / f"review_{period_label}_holdings_health.csv", index=False, encoding="utf-8-sig")
    rebal_df.to_csv(SIM_DIR / f"review_{period_label}_rebalance_actions.csv", index=False, encoding="utf-8-sig")
    payload = {
        "period": period_label,
        "strategy_version": strategy["strategy_version"],
        "review_window": [start_date, end_date],
        "is_dress_rehearsal": is_dress_rehearsal,
        "generated_at": datetime.now().isoformat(),
        "model_evaluations": model_evals,
        "hypothesis_checks": hyp_results,
        "swap_candidates": health_df[health_df["verdict"].str.startswith("SWAP")]["ticker"].tolist(),
    }
    (SIM_DIR / f"review_{period_label}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Build Markdown Semi-Annual Review Report
    tag = " [2026 연간 드레스 리허설 검증본]" if is_dress_rehearsal else ""
    best_sharpe_row = model_eval_df.sort_values("twr_sharpe", ascending=False).iloc[0]
    best_ret_row = model_eval_df.sort_values("xirr_pct", ascending=False).iloc[0]

    lines = [
        f"# 반기 전략 평가 및 피드백 리포트: `{period_label}`{tag}",
        "",
        f"> **평가 구간**: `{start_date}` ~ `{end_date}`  ",
        f"> **적용 전략 버전**: `{strategy['strategy_version']}`  ",
        f"> **생성 시각**: {datetime.now().strftime('%Y-%m-%d %H:%M')}  ",
        "",
        "---",
        "",
        "## 1. 모델별 가상 투자 실현 성과 vs 기준선 평가",
        "",
        "| 모델 | 투자원금 | 평가자산 | 단순수익률 | **적립 XIRR** | 시간가중수익(TWR) | 실현 MDD (한도) | **샤프지수** | IRP 위험비중 (기말/최대) | **종합 판정** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, s in summary_df.iterrows():
        ev = model_eval_df[model_eval_df["model_id"] == s["model_id"]].iloc[0]
        lines.append(
            f"| **{s['model_id']}** | {s['total_deposited_krw']:,.0f}원 | **{s['final_value_krw']:,.0f}원** "
            f"| {s['simple_return_pct']:+.2f}% | **{s['xirr_pct']:+.2f}%** | {s['twr_total_return_pct']:+.2f}% "
            f"| {s['twr_mdd_pct']:.2f}% ({ev['mdd_limit_pct']:.1f}%) | **{s['twr_sharpe']:.3f}** "
            f"| {s['ending_irp_risky_pct']:.1f}% / {s['max_irp_risky_pct']:.1f}% ({ev['irp_rule_check']}) | **{ev['verdict']}** |"
        )

    lines += [
        "",
        f"- **구간 최고 수익 모델**: `{best_ret_row['model_id']}` (적립 XIRR **{best_ret_row['xirr_pct']:+.2f}%**, 시간가중 **{best_ret_row['twr_total_return_pct']:+.2f}%**)",
        f"- **구간 최고 효율(Sharpe) 모델**: `{best_sharpe_row['model_id']}` (샤프지수 **{best_sharpe_row['twr_sharpe']:.3f}**, MDD {best_sharpe_row['twr_mdd_pct']:.2f}%)",
        "",
        "---",
        "",
        "## 2. 핵심 리서치 가설 사후 검증 (Forecast vs Realized)",
        "",
        "| 가설 ID | 검증 항목 | 구간 실현 수치 | 판정 | 전략 재반영 조치 |",
        "| :--- | :--- | :--- | :---: | :--- |",
    ]
    for h in hyp_results:
        lines.append(
            f"| `{h['id']}` | {h['title']} | {h['realized_metric']} | **{h['status']}** | {h['action']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. 편입 ETF 건전성 감사 및 동종 대안(Swap) 점검",
        "",
        "| 종목코드 | 종목명 | 기준 비용 | 현재 실부담 | 비용 변화 | AUM (억) | 60일 거래대금 | 괴리율 | 스코어 | 동종 우위 대안 | **판정** |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |",
    ]
    for _, h in health_df.iterrows():
        lines.append(
            f"| `{h['ticker']}` | {h['name']} | {h['baseline_expense_pct']:.4f}% | {h['current_expense_pct']:.4f}% "
            f"| {h['expense_creep_pctp']:+.4f}%p | {h['aum_100m_krw']:,} | {h['liq_m_krw']:,.0f}백만 "
            f"| {h['disparity_pct']:+.2f}% | {h['scorecard_pts']:.1f} (#{h['subcat_rank']}) | {h['challenger']} | **{h['verdict']}** |"
        )

    lines += [
        "",
        "---",
        "",
        "## 4. 계좌별 목표 비중 괴리율(Drift) 및 차기 리밸런싱·매수 액션",
        "",
        "| 모델 | 계좌 | 종목명 (`코드`) | 목표 비중 | 현재 비중 | 괴리(%p) | 조정 금액 | 권고 조치 |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, rb in rebal_df.iterrows():
        lines.append(
            f"| `{rb['model_id']}` | {rb['account']} | {rb['name']} (`{rb['ticker']}`) "
            f"| {rb['target_weight_pct']:.1f}% | {rb['actual_weight_pct']:.2f}% | {rb['drift_pctp']:+.2f}%p "
            f"| {rb['delta_krw']:+,.0f}원 ({rb['suggested_qty']:+d}주) | `{rb['action']}` |"
        )

    # Determine next-half governance summary
    any_swap = len(payload["swap_candidates"]) > 0
    any_breach = any(e["mdd_check"] != "PASS" or e["irp_rule_check"] != "PASS" for e in model_evals)
    watch_hyps = [h["id"] for h in hyp_results if h["status"].startswith("WATCH")]

    lines += [
        "",
        "---",
        "",
        "## 5. 차기 반기 전략 재반영 결정 (Strategy Feedback Decision)",
        "",
        f"- **종목 교체(Swap) 필요 여부**: {'있음 → ' + ', '.join(payload['swap_candidates']) if any_swap else '없음 (전 편입 종목 건전성·비용 기준 통과)'}",
        f"- **리스크 한도(MDD / IRP 70%) 이탈 여부**: {'이탈 감지 — 비중 재조정 필요' if any_breach else '전 모델 한도 내 정상 운용 (PASS)'}",
        f"- **단기 가설 이탈(WATCH) 항목**: {', '.join(watch_hyps) if watch_hyps else '없음 (전 가설 부합)'}",
        "- **전략 버전 결정**:",
        "  - 단기 1개 반기의 환율·스타일 순환(WATCH)만으로 장기 10년+ 코어 전략을 성급히 변경하지 않고 **`v1.0` 기본 구조 유지 + 현금흐름 우선 매수(`NEXT_DCA_PRIORITY`)**로 비중 괴리를 흡수합니다.",
        "  - 향후 **2개 반기 연속** 동일 가설 이탈, 편입 종목 실부담비용 `+0.05%p` 초과 상승, 또는 동종 1위 대비 5점 이상 열위 발생 시 `config/strategy_v2_*.json`을 생성해 신규 납입분부터 전략을 공식 개정합니다.",
    ]

    out_md = REVIEWS_DIR / f"{period_label}_review.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[semiannual_review] Generated review report: {out_md}")
    return out_md


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DA-lab Semi-Annual Review & Strategy Feedback Engine")
    parser.add_argument("--period", default="2026_H2_dress_rehearsal", help="Review period label (e.g. 2027_H1)")
    parser.add_argument("--start", default="2026-01-01", help="Review window start YYYY-MM-DD")
    parser.add_argument("--end", default="2026-12-30", help="Review window end YYYY-MM-DD")
    parser.add_argument("--live", action="store_true", help="Evaluate live 2027+ ledger instead of 2026 dress rehearsal")
    args = parser.parse_args()

    if args.live:
        s_csv = SIM_DIR / "live_2027_summary.csv"
        h_csv = SIM_DIR / "live_2027_holdings.csv"
    else:
        s_csv = SIM_DIR / "rehearsal_2026_summary.csv"
        h_csv = SIM_DIR / "rehearsal_2026_holdings.csv"

    generate_semiannual_review(
        period_label=args.period,
        summary_csv=s_csv,
        holdings_csv=h_csv,
        start_date=args.start,
        end_date=args.end,
        is_dress_rehearsal=not args.live,
    )
