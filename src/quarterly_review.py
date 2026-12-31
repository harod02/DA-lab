"""Quarterly Re-Analysis, Hypothesis Evaluation & Strategy Feedback Engine.

Designed to run every quarter-end — Q1 (Mar 31), Q2 (Jun 30), Q3 (Sep 30), Q4 (Dec 31) starting 2027-Q1:
  1. Audits actual paper-portfolio performance against 2026 baseline expectations (CAGR band, MDD limit, IRP 70% cap),
     reporting both single-quarter (당분기) and cumulative (누적) returns so short-term noise is contextualized.
  2. Re-tests the 3 core investment hypotheses on realized quarter & cumulative market data:
       - H1: FX Unhedged (UH) vs Hedged (H)
       - H2: IRP 30% Aggressive Mixed (BondMix50 / TDF) vs Pure Bond / Parking
       - H3: Standard Index vs Covered Call Total Return
  3. Audits every held ETF for AUM, liquidity, disparity, expense creep, and peer challengers (`SWAP_CANDIDATE`).
  4. Generates concrete quarterly rebalance & strategy feedback verdicts (`KEEP`, `REBALANCE`, `SWAP_CANDIDATE`,
     `REWEIGHT_REVIEW`) with a 2-consecutive-quarter (6-month) structural revision rule, and writes a structured
     Korean quarterly review report under `docs/reviews/`.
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
from src.sector_watchlist import evaluate_sector_watchlist, render_watchlist_markdown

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


def _quarter_twr_return(daily_nav_df: pd.DataFrame, model_id: str, q_start: str, q_end: str) -> float:
    sub = daily_nav_df[daily_nav_df["model_id"] == model_id].set_index("Date").loc[q_start:q_end]
    if len(sub) < 2 or "twr_nav" not in sub.columns:
        return np.nan
    return round(float((sub["twr_nav"].iloc[-1] / sub["twr_nav"].iloc[0] - 1.0) * 100.0), 2)


def evaluate_hypotheses(
    dom_prices: pd.DataFrame,
    q_start: str,
    q_end: str,
    cum_start: str,
) -> List[dict]:
    """Re-test the 3 core investment hypotheses on both current-quarter and cumulative windows."""
    results = []

    # H1: FX Unhedged vs Hedged (S&P500 & US30Y)
    q_spx_uh = _period_return(dom_prices, "379800", q_start, q_end)
    q_spx_h = _period_return(dom_prices, "449180", q_start, q_end)
    c_spx_uh = _period_return(dom_prices, "379800", cum_start, q_end)
    c_spx_h = _period_return(dom_prices, "449180", cum_start, q_end)
    h1_q_pass = (pd.notna(q_spx_uh) and pd.notna(q_spx_h) and q_spx_uh >= q_spx_h)
    results.append(
        {
            "id": "H1_FX_UH_vs_H",
            "title": "환노출(UH) vs 환헤지(H) 우위 검증",
            "quarter_metric": f"당분기 S&P500 UH {q_spx_uh:+.2f}% vs H {q_spx_h:+.2f}%",
            "cumulative_metric": f"누적 S&P500 UH {c_spx_uh:+.2f}% vs H {c_spx_h:+.2f}%",
            "status": "PASS (가설 부합)" if h1_q_pass else "WATCH (단기 환율 역전)",
            "action": "환노출 기본 원칙 유지" if h1_q_pass else "단기 원화 강세 영향 관찰 — 1개 분기 이탈은 유지, 2개 분기 연속 역전 시 채권부 환헤지 비중 재검토",
        }
    )

    # H2: IRP 30% Aggressive Mixed vs Pure Bond / Parking
    q_mix = np.nanmax([
        _period_return(dom_prices, "438080", q_start, q_end),
        _period_return(dom_prices, "438100", q_start, q_end),
        _period_return(dom_prices, "0025N0", q_start, q_end),
    ])
    q_def = np.nanmax([
        _period_return(dom_prices, "471230", q_start, q_end),
        _period_return(dom_prices, "488770", q_start, q_end),
    ])
    c_mix = np.nanmax([
        _period_return(dom_prices, "438080", cum_start, q_end),
        _period_return(dom_prices, "438100", cum_start, q_end),
        _period_return(dom_prices, "0025N0", cum_start, q_end),
    ])
    c_def = np.nanmax([
        _period_return(dom_prices, "471230", cum_start, q_end),
        _period_return(dom_prices, "488770", cum_start, q_end),
    ])
    h2_q_pass = (pd.notna(q_mix) and pd.notna(q_def) and q_mix >= q_def)
    results.append(
        {
            "id": "H2_IRP_Mixed_vs_Bond",
            "title": "IRP 안전자산 30%: 공격적 혼합형 vs 순수 채권·파킹",
            "quarter_metric": f"당분기 혼합형 최고 {q_mix:+.2f}% vs 방어형 최고 {q_def:+.2f}%",
            "cumulative_metric": f"누적 혼합형 최고 {c_mix:+.2f}% vs 방어형 최고 {c_def:+.2f}%",
            "status": "PASS (가설 부합)" if h2_q_pass else "WATCH (방어형 분기 우위)",
            "action": "IRP 30% 공격적 혼합형 유지" if h2_q_pass else "조정장 방어 쿠션 작동 확인 — 모델 B의 하이브리드(혼합50+국고채10년) 유효성 재확인",
        }
    )

    # H3: Standard Index vs Covered Call (Total Return)
    q_schd = _period_return(dom_prices, "458730", q_start, q_end)
    q_schd_cc = _period_return(dom_prices, "458760", q_start, q_end)
    q_ndx = _period_return(dom_prices, "133690", q_start, q_end)
    q_ndx_cc = _period_return(dom_prices, "486290", q_start, q_end)
    c_schd = _period_return(dom_prices, "458730", cum_start, q_end)
    c_schd_cc = _period_return(dom_prices, "458760", cum_start, q_end)
    h3_q_pass = (pd.notna(q_schd) and pd.notna(q_schd_cc) and q_schd >= q_schd_cc) and (
        pd.notna(q_ndx) and pd.notna(q_ndx_cc) and q_ndx >= q_ndx_cc
    )
    results.append(
        {
            "id": "H3_Standard_vs_CoveredCall",
            "title": "일반 지수형 vs 커버드콜 총수익(분배금 재투자) 비교",
            "quarter_metric": f"당분기 미배당 {q_schd:+.2f}% vs CC {q_schd_cc:+.2f}% ; 나스닥 {q_ndx:+.2f}% vs CC {q_ndx_cc:+.2f}%",
            "cumulative_metric": f"누적 미배당 {c_schd:+.2f}% vs CC {c_schd_cc:+.2f}%",
            "status": "PASS (커버드콜 배제 정당)" if h3_q_pass else "WATCH (횡보장 커버드콜 선방)",
            "action": "자산 증식기 코어에서 커버드콜 배제 원칙 유지" if h3_q_pass else "단기 프리미엄 방어 관찰 — 누적 총수익 우위 유지 시까지 코어 편입 보류",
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
    """Identify positions exceeding the ±5%p drift band and generate concrete quarterly rebalance actions."""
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


def generate_quarterly_review(
    period_label: str,
    summary_csv: Path,
    daily_nav_csv: Path,
    holdings_csv: Path,
    q_start: str,
    q_end: str,
    cum_start: str,
    is_dress_rehearsal: bool = False,
) -> Path:
    """Run full quarterly evaluation and emit Markdown review + JSON/CSV artifacts."""
    REVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    SIM_DIR.mkdir(parents=True, exist_ok=True)

    strategy = load_strategy()
    summary_df = pd.read_csv(summary_csv)
    daily_nav_df = pd.read_csv(daily_nav_csv, parse_dates=["Date"])
    holdings_df = pd.read_csv(holdings_csv, dtype={"ticker": str})
    scorecard_df = pd.read_csv(PROCESSED_DIR / "etf_scorecard.csv", dtype={"ticker": str})
    dom_prices = pd.read_csv(RAW_DIR / "domestic_etf_prices.csv", index_col="Date", parse_dates=True)

    hyp_results = evaluate_hypotheses(dom_prices, q_start, q_end, cum_start)
    health_df = audit_holdings_health(strategy, scorecard_df)
    rebal_df = compute_rebalance_recommendations(holdings_df, strategy)

    model_evals = []
    for _, r in summary_df.iterrows():
        mid = r["model_id"]
        mcfg = strategy["models"][mid]
        mdd_limit = mcfg["expected_mdd_limit_pct"]
        mdd_ok = float(r["twr_mdd_pct"]) >= mdd_limit
        irp_end_ok = float(r["ending_irp_risky_pct"]) <= strategy["rules"]["irp_max_risky_pct"]
        q_twr = _quarter_twr_return(daily_nav_df, mid, q_start, q_end)
        verdict = "KEEP (전략 유지)" if (mdd_ok and irp_end_ok) else "REWEIGHT_REVIEW (리스크 한도 점검)"
        model_evals.append(
            {
                "model_id": mid,
                "model_name": mcfg["name"],
                "quarter_twr_pct": q_twr,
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

    health_df.to_csv(SIM_DIR / f"review_{period_label}_holdings_health.csv", index=False, encoding="utf-8-sig")
    rebal_df.to_csv(SIM_DIR / f"review_{period_label}_rebalance_actions.csv", index=False, encoding="utf-8-sig")

    watchlist_result: dict = {"enabled": False}
    try:
        watchlist_result = evaluate_sector_watchlist(
            strategy,
            as_of_end=q_end,
            label=period_label,
        )
    except Exception as exc:
        print(f"  [WARN] Sector watchlist evaluation skipped in quarterly review: {exc}")

    payload = {
        "period": period_label,
        "review_cycle": "quarterly",
        "strategy_version": strategy["strategy_version"],
        "quarter_window": [q_start, q_end],
        "cumulative_window": [cum_start, q_end],
        "is_dress_rehearsal": is_dress_rehearsal,
        "generated_at": datetime.now().isoformat(),
        "model_evaluations": model_evals,
        "hypothesis_checks": hyp_results,
        "swap_candidates": health_df[health_df["verdict"].str.startswith("SWAP")]["ticker"].tolist(),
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
    (SIM_DIR / f"review_{period_label}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    tag = " [2026 연간·Q4 드레스 리허설 검증본]" if is_dress_rehearsal else ""
    best_sharpe_row = model_eval_df.sort_values("twr_sharpe", ascending=False).iloc[0]
    best_ret_row = model_eval_df.sort_values("xirr_pct", ascending=False).iloc[0]
    watch_q_limit = strategy["rules"]["consecutive_watch_quarters_for_revision"]

    lines = [
        f"# 분기 전략 평가 및 피드백 리포트: `{period_label}`{tag}",
        "",
        f"> **당분기 평가 구간**: `{q_start}` ~ `{q_end}` (누적 구간: `{cum_start}` ~ `{q_end}`)  ",
        f"> **적용 전략 버전**: `{strategy['strategy_version']}` (분기 재분석·리밸런싱 체계: 3·6·9·12월)  ",
        f"> **생성 시각**: {datetime.now().strftime('%Y-%m-%d %H:%M')}  ",
        "",
        "---",
        "",
        "## 1. 모델별 가상 투자 실현 성과 vs 기준선 평가",
        "",
        "| 모델 | 누적 원금 | 평가자산 | **당분기 TWR** | 누적 TWR | **적립 XIRR** | 실현 MDD (한도) | **샤프지수** | IRP 위험비중 (기말/최대) | **종합 판정** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, s in summary_df.iterrows():
        ev = model_eval_df[model_eval_df["model_id"] == s["model_id"]].iloc[0]
        q_twr_str = f"{ev['quarter_twr_pct']:+.2f}%" if pd.notna(ev["quarter_twr_pct"]) else "-"
        lines.append(
            f"| **{s['model_id']}** | {s['total_deposited_krw']:,.0f}원 | **{s['final_value_krw']:,.0f}원** "
            f"| **{q_twr_str}** | {s['twr_total_return_pct']:+.2f}% | **{s['xirr_pct']:+.2f}%** "
            f"| {s['twr_mdd_pct']:.2f}% ({ev['mdd_limit_pct']:.1f}%) | **{s['twr_sharpe']:.3f}** "
            f"| {s['ending_irp_risky_pct']:.1f}% / {s['max_irp_risky_pct']:.1f}% ({ev['irp_rule_check']}) | **{ev['verdict']}** |"
        )

    lines += [
        "",
        f"- **누적 최고 수익 모델**: `{best_ret_row['model_id']}` (적립 XIRR **{best_ret_row['xirr_pct']:+.2f}%**, 누적 TWR **{best_ret_row['twr_total_return_pct']:+.2f}%**)",
        f"- **누적 최고 효율(Sharpe) 모델**: `{best_sharpe_row['model_id']}` (샤프지수 **{best_sharpe_row['twr_sharpe']:.3f}**, MDD {best_sharpe_row['twr_mdd_pct']:.2f}%)",
        "",
        "---",
        "",
        "## 2. 핵심 리서치 가설 분기 사후 검증 (Forecast vs Realized)",
        "",
        "| 가설 ID | 검증 항목 | 당분기 실현 수치 | 누적 실현 수치 | 판정 | 전략 재반영 조치 |",
        "| :--- | :--- | :--- | :--- | :---: | :--- |",
    ]
    for h in hyp_results:
        lines.append(
            f"| `{h['id']}` | {h['title']} | {h['quarter_metric']} | {h['cumulative_metric']} | **{h['status']}** | {h['action']} |"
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
        "## 4. 계좌별 목표 비중 괴리율(Drift) 및 차기 분기 리밸런싱·매수 액션",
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

    any_swap = len(payload["swap_candidates"]) > 0
    any_breach = any(e["mdd_check"] != "PASS" or e["irp_rule_check"] != "PASS" for e in model_evals)
    watch_hyps = [h["id"] for h in hyp_results if h["status"].startswith("WATCH")]

    lines += [
        "",
        "---",
        "",
        "## 5. 차기 분기 전략 재반영 결정 (Quarterly Strategy Feedback Decision)",
        "",
        f"- **종목 교체(Swap) 검토 대상**: {'있음 → ' + ', '.join(payload['swap_candidates']) if any_swap else '없음 (전 편입 종목 건전성·비용 기준 통과)'}",
        f"- **리스크 한도(MDD / IRP 70%) 이탈 여부**: {'이탈 감지 — 비중 재조정 필요' if any_breach else '전 모델 한도 내 정상 운용 (PASS)'}",
        f"- **당분기 가설 관찰(WATCH) 항목**: {', '.join(watch_hyps) if watch_hyps else '없음 (전 가설 부합)'}",
        "- **전략 버전 결정 규칙**:",
        f"  - 단일 분기(3개월)의 단기 환율·스타일 변동만으로 장기 10년+ 코어 전략을 과잉 수정하지 않고 **`{strategy['strategy_version']}` 구조 유지 + 차기 월 적립금 우선 배분(`NEXT_DCA_PRIORITY`)**으로 비중 괴리를 흡수합니다.",
        f"  - 향후 **{watch_q_limit}개 분기 연속(6개월)** 동일 가설 이탈, 편입 종목 실부담비용 `+0.05%p` 초과 상승, 또는 동종 1위 대비 5점 이상 열위 발생 시 `config/strategy_v2_YYYYQX.json`을 생성해 신규 납입분부터 전략을 공식 개정합니다.",
    ]

    if watchlist_result.get("enabled"):
        lines += render_watchlist_markdown(
            watchlist_result,
            section_num=6,
            is_quarterly=True,
            is_live=not is_dress_rehearsal,
        )

    out_md = REVIEWS_DIR / f"{period_label}_review.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[quarterly_review] Generated quarterly review report: {out_md}")
    return out_md


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DA-lab Quarterly Review & Strategy Feedback Engine")
    parser.add_argument("--period", default="2026_Q4_dress_rehearsal", help="Review period label (e.g. 2027_Q1)")
    parser.add_argument("--q-start", default="2026-10-01", help="Current quarter start YYYY-MM-DD")
    parser.add_argument("--q-end", default="2026-12-30", help="Current quarter end YYYY-MM-DD")
    parser.add_argument("--cum-start", default="2026-01-01", help="Cumulative tracking start YYYY-MM-DD")
    parser.add_argument("--live", action="store_true", help="Evaluate live 2027+ ledger instead of 2026 dress rehearsal")
    args = parser.parse_args()

    if args.live:
        s_csv = SIM_DIR / "live_2027_summary.csv"
        d_csv = SIM_DIR / "live_2027_daily_nav.csv"
        h_csv = SIM_DIR / "live_2027_holdings.csv"
    else:
        s_csv = SIM_DIR / "rehearsal_2026_summary.csv"
        d_csv = SIM_DIR / "rehearsal_2026_daily_nav.csv"
        h_csv = SIM_DIR / "rehearsal_2026_holdings.csv"

    generate_quarterly_review(
        period_label=args.period,
        summary_csv=s_csv,
        daily_nav_csv=d_csv,
        holdings_csv=h_csv,
        q_start=args.q_start,
        q_end=args.q_end,
        cum_start=args.cum_start,
        is_dress_rehearsal=not args.live,
    )
