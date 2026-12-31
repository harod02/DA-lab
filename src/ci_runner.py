"""CI/CD Runner for GitHub Actions Automated Monthly Strategy Analysis & Quarter-End Reviews.

Handles Korea Standard Time (Asia/Seoul) month-end / quarter-end date gating cleanly
without fragile shell date math, and executes the live 2027+ tracking pipeline:
  - Monthly (`--task monthly`): runs on true month-end (Jan 31, Feb 28/29, ..., Dec 30 KRX close)
  - Quarterly (`--task quarterly`): runs on true quarter-end (Mar 31, Jun 30, Sep 30, Dec 30)
  - Manual dispatch (`--force`): always executes immediately for the resolved/specified period
"""

from __future__ import annotations

import argparse
import calendar
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from src.fetch_data import run_fetch
from src.screen_etfs import score_universe
from src.backtest import run_all_backtests
from src.visualize import generate_all_charts
from src.paper_portfolio import SIM_DIR, run_simulation_suite
from src.monthly_analysis import generate_monthly_analysis
from src.quarterly_review import generate_quarterly_review
from src.visualize_sim import generate_simulation_charts

KST = ZoneInfo("Asia/Seoul")
CUM_START_DEFAULT = "2027-01-01"


def is_target_run_day(dt_kst: datetime, task: str) -> bool:
    """Return True if dt_kst is the exact KST target date for monthly or quarterly execution.

    Note: December runs on Dec 30 (KRX official year-end last trading day, since Dec 31 is a KRX holiday).
    Other months run on their exact calendar last day (28/29/30/31).
    """
    y, m, d = dt_kst.year, dt_kst.month, dt_kst.day
    last_dom = calendar.monthrange(y, m)[1]
    target_day = 30 if m == 12 else last_dom

    if task == "monthly":
        return d == target_day
    if task == "quarterly":
        return m in (3, 6, 9, 12) and d == target_day
    raise ValueError(f"Unknown task: {task}")


def resolve_period_windows(dt_kst: datetime, override_period: str | None = None) -> dict:
    """Compute exact month & quarter labels and ISO date boundaries from a KST datetime."""
    y, m = dt_kst.year, dt_kst.month
    last_dom = calendar.monthrange(y, m)[1]
    m_label = f"{y}_{m:02d}"
    m_start = f"{y}-{m:02d}-01"
    m_end = f"{y}-{m:02d}-{last_dom:02d}"

    q_num = (m - 1) // 3 + 1
    q_start_m = (q_num - 1) * 3 + 1
    q_end_m = q_num * 3
    q_end_dom = calendar.monthrange(y, q_end_m)[1]
    q_label = override_period or f"{y}_Q{q_num}"
    q_start = f"{y}-{q_start_m:02d}-01"
    q_end = f"{y}-{q_end_m:02d}-{q_end_dom:02d}"

    return {
        "date_kst": dt_kst.strftime("%Y-%m-%d"),
        "month_label": override_period if (override_period and "_Q" not in override_period) else m_label,
        "m_start": m_start,
        "m_end": m_end,
        "quarter_label": q_label,
        "q_start": q_start,
        "q_end": q_end,
        "cum_start": CUM_START_DEFAULT,
    }


def _write_github_output(kv: dict) -> None:
    """Append key=value pairs to GITHUB_OUTPUT when running inside GitHub Actions."""
    import os

    out_file = os.environ.get("GITHUB_OUTPUT")
    if not out_file:
        return
    with open(out_file, "a", encoding="utf-8") as fh:
        for k, v in kv.items():
            fh.write(f"{k}={v}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="DA-lab GitHub Actions CI Runner")
    parser.add_argument("--task", choices=["monthly", "quarterly"], required=True)
    parser.add_argument("--force", action="store_true", help="Bypass date-gate check (for workflow_dispatch)")
    parser.add_argument("--date", default=None, help="Override KST date YYYY-MM-DD (for testing)")
    parser.add_argument("--period", default=None, help="Optional period label override (e.g. 2027_01 or 2027_Q1)")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved schedule decision without running pipeline")
    args = parser.parse_args()

    dt_kst = datetime.strptime(args.date, "%Y-%m-%d").replace(tzinfo=KST) if args.date else datetime.now(KST)
    should_run = args.force or is_target_run_day(dt_kst, args.task)
    windows = resolve_period_windows(dt_kst, override_period=args.period)

    print(json.dumps({"task": args.task, "should_run": should_run, "force": args.force, **windows}, indent=2, ensure_ascii=False))

    if args.dry_run:
        _write_github_output({"executed": "false"})
        return
    if not should_run:
        print(f"[ci_runner] Today ({windows['date_kst']} KST) is not the scheduled target day for '{args.task}'. Skipping cleanly.")
        _write_github_output({"executed": "false"})
        return

    # 1. Refresh full market dataset, 47-ETF scorecard, dual backtest & base charts
    print("\n[ci_runner] Step 1/4: Fetching latest market data & updating scorecard/backtests...")
    run_fetch()
    score_universe()
    run_all_backtests()
    generate_all_charts()

    # 2. Update 2027+ live integer-share virtual paper-trading ledger
    print("\n[ci_runner] Step 2/4: Updating live 2027+ paper-trading ledger...")
    run_simulation_suite(mode="live")

    live_summary = SIM_DIR / "live_2027_summary.csv"
    live_daily = SIM_DIR / "live_2027_daily_nav.csv"
    live_holdings = SIM_DIR / "live_2027_holdings.csv"
    use_rehearsal = False

    if not live_summary.exists():
        if args.force:
            print("[ci_runner] Pre-2027 manual test detected (--force): running 2026 dress-rehearsal for end-to-end verification...")
            run_simulation_suite(mode="dress-rehearsal")
            live_summary = SIM_DIR / "rehearsal_2026_summary.csv"
            live_daily = SIM_DIR / "rehearsal_2026_daily_nav.csv"
            live_holdings = SIM_DIR / "rehearsal_2026_holdings.csv"
            windows["cum_start"] = "2026-01-01"
            use_rehearsal = True
        else:
            print("[ci_runner] Live 2027+ trading data is not yet available (pre-2027 market open). Exiting cleanly.")
            _write_github_output({"executed": "false"})
            return

    # 3. Generate simulation performance chart
    print("\n[ci_runner] Step 3/4: Updating simulation performance chart...")
    generate_simulation_charts(is_live=not use_rehearsal)
    chart_name = "06_paper_trading_2026_rehearsal.png" if use_rehearsal else "06_live_2027_paper_tracking.png"
    chart_path = Path(__file__).resolve().parent.parent / "data" / "charts" / chart_name

    # 4. Run monthly analysis (always) + quarterly official review (if quarterly task)
    print(f"\n[ci_runner] Step 4/4: Running {args.task} evaluation report (rehearsal={use_rehearsal})...")
    m_label = f"{windows['month_label']}_test" if use_rehearsal else windows["month_label"]
    monthly_report = generate_monthly_analysis(
        month_label=m_label,
        summary_csv=live_summary,
        daily_nav_csv=live_daily,
        holdings_csv=live_holdings,
        m_start=windows["m_start"],
        m_end=windows["m_end"],
        cum_start=windows["cum_start"],
        is_dress_rehearsal=use_rehearsal,
    )

    primary_report = monthly_report
    period_label = m_label
    if args.task == "quarterly":
        q_label = f"{windows['quarter_label']}_test" if use_rehearsal else windows["quarter_label"]
        primary_report = generate_quarterly_review(
            period_label=q_label,
            summary_csv=live_summary,
            daily_nav_csv=live_daily,
            holdings_csv=live_holdings,
            q_start=windows["q_start"],
            q_end=windows["q_end"],
            cum_start=windows["cum_start"],
            is_dress_rehearsal=use_rehearsal,
        )
        period_label = q_label

    _write_github_output(
        {
            "executed": "true",
            "period_label": period_label,
            "report_path": str(primary_report),
            "chart_path": str(chart_path) if chart_path.exists() else "",
        }
    )
    print(f"\n[ci_runner] Completed '{args.task}' run successfully.")


if __name__ == "__main__":
    main()
