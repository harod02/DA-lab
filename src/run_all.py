"""One-click reproducible research pipeline runner for DA-lab.

Usage:
    python -m src.run_all            # Run full pipeline (fetch -> screen -> backtest -> charts)
    python -m src.run_all --no-fetch # Re-run analysis & charts from cached data/raw/ CSVs
"""

from __future__ import annotations

import argparse

from src.fetch_data import run_fetch
from src.screen_etfs import score_universe
from src.backtest import run_all_backtests
from src.visualize import generate_all_charts


def main() -> None:
    parser = argparse.ArgumentParser(description="DA-lab Personal Pension Quantitative Research Pipeline")
    parser.add_argument("--no-fetch", action="store_true", help="Skip live API fetching and use cached CSVs")
    args = parser.parse_args()

    if not args.no_fetch:
        print("=== [1/4] Fetching live KRX ETF & 12-Year Proxy Data ===")
        run_fetch()
    else:
        print("=== [1/4] Skipping live fetch (using cached data/raw/) ===")

    print("\n=== [2/4] Scoring & Screening 47 Pension ETF Candidates ===")
    score_universe()

    print("\n=== [3/4] Running Dual Backtesting Engine (12Y Proxy + Real Domestic KRX) ===")
    run_all_backtests()

    print("\n=== [4/4] Generating High-Resolution Korean Charts ===")
    generate_all_charts()

    print("\n[DA-lab] Pipeline completed successfully.")


if __name__ == "__main__":
    main()
