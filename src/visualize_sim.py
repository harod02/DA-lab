"""Generate Korean simulation & governance charts for 2026 dress-rehearsal & 2027+ paper portfolio."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from src.visualize import setup_korean_font

ROOT_DIR = Path(__file__).resolve().parent.parent
SIM_DIR = ROOT_DIR / "data" / "simulation"
CHARTS_DIR = ROOT_DIR / "data" / "charts"


def generate_simulation_charts(is_live: bool = False) -> None:
    setup_korean_font()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    prefix = "live_2027" if is_live else "rehearsal_2026"
    daily_csv = SIM_DIR / f"{prefix}_daily_nav.csv"
    sum_csv = SIM_DIR / f"{prefix}_summary.csv"
    if not daily_csv.exists():
        print(f"[visualize_sim] {daily_csv} not found, skipping.")
        return

    daily = pd.read_csv(daily_csv, parse_dates=["Date"])
    summ = pd.read_csv(sum_csv)

    colors = {
        "Model_A_CoreGrowth": "#1f77b4",
        "Model_B_BalancedSharpe": "#2ca02c",
        "Model_C_MaxGrowth": "#d62728",
    }
    labels = {
        "Model_A_CoreGrowth": "모델 A. 핵심성장·채권혼합50 (P2)",
        "Model_B_BalancedSharpe": "모델 B. 글로벌·국내 배당균형 (P6)",
        "Model_C_MaxGrowth": "모델 C. 초장기성장·TDF (P1)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))

    # Left: Actual Paper-Trading Market Value vs Cumulative Deposited Principal
    first_mid = list(colors.keys())[0]
    base_d = daily[daily["model_id"] == first_mid].set_index("Date")
    ax1.fill_between(
        base_d.index,
        0,
        base_d["total_deposited_krw"] / 1e4,
        color="#e0e0e0",
        alpha=0.55,
        label=f"누적 납입원금 ({base_d['total_deposited_krw'].iloc[-1]/1e4:,.0f}만 원)",
    )
    ax1.plot(base_d.index, base_d["total_deposited_krw"] / 1e4, color="#666666", linestyle="--", lw=1.2)

    for mid, color in colors.items():
        sub = daily[daily["model_id"] == mid].set_index("Date")
        row = summ[summ["model_id"] == mid].iloc[0]
        lbl = f"{labels[mid]} → {row['final_value_krw']/1e4:,.0f}만 (XIRR {row['xirr_pct']:+.1f}%)"
        ax1.plot(sub.index, sub["total_value_krw"] / 1e4, color=color, lw=2.2, label=lbl)

    title_prefix = "2027+ 실전 가상투자" if is_live else "2026 연간 드레스 리허설 (정수 주·실제 분배금·분기 리밸런싱)"
    ax1.set_title(f"① {title_prefix}: 모델별 평가자산 추이", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylabel("평가자산 (만 원)", fontsize=10, fontweight="bold")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:,.0f}만"))
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Right: Time-Weighted Return (%) & IRP Risky Ratio Monitoring
    for mid, color in colors.items():
        sub = daily[daily["model_id"] == mid].set_index("Date")
        row = summ[summ["model_id"] == mid].iloc[0]
        twr_pct = (sub["twr_nav"] - 1.0) * 100.0
        ax2.plot(
            sub.index,
            twr_pct,
            color=color,
            lw=2.0,
            label=f"{labels[mid]} (TWR {row['twr_total_return_pct']:+.1f}%, MDD {row['twr_mdd_pct']:.1f}%)",
        )
    ax2.axhline(0, color="#333333", lw=0.9, linestyle="--")
    ax2.set_title("② 시간가중 누적수익률(TWR) — 시장 변동성 대응력 비교", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_ylabel("누적 시간가중 수익률 (%)", fontsize=10, fontweight="bold")
    ax2.legend(loc="lower left", frameon=True, fontsize=8.5)

    plt.tight_layout()
    out_png = CHARTS_DIR / ("06_live_2027_paper_tracking.png" if is_live else "06_paper_trading_2026_rehearsal.png")
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()
    print(f"[visualize_sim] Saved chart: {out_png}")


if __name__ == "__main__":
    generate_simulation_charts(is_live=False)
