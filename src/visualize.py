"""Generate 5 publication-quality Korean charts for DA-lab pension research reports."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
CHARTS_DIR = ROOT_DIR / "data" / "charts"


def setup_korean_font() -> None:
    """Configure Noto Sans CJK KR font for crisp Korean rendering."""
    font_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ]
    for fp in font_candidates:
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
    plt.rcParams["font.family"] = "Noto Sans CJK JP"  # TTC index 0 or KR alias
    # Explicitly pick KR face if registered
    for f in font_manager.fontManager.ttflist:
        if "Noto Sans CJK KR" in f.name:
            plt.rcParams["font.family"] = f.name
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def chart_1_fee_vs_aum() -> None:
    """Chart 1: Real Expense Ratio vs AUM across the 4 Asset Categories (Highlighting Hidden Cost Gap)."""
    df = pd.read_csv(PROCESSED_DIR / "etf_scorecard.csv")
    # Focus on core & major ETFs with real_expense <= 0.85% for clean readability
    plot_df = df[df["real_expense_pct"] <= 0.85].copy()

    cat_meta = {
        "overseas_equity": ("해외 주식형", "#1f77b4", "o"),
        "bond_safe": ("채권·안전자산(IRP)", "#2ca02c", "s"),
        "dividend_income": ("배당·인컴형", "#ff7f0e", "^"),
        "domestic_equity": ("국내 주식형", "#9467bd", "D"),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2))

    # Left: Scatter of Real Expense vs Log AUM
    for cat, (label, color, marker) in cat_meta.items():
        sub = plot_df[plot_df["category"] == cat]
        ax1.scatter(
            sub["real_expense_pct"],
            sub["aum_100m_krw"] / 10000.0,  # 조 원
            s=90,
            c=color,
            marker=marker,
            alpha=0.82,
            edgecolors="white",
            linewidth=0.7,
            label=label,
        )

    # Annotate key representative winners
    annotate_tickers = ["360200", "360750", "367380", "458730", "148020", "069500", "488770", "438080", "484790", "486290"]
    offsets = {
        "360200": (0.015, 0.35),
        "360750": (-0.01, -4.8),
        "367380": (0.018, 0.0),
        "458730": (0.025, 0.55),
        "148020": (0.01, -0.55),
        "069500": (0.025, 0.0),
        "488770": (0.02, 0.6),
        "438080": (0.02, 0.05),
        "484790": (0.02, -0.04),
        "486290": (-0.18, 0.3),
    }
    for t in annotate_tickers:
        row = plot_df[plot_df["ticker"].astype(str) == t]
        if len(row):
            r = row.iloc[0]
            dx, dy = offsets.get(t, (0.01, 0.1))
            short_name = r["name"].replace("액티브", "").replace("타겟데일리", "").strip()
            ax1.annotate(
                short_name,
                xy=(r["real_expense_pct"], r["aum_100m_krw"] / 10000.0),
                xytext=(r["real_expense_pct"] + dx, max(0.08, r["aum_100m_krw"] / 10000.0 + dy)),
                fontsize=8,
                color="#222222",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6),
            )

    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}조"))
    ax1.set_xlabel("KOFIA 실부담비용 (연 %, 낮을수록 유리)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("순자산총액 AUM (조 원, 로그 스케일)", fontsize=10.5, fontweight="bold")
    ax1.set_title("① 자산군별 실부담비용 vs 순자산총액(AUM) 분포", fontsize=12, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", frameon=True, fontsize=9)

    # Right: "제로보수 함정" — 표기 총보수 vs 실부담비용 (주요 대표 ETF 10종)
    key_codes = ["360200", "360750", "379800", "367380", "133690", "379810", "458730", "489250", "148020", "069500"]
    sub2 = df[df["ticker"].astype(str).isin(key_codes)].copy()
    sub2 = sub2.sort_values("real_expense_pct", ascending=True)
    y_pos = np.arange(len(sub2))
    ax2.barh(y_pos, sub2["listed_fee_pct"], color="#1f77b4", label="표기 총보수")
    ax2.barh(
        y_pos,
        sub2["hidden_cost_gap_pct"],
        left=sub2["listed_fee_pct"],
        color="#e15759",
        alpha=0.85,
        label="숨은 비용 (기타비용 + 매매중개수수료)",
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sub2["name"], fontsize=9)
    for i, (_, r) in enumerate(sub2.iterrows()):
        ax2.text(r["real_expense_pct"] + 0.004, i, f"{r['real_expense_pct']:.3f}%", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, 0.22)
    ax2.set_xlabel("연간 비용률 (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("② '제로보수 함정' 검증: 표기 총보수 vs 실제 실부담비용", fontsize=12, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "01_etf_cost_vs_aum.png", bbox_inches="tight")
    plt.close()


def chart_2_dca_wealth_12y() -> None:
    """Chart 2: 12-Year Monthly DCA (₩750,000/mo) Cumulative Asset Growth across 6 Model Portfolios."""
    dca = pd.read_csv(PROCESSED_DIR / "backtest_12y_dca_curves.csv", index_col="Date", parse_dates=True)
    summary = pd.read_csv(PROCESSED_DIR / "backtest_12y_portfolios.csv")

    fig, ax = plt.subplots(figsize=(13, 6.5))
    colors = {
        "P1_초장기성장_TDF": "#d62728",
        "P2_핵심성장_채권혼합50": "#1f77b4",
        "P6_글로벌국내_배당균형": "#2ca02c",
        "P5_핵심방어_파킹MMF": "#ff7f0e",
        "P3_핵심방어_국고채10년": "#9467bd",
        "P4_핵심방어_미국30년채H": "#8c564b",
    }
    short_labels = {
        "P1_초장기성장_TDF": "P1. 초장기성장 (IRP: TDF2050)",
        "P2_핵심성장_채권혼합50": "P2. 핵심성장 (IRP: S&P채권혼합50)",
        "P6_글로벌국내_배당균형": "P6. 글로벌·국내 배당균형 (Sharpe 1위)",
        "P5_핵심방어_파킹MMF": "P5. 핵심방어 (IRP: 파킹/MMF)",
        "P3_핵심방어_국고채10년": "P3. 핵심방어 (IRP: 국고채10년)",
        "P4_핵심방어_미국30년채H": "P4. 핵심방어 (IRP: 미30년국채H)",
    }

    # Plot cumulative principal first
    ax.fill_between(dca.index, 0, dca["원금누적"] / 1e8, color="#e0e0e0", alpha=0.55, label="누적 납입 원금 (1.08억 원)")
    ax.plot(dca.index, dca["원금누적"] / 1e8, color="#666666", linestyle="--", lw=1.3)

    for col in colors:
        row = summary[summary["portfolio"] == col].iloc[0]
        lbl = f"{short_labels[col]} → {row['dca_final_krw']/1e8:.2f}억 (XIRR {row['dca_xirr_pct']:.1f}%)"
        lw = 2.4 if col in ("P1_초장기성장_TDF", "P2_핵심성장_채권혼합50", "P6_글로벌국내_배당균형") else 1.5
        ax.plot(dca.index, dca[col] / 1e8, label=lbl, color=colors[col], lw=lw)

    # Highlight stress events
    ax.axvspan(pd.Timestamp("2020-02-19"), pd.Timestamp("2020-04-30"), color="#ffcccc", alpha=0.35)
    ax.text(pd.Timestamp("2020-03-15"), 3.15, "2020 코로나", fontsize=8.5, color="#aa2222", ha="center")
    ax.axvspan(pd.Timestamp("2022-01-03"), pd.Timestamp("2022-10-31"), color="#ffe0b2", alpha=0.35)
    ax.text(pd.Timestamp("2022-06-01"), 3.15, "2022 금리인상기", fontsize=8.5, color="#aa5500", ha="center")

    ax.set_title("12년 적립식 백테스트 (2015~2026, 월 75만 원: 연금저축 50만 + IRP 25만, 반기 리밸런싱)", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("포트폴리오 평가자산 (억 원)", fontsize=11, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.1f}억"))
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "02_dca_12y_wealth_growth.png", bbox_inches="tight")
    plt.close()


def chart_3_irp_safe_asset_comparison() -> None:
    """Chart 3: Standalone IRP 30% Safe Asset Strategy Showdown (Aggressive Mixed vs Pure Bond Defense)."""
    irp = pd.read_csv(PROCESSED_DIR / "backtest_12y_irp_scenarios.csv")
    name_map = {
        "IRP_TDF2050_30": "적격 TDF2050\n(주식~78%)",
        "IRP_NDX_BOND50_30": "나스닥100+\n미국채혼합50",
        "IRP_SPX_BOND50_30": "S&P500+\n미국채혼합50",
        "IRP_PARKING_30": "머니마켓/CD\n파킹형",
        "IRP_KR_BOND10Y_30": "국내 국고채\n10년",
        "IRP_US30Y_UH_30": "미국 30년국채\n환노출(UH)",
        "IRP_US30Y_H_30": "미국 30년국채\n환헤지(H)",
    }
    irp["short_name"] = irp["scenario"].map(name_map)
    irp = irp.sort_values("irp_dca_final_krw", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))

    bar_colors = [
        "#d62728" if ("TDF" in s or "BOND50" in s) else ("#2ca02c" if ("PARKING" in s or "KR_BOND" in s) else "#8c564b")
        for s in irp["scenario"]
    ]

    # Left: Final 12Y IRP DCA Wealth (원금 3,600만 원)
    y = np.arange(len(irp))
    ax1.barh(y, irp["irp_dca_final_krw"] / 1e4, color=bar_colors, alpha=0.88)
    ax1.axvline(3600, color="#555555", linestyle="--", lw=1.2, label="누적 납입원금 (3,600만 원)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(irp["short_name"], fontsize=9.5)
    for i, (_, r) in enumerate(irp.iterrows()):
        ax1.text(
            r["irp_dca_final_krw"] / 1e4 + 120,
            i,
            f"{r['irp_dca_final_krw']/1e4:,.0f}만 (XIRR {r['irp_dca_xirr_pct']:.1f}%)",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xlim(0, 13200)
    ax1.set_xlabel("IRP 12년 적립 최종 평가액 (만 원, 월 25만 적립)", fontsize=10.5, fontweight="bold")
    ax1.set_title("① IRP 안전자산 30% 선택별 12년 최종자산 (위험 70% 동일)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=9)

    # Right: Risk-Return Tradeoff (MDD vs CAGR, bubble size = Sharpe)
    scatter_offsets = {
        "IRP_TDF2050_30": (0.28, -0.10),
        "IRP_NDX_BOND50_30": (0.28, 0.05),
        "IRP_SPX_BOND50_30": (0.28, -0.12),
        "IRP_PARKING_30": (-0.15, 0.32),
        "IRP_KR_BOND10Y_30": (0.28, -0.05),
        "IRP_US30Y_UH_30": (0.28, -0.18),
        "IRP_US30Y_H_30": (0.28, -0.08),
    }
    for _, r in irp.iterrows():
        c = "#d62728" if ("TDF" in r["scenario"] or "BOND50" in r["scenario"]) else ("#2ca02c" if ("PARKING" in r["scenario"] or "KR_BOND" in r["scenario"]) else "#8c564b")
        ax2.scatter(abs(r["mdd_pct"]), r["cagr_pct"], s=max(80, r["sharpe"] * 350), color=c, alpha=0.85, edgecolors="black", lw=0.7)
        dx, dy = scatter_offsets.get(r["scenario"], (0.25, -0.10))
        ax2.annotate(
            f"{r['short_name'].replace(chr(10), ' ')}\n(Sharpe {r['sharpe']:.2f})",
            xy=(abs(r["mdd_pct"]), r["cagr_pct"]),
            xytext=(abs(r["mdd_pct"]) + dx, r["cagr_pct"] + dy),
            fontsize=8.2,
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6),
        )
    ax2.set_xlabel("최대낙폭 |MDD| (%, 왼쪽일수록 방어력 우수)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("연평균 복리수익률 CAGR (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("② IRP 안전자산 30% 전략별 위험(|MDD|) vs 수익률(CAGR)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlim(19.0, 29.2)
    ax2.set_ylim(10.5, 16.5)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "03_irp_safe_asset_showdown.png", bbox_inches="tight")
    plt.close()


def chart_4_fx_and_covered_call_validation() -> None:
    """Chart 4: 12-Year Hypothesis Validations — FX (UH vs H) & Covered Call vs Growth."""
    hyp = pd.read_csv(PROCESSED_DIR / "backtest_12y_hypotheses.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))

    # Left: FX UH vs H (S&P500, US10Y, US30Y)
    fx_df = hyp[hyp["test_group"].str.startswith("FX_")].copy()
    labels_fx = ["S&P 500", "미국 10년국채", "미국 30년국채"]
    uh_cagr = [
        fx_df[fx_df["asset"] == "US_SP500_UH"]["cagr_pct"].iloc[0],
        fx_df[fx_df["asset"] == "US_BOND10Y_UH"]["cagr_pct"].iloc[0],
        fx_df[fx_df["asset"] == "US_BOND30Y_UH"]["cagr_pct"].iloc[0],
    ]
    h_cagr = [
        fx_df[fx_df["asset"] == "US_SP500_H"]["cagr_pct"].iloc[0],
        fx_df[fx_df["asset"] == "US_BOND10Y_H"]["cagr_pct"].iloc[0],
        fx_df[fx_df["asset"] == "US_BOND30Y_H"]["cagr_pct"].iloc[0],
    ]
    x = np.arange(len(labels_fx))
    w = 0.34
    b1 = ax1.bar(x - w / 2, uh_cagr, width=w, color="#1f77b4", label="환노출 (UH)")
    b2 = ax1.bar(x + w / 2, h_cagr, width=w, color="#aec7e8", edgecolor="#1f77b4", label="환헤지 (H, 금리차 헤지비용 반영)")
    ax1.axhline(0, color="#333333", lw=0.9)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.35 if h >= 0 else -0.45
        ax1.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.2f}%", ha="center", va=va, fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_fx, fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("12년 연평균 수익률 CAGR (%, 원화 기준)", fontsize=10, fontweight="bold")
    ax1.set_ylim(-4.5, 17.5)
    ax1.set_title("① 환노출(UH) vs 환헤지(H) 12년 장기 성과 비교", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=9)

    # Right: Covered Call vs Standard Growth (12Y Monthly DCA ₩750k -> Final Wealth in 억 원)
    cc_pairs = [
        ("나스닥 100", "US_NDX100_UH", "US_NDX_CC_UH"),
        ("S&P 500", "US_SP500_UH", "US_SPX_CC_UH"),
    ]
    labels_cc = [p[0] for p in cc_pairs]
    std_val = [hyp[hyp["asset"] == p[1]]["dca_final_krw"].iloc[0] / 1e8 for p in cc_pairs]
    cc_val = [hyp[hyp["asset"] == p[2]]["dca_final_krw"].iloc[0] / 1e8 for p in cc_pairs]

    x2 = np.arange(len(labels_cc))
    c1 = ax2.bar(x2 - w / 2, std_val, width=w, color="#2ca02c", label="일반 지수추종 ETF (UH)")
    c2 = ax2.bar(x2 + w / 2, cc_val, width=w, color="#e15759", alpha=0.88, label="커버드콜 ETF (분배금 100% 재투자 포함)")
    ax2.axhline(1.08, color="#555555", linestyle="--", lw=1.1, label="12년 누적 납입원금 (1.08억 원)")
    for bar in list(c1) + list(c2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}억", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_cc, fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("12년 적립식 최종 평가액 (억 원, 총수익 기준)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 4.6)
    ax2.set_title("② 커버드콜 장기 성장 저해 검증 (12년 적립, 분배금 전액 재투자)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "04_fx_and_covered_call_validation.png", bbox_inches="tight")
    plt.close()


def chart_5_drawdown_and_tax() -> None:
    """Chart 5: Crisis Drawdown Comparison + 12Y After-Tax Wealth (2026 Foreign Tax Credit Rule)."""
    nav = pd.read_csv(PROCESSED_DIR / "backtest_12y_nav_curves.csv", index_col="Date", parse_dates=True)
    tax = pd.read_csv(PROCESSED_DIR / "backtest_12y_tax_simulation.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))

    # Left: Drawdown curves for P1, P2, P3, P6
    show = [
        ("P1_초장기성장_TDF", "P1. 초장기성장 (TDF)", "#d62728"),
        ("P2_핵심성장_채권혼합50", "P2. 핵심성장 (채권혼합50)", "#1f77b4"),
        ("P3_핵심방어_국고채10년", "P3. 핵심방어 (국고채10년)", "#9467bd"),
        ("P6_글로벌국내_배당균형", "P6. 글로벌·국내 배당균형", "#2ca02c"),
    ]
    for col, lbl, c in show:
        dd = (nav[col] / nav[col].cummax() - 1.0) * 100.0
        ax1.plot(dd.index, dd, label=f"{lbl} (MDD {dd.min():.1f}%)", color=c, lw=1.5)
    ax1.axhline(-20, color="#999999", linestyle=":", lw=1.0)
    ax1.set_title("① 12년 주요 위기 구간 드로우다운(MDD) 추이 (2015~2026)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylabel("고점 대비 하락률 (%)", fontsize=10, fontweight="bold")
    ax1.legend(loc="lower left", fontsize=8.8)

    # Right: 12Y After-Tax Wealth Comparison (₩9M/yr)
    short_tax = [
        "일반 과세계좌\n(15.4% 과세)",
        "연금계좌\n(13.2% 공제\n별도보관)",
        "연금계좌\n(13.2% 공제\n매년 재투자)",
        "연금계좌\n(16.5% 공제\n재투자+4.4%)",
    ]
    vals = tax["after_tax_wealth_krw"] / 1e8
    gains = tax["vs_general_gain_krw"] / 1e4
    colors_t = ["#999999", "#6baed6", "#1f77b4", "#08519c"]
    x = np.arange(len(short_tax))
    bars = ax2.bar(x, vals, width=0.52, color=colors_t)
    ax2.axhline(1.08, color="#444444", linestyle="--", lw=1.1, label="본인 납입원금 (1.08억 원)")
    for i, bar in enumerate(bars):
        h = bar.get_height()
        extra = f"\n(+{gains.iloc[i]:,.0f}만)" if i > 0 else "\n(기준)"
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f}억{extra}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_tax, fontsize=9)
    ax2.set_ylim(0, 3.0)
    ax2.set_ylabel("12년 후 세후 최종 자산 (억 원)", fontsize=10, fontweight="bold")
    ax2.set_title("② 계좌별 12년 세후 자산 비교 (연 900만 납입, 2026.7 외납공제 반영)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "05_drawdown_and_tax_advantage.png", bbox_inches="tight")
    plt.close()


def generate_all_charts() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    setup_korean_font()
    chart_1_fee_vs_aum()
    chart_2_dca_wealth_12y()
    chart_3_irp_safe_asset_comparison()
    chart_4_fx_and_covered_call_validation()
    chart_5_drawdown_and_tax()
    print(f"[visualize] Generated 5 charts in {CHARTS_DIR}")


if __name__ == "__main__":
    generate_all_charts()
