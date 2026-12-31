"""Account-Separated Forward Virtual Paper-Trading Engine (2027-01+) & Dress-Rehearsal Simulator.

Simulates realistic Korean personal pension investing:
  - Separate ledgers for 연금저축펀드 (₩500,000/month) and 개인형 IRP (₩250,000/month)
  - Real integer-share execution (정수 주 매수) using actual KRX closing prices with cash carryover
  - Real dividend/distribution cash collection (15% US WHT on overseas ETFs, 0% on domestic ETFs)
    automatically pooled into account cash for reinvestment on the next monthly buy
  - IRP 70% risky-asset cap monitoring & enforcement (excess cash routed to safe assets when >70%)
  - Quarterly rebalancing (March / June / September / December) with ±5%p drift band rule
  - Generates:
      * 2027-01 Opening Buy Schedule (estimated share counts & leftover cash based on latest close)
      * Live forward tracking ledger (automatically executes every trading month from 2027-01 onward)
      * 2026 Full-Year Dress-Rehearsal replay (2026-01 ~ 2026-12) verifying real-market mechanics
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

from src.backtest import calc_xirr

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config" / "strategy_v1_2027Q1.json"
RAW_DIR = ROOT_DIR / "data" / "raw"
SIM_DIR = ROOT_DIR / "data" / "simulation"


def load_strategy(config_path: Path = CONFIG_PATH) -> dict:
    return json.loads(config_path.read_text(encoding="utf-8"))


def fetch_raw_close_and_dividends(
    tickers: List[str],
    start: str,
    end: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch unadjusted Close prices and cash Dividends per share for KRX ETFs via yfinance.

    Unadjusted close is required for realistic integer-share paper trading so share counts
    and cash dividend payouts match actual brokerage statements!
    """
    unique_tickers = sorted(set(tickers))
    close_map: Dict[str, pd.Series] = {}
    div_map: Dict[str, pd.Series] = {}

    for t in unique_tickers:
        sym = f"{t}.KS"
        try:
            hist = yf.Ticker(sym).history(start=start, end=end, auto_adjust=False, actions=True, timeout=20)
            if hist is not None and len(hist) > 0:
                idx = pd.to_datetime(hist.index).tz_localize(None)
                s_c = pd.Series(hist["Close"].values, index=idx).dropna()
                s_d = pd.Series(hist["Dividends"].values, index=idx).fillna(0.0) if "Dividends" in hist.columns else pd.Series(0.0, index=idx)
                close_map[t] = s_c
                div_map[t] = s_d
        except Exception as exc:
            print(f"  [WARN] Failed to fetch unadjusted history for {t}: {exc}")

    close_df = pd.DataFrame(close_map).sort_index()
    div_df = pd.DataFrame(div_map).sort_index().fillna(0.0)
    close_df.index.name = "Date"
    div_df.index.name = "Date"
    return close_df, div_df


@dataclass
class AccountState:
    account_name: str               # pension_savings | irp
    monthly_deposit: float
    specs: List[dict]               # list of {ticker, name, weight, is_risky, is_overseas}
    shares: Dict[str, int] = field(default_factory=dict)
    cash_krw: float = 0.0
    total_deposited_krw: float = 0.0
    total_gross_div_krw: float = 0.0
    total_wht_krw: float = 0.0
    total_net_div_krw: float = 0.0

    def __post_init__(self) -> None:
        for sp in self.specs:
            self.shares.setdefault(sp["ticker"], 0)

    def holdings_value(self, prices_row: pd.Series) -> Dict[str, float]:
        vals = {}
        for sp in self.specs:
            t = sp["ticker"]
            p = float(prices_row.get(t, np.nan))
            vals[t] = self.shares[t] * p if pd.notna(p) else 0.0
        return vals

    def total_equity_value(self, prices_row: pd.Series) -> float:
        return sum(self.holdings_value(prices_row).values())

    def total_value(self, prices_row: pd.Series) -> float:
        return self.total_equity_value(prices_row) + self.cash_krw

    def risky_ratio_pct(self, prices_row: pd.Series) -> float:
        tot = self.total_value(prices_row)
        if tot <= 0:
            return 0.0
        hvals = self.holdings_value(prices_row)
        risky_val = sum(hvals[sp["ticker"]] for sp in self.specs if sp["is_risky"])
        return risky_val / tot * 100.0


def run_model_paper_simulation(
    model_id: str,
    model_cfg: dict,
    strategy_cfg: dict,
    close_df: pd.DataFrame,
    div_df: pd.DataFrame,
    start_date: str,
    end_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Run exact integer-share account-separated simulation for one model portfolio."""
    rules = strategy_cfg["rules"]
    budgets = strategy_cfg["monthly_budget_krw"]
    drift_band = rules["drift_band_pct"] / 100.0
    rebal_months = set(rules["rebalance_months"])
    irp_max_risky = rules["irp_max_risky_pct"]
    us_wht = rules["us_dividend_wht_rate"]
    kr_wht = rules["kr_dividend_wht_rate"]

    # Collect required tickers for this model
    model_tickers = sorted(
        {sp["ticker"] for acc in model_cfg["accounts"].values() for sp in acc}
    )
    sub_close = close_df.loc[start_date:end_date, [t for t in model_tickers if t in close_df.columns]].ffill()
    sub_close = sub_close.dropna(how="any")
    sub_div = div_df.reindex(sub_close.index).fillna(0.0)

    if len(sub_close) == 0:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {
            "model_id": model_id,
            "status": "PENDING_START",
            "start_date": start_date,
        }

    accounts = {
        acc_name: AccountState(
            account_name=acc_name,
            monthly_deposit=float(budgets[acc_name]),
            specs=specs,
        )
        for acc_name, specs in model_cfg["accounts"].items()
    }

    # Determine first trading day of each month (monthly DCA execution)
    month_periods = sub_close.index.to_period("M")
    first_days = set(sub_close.groupby(month_periods).apply(lambda g: g.index[0]))

    # Determine last trading day of rebalance months (June & Dec)
    rebal_days = set()
    for (yr, mo), g in sub_close.groupby([sub_close.index.year, sub_close.index.month]):
        if mo in rebal_months:
            rebal_days.add(g.index[-1])

    trade_logs: List[dict] = []
    daily_logs: List[dict] = []
    cashflows: List[Tuple[pd.Timestamp, float]] = []

    for dt, px_row in sub_close.iterrows():
        div_row = sub_div.loc[dt]

        # 1. Collect any dividends paid on this date (prior to buy)
        for acc_name, acc in accounts.items():
            for sp in acc.specs:
                t = sp["ticker"]
                d_per_share = float(div_row.get(t, 0.0))
                if d_per_share > 0 and acc.shares[t] > 0:
                    gross = d_per_share * acc.shares[t]
                    wht_rate = us_wht if sp["is_overseas"] else kr_wht
                    wht = gross * wht_rate
                    net = gross - wht
                    acc.cash_krw += net
                    acc.total_gross_div_krw += gross
                    acc.total_wht_krw += wht
                    acc.total_net_div_krw += net
                    trade_logs.append(
                        {
                            "date": dt.strftime("%Y-%m-%d"),
                            "model_id": model_id,
                            "account": acc_name,
                            "event": "DIVIDEND",
                            "ticker": t,
                            "name": sp["name"],
                            "qty": acc.shares[t],
                            "price_krw": round(d_per_share, 2),
                            "amount_krw": round(net, 0),
                            "wht_krw": round(wht, 0),
                            "note": f"분배금 수령(세전 {gross:,.0f}원, 외납세 {wht:,.0f}원)",
                        }
                    )

        # 2. Monthly deposit & cashflow-aware integer-share buying
        if dt in first_days:
            total_dep_today = 0.0
            for acc_name, acc in accounts.items():
                acc.cash_krw += acc.monthly_deposit
                acc.total_deposited_krw += acc.monthly_deposit
                total_dep_today += acc.monthly_deposit

                # Compute target value per holding after deposit (cashflow-directed buying)
                tot_val = acc.total_value(px_row)
                hvals = acc.holdings_value(px_row)
                deficits = {}
                for sp in acc.specs:
                    t = sp["ticker"]
                    target_val = tot_val * sp["weight"]
                    deficits[t] = max(0.0, target_val - hvals[t])

                # Enforce IRP 70% risky cap: if already above 70%, zero out risky deficits first
                if acc_name == "irp" and acc.risky_ratio_pct(px_row) >= irp_max_risky:
                    for sp in acc.specs:
                        if sp["is_risky"]:
                            deficits[sp["ticker"]] = 0.0

                sum_def = sum(deficits.values())
                # Allocate available cash proportionally to deficits (fallback to target weights)
                alloc_budget = {}
                for sp in acc.specs:
                    t = sp["ticker"]
                    frac = (deficits[t] / sum_def) if sum_def > 0 else sp["weight"]
                    alloc_budget[t] = acc.cash_krw * frac

                # First pass: buy integer shares per target budget
                for sp in acc.specs:
                    t = sp["ticker"]
                    p = float(px_row[t])
                    if p <= 0 or pd.isna(p):
                        continue
                    qty = int(alloc_budget[t] // p)
                    # Check IRP 70% rule before buying risky asset
                    if acc_name == "irp" and sp["is_risky"] and qty > 0:
                        cur_risky = sum(acc.holdings_value(px_row)[s["ticker"]] for s in acc.specs if s["is_risky"])
                        max_risky_add = max(0.0, tot_val * (irp_max_risky / 100.0) - cur_risky)
                        qty = min(qty, int(max_risky_add // p))
                    if qty > 0 and qty * p <= acc.cash_krw:
                        cost = qty * p
                        acc.shares[t] += qty
                        acc.cash_krw -= cost
                        trade_logs.append(
                            {
                                "date": dt.strftime("%Y-%m-%d"),
                                "model_id": model_id,
                                "account": acc_name,
                                "event": "MONTHLY_BUY",
                                "ticker": t,
                                "name": sp["name"],
                                "qty": qty,
                                "price_krw": round(p, 0),
                                "amount_krw": round(cost, 0),
                                "wht_krw": 0.0,
                                "note": "월 적립식 정기매수",
                            }
                        )

                # Second pass (greedy sweep): deploy leftover cash to most underweight affordable ticker
                for _ in range(5):
                    tot_val = acc.total_value(px_row)
                    hvals = acc.holdings_value(px_row)
                    candidates = []
                    for sp in acc.specs:
                        t = sp["ticker"]
                        p = float(px_row[t])
                        if p <= acc.cash_krw and p > 0:
                            if acc_name == "irp" and sp["is_risky"]:
                                cur_risky = sum(hvals[s["ticker"]] for s in acc.specs if s["is_risky"])
                                if (cur_risky + p) / tot_val * 100.0 > irp_max_risky:
                                    continue
                            underweight = (tot_val * sp["weight"]) - hvals[t]
                            candidates.append((underweight, t, sp["name"], p))
                    if not candidates:
                        break
                    candidates.sort(reverse=True)
                    best_uw, bt, bname, bp = candidates[0]
                    if best_uw <= 0:
                        break
                    acc.shares[bt] += 1
                    acc.cash_krw -= bp
                    trade_logs.append(
                        {
                            "date": dt.strftime("%Y-%m-%d"),
                            "model_id": model_id,
                            "account": acc_name,
                            "event": "CASH_SWEEP_BUY",
                            "ticker": bt,
                            "name": bname,
                            "qty": 1,
                            "price_krw": round(bp, 0),
                            "amount_krw": round(bp, 0),
                            "wht_krw": 0.0,
                            "note": "잔여현금 최우선 저평가 종목 추가매수",
                        }
                    )

            cashflows.append((dt, -total_dep_today))

        # 3. Quarterly Rebalancing (±5%p Drift Band Check on Mar/Jun/Sep/Dec last trading day)
        if dt in rebal_days:
            for acc_name, acc in accounts.items():
                tot_val = acc.total_value(px_row)
                if tot_val <= 0:
                    continue
                hvals = acc.holdings_value(px_row)
                max_drift = max(abs((hvals[sp["ticker"]] / tot_val) - sp["weight"]) for sp in acc.specs)
                irp_breach = (acc_name == "irp" and acc.risky_ratio_pct(px_row) > irp_max_risky)

                if max_drift >= drift_band or irp_breach:
                    # Sell overweight positions first
                    for sp in acc.specs:
                        t = sp["ticker"]
                        p = float(px_row[t])
                        diff = hvals[t] - tot_val * sp["weight"]
                        if diff > p and p > 0:
                            sell_qty = min(acc.shares[t], int(diff // p))
                            if sell_qty > 0:
                                proceeds = sell_qty * p
                                acc.shares[t] -= sell_qty
                                acc.cash_krw += proceeds
                                trade_logs.append(
                                    {
                                        "date": dt.strftime("%Y-%m-%d"),
                                        "model_id": model_id,
                                        "account": acc_name,
                                        "event": "REBALANCE_SELL",
                                        "ticker": t,
                                        "name": sp["name"],
                                        "qty": -sell_qty,
                                        "price_krw": round(p, 0),
                                        "amount_krw": round(-proceeds, 0),
                                        "wht_krw": 0.0,
                                        "note": f"분기 리밸런싱 매도 (최대괴리 {max_drift*100:.1f}%p)",
                                    }
                                )
                    # Buy underweight positions
                    hvals = acc.holdings_value(px_row)
                    for sp in acc.specs:
                        t = sp["ticker"]
                        p = float(px_row[t])
                        need = tot_val * sp["weight"] - hvals[t]
                        if need >= p and acc.cash_krw >= p and p > 0:
                            buy_qty = int(min(need, acc.cash_krw) // p)
                            if buy_qty > 0:
                                cost = buy_qty * p
                                acc.shares[t] += buy_qty
                                acc.cash_krw -= cost
                                trade_logs.append(
                                    {
                                        "date": dt.strftime("%Y-%m-%d"),
                                        "model_id": model_id,
                                        "account": acc_name,
                                        "event": "REBALANCE_BUY",
                                        "ticker": t,
                                        "name": sp["name"],
                                        "qty": buy_qty,
                                        "price_krw": round(p, 0),
                                        "amount_krw": round(cost, 0),
                                        "wht_krw": 0.0,
                                        "note": f"분기 리밸런싱 매수 (최대괴리 {max_drift*100:.1f}%p)",
                                    }
                                )

        # 4. Daily Mark-to-Market Valuation Log
        ps = accounts["pension_savings"]
        irp = accounts["irp"]
        ps_val = ps.total_value(px_row)
        irp_val = irp.total_value(px_row)
        tot_val = ps_val + irp_val
        tot_dep = ps.total_deposited_krw + irp.total_deposited_krw
        tot_cash = ps.cash_krw + irp.cash_krw
        tot_net_div = ps.total_net_div_krw + irp.total_net_div_krw

        daily_logs.append(
            {
                "Date": dt,
                "model_id": model_id,
                "total_deposited_krw": round(tot_dep, 0),
                "total_value_krw": round(tot_val, 0),
                "profit_krw": round(tot_val - tot_dep, 0),
                "return_pct": round((tot_val / tot_dep - 1.0) * 100.0, 2) if tot_dep > 0 else 0.0,
                "ps_value_krw": round(ps_val, 0),
                "irp_value_krw": round(irp_val, 0),
                "irp_risky_pct": round(irp.risky_ratio_pct(px_row), 2),
                "cash_krw": round(tot_cash, 0),
                "cum_net_div_krw": round(tot_net_div, 0),
            }
        )

    daily_df = pd.DataFrame(daily_logs).set_index("Date")
    trades_df = pd.DataFrame(trade_logs)

    # Final holdings snapshot
    last_dt = sub_close.index[-1]
    last_px = sub_close.iloc[-1]
    holding_rows = []
    for acc_name, acc in accounts.items():
        acc_tot = acc.total_value(last_px)
        for sp in acc.specs:
            t = sp["ticker"]
            p = float(last_px[t])
            val = acc.shares[t] * p
            actual_w = (val / acc_tot * 100.0) if acc_tot > 0 else 0.0
            holding_rows.append(
                {
                    "as_of_date": last_dt.strftime("%Y-%m-%d"),
                    "model_id": model_id,
                    "account": acc_name,
                    "ticker": t,
                    "name": sp["name"],
                    "is_risky": sp["is_risky"],
                    "shares": acc.shares[t],
                    "price_krw": round(p, 0),
                    "market_value_krw": round(val, 0),
                    "target_weight_pct": round(sp["weight"] * 100.0, 1),
                    "actual_weight_pct": round(actual_w, 2),
                    "drift_pctp": round(actual_w - sp["weight"] * 100.0, 2),
                }
            )
        holding_rows.append(
            {
                "as_of_date": last_dt.strftime("%Y-%m-%d"),
                "model_id": model_id,
                "account": acc_name,
                "ticker": "CASH",
                "name": "계좌 예수금(잔여현금)",
                "is_risky": False,
                "shares": 0,
                "price_krw": 1,
                "market_value_krw": round(acc.cash_krw, 0),
                "target_weight_pct": 0.0,
                "actual_weight_pct": round(acc.cash_krw / acc_tot * 100.0, 2) if acc_tot > 0 else 0.0,
                "drift_pctp": round(acc.cash_krw / acc_tot * 100.0, 2) if acc_tot > 0 else 0.0,
            }
        )
    holdings_df = pd.DataFrame(holding_rows)

    # Compute summary metrics including XIRR & Time-Weighted MDD on return curve
    final_val = float(daily_df["total_value_krw"].iloc[-1])
    total_dep = float(daily_df["total_deposited_krw"].iloc[-1])
    cashflows.append((last_dt, final_val))
    xirr = calc_xirr(cashflows)

    # Compute Time-Weighted Return (TWR) NAV for exact drawdown & Sharpe (independent of monthly deposit timing)
    twr_nav = [1.0]
    for i in range(1, len(daily_df)):
        prev_v = daily_df["total_value_krw"].iloc[i - 1]
        cur_v = daily_df["total_value_krw"].iloc[i]
        dep_delta = daily_df["total_deposited_krw"].iloc[i] - daily_df["total_deposited_krw"].iloc[i - 1]
        denom = prev_v + dep_delta
        r = (cur_v / denom - 1.0) if denom > 0 else 0.0
        twr_nav.append(twr_nav[-1] * (1.0 + r))
    twr_series = pd.Series(twr_nav, index=daily_df.index)
    daily_df["twr_nav"] = twr_series
    twr_ret = twr_series.pct_change().dropna()
    twr_mdd = float((twr_series / twr_series.cummax() - 1.0).min() * 100.0)
    twr_vol = float(twr_ret.std() * np.sqrt(252) * 100.0) if len(twr_ret) > 5 else 0.0
    twr_tot = float((twr_series.iloc[-1] - 1.0) * 100.0)
    yrs = max((last_dt - sub_close.index[0]).days / 365.25, 0.1)
    twr_cagr = ((twr_series.iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0
    twr_sharpe = (twr_cagr - 3.0) / twr_vol if twr_vol > 1e-6 else 0.0

    rebal_count = int((trades_df["event"].isin(["REBALANCE_SELL", "REBALANCE_BUY"])).sum()) if len(trades_df) else 0

    summary = {
        "model_id": model_id,
        "model_name": model_cfg["name"],
        "start_date": sub_close.index[0].strftime("%Y-%m-%d"),
        "end_date": last_dt.strftime("%Y-%m-%d"),
        "months_invested": len(first_days),
        "total_deposited_krw": round(total_dep, 0),
        "final_value_krw": round(final_val, 0),
        "profit_krw": round(final_val - total_dep, 0),
        "simple_return_pct": round((final_val / total_dep - 1.0) * 100.0, 2),
        "xirr_pct": round(xirr * 100.0, 2) if pd.notna(xirr) else np.nan,
        "twr_total_return_pct": round(twr_tot, 2),
        "twr_cagr_pct": round(twr_cagr, 2),
        "twr_vol_pct": round(twr_vol, 2),
        "twr_mdd_pct": round(twr_mdd, 2),
        "twr_sharpe": round(twr_sharpe, 3),
        "cum_net_div_krw": round(float(daily_df["cum_net_div_krw"].iloc[-1]), 0),
        "ending_cash_krw": round(float(daily_df["cash_krw"].iloc[-1]), 0),
        "max_irp_risky_pct": round(float(daily_df["irp_risky_pct"].max()), 2),
        "ending_irp_risky_pct": round(float(daily_df["irp_risky_pct"].iloc[-1]), 2),
        "rebalance_trades": rebal_count,
    }
    return daily_df, trades_df, holdings_df, summary


def build_2027_opening_order_sheet(strategy_cfg: dict) -> pd.DataFrame:
    """Generate the exact 2027-01-04 (first trading day) planned buy schedule using 2026-12-30 closing prices."""
    live_meta = pd.read_csv(RAW_DIR / "etf_universe_live.csv", dtype={"ticker": str}).set_index("ticker")
    budgets = strategy_cfg["monthly_budget_krw"]

    rows = []
    for model_id, mcfg in strategy_cfg["models"].items():
        for acc_name, specs in mcfg["accounts"].items():
            acc_budget = float(budgets[acc_name])
            spent = 0.0
            for sp in specs:
                t = sp["ticker"]
                p = float(live_meta.loc[t, "price_krw"]) if t in live_meta.index else np.nan
                target_amt = acc_budget * sp["weight"]
                est_qty = int(target_amt // p) if pd.notna(p) and p > 0 else 0
                est_cost = est_qty * p if pd.notna(p) else 0.0
                spent += est_cost
                rows.append(
                    {
                        "planned_date": "2027-01 (첫 영업일)",
                        "model_id": model_id,
                        "account": "연금저축" if acc_name == "pension_savings" else "IRP",
                        "bucket": "위험자산" if sp["is_risky"] else "안전자산(IRP 30%)",
                        "ticker": t,
                        "name": sp["name"],
                        "target_weight_pct": round(sp["weight"] * 100.0, 1),
                        "target_amount_krw": round(target_amt, 0),
                        "ref_price_20261230_krw": round(p, 0),
                        "est_buy_qty": est_qty,
                        "est_exec_amount_krw": round(est_cost, 0),
                        "unfilled_carryover_krw": round(target_amt - est_cost, 0),
                    }
                )
    return pd.DataFrame(rows)


def run_simulation_suite(mode: str = "all") -> None:
    """Execute 2027-01 opening schedule, 2027+ live paper tracker, and 2026 dress-rehearsal."""
    SIM_DIR.mkdir(parents=True, exist_ok=True)
    strategy = load_strategy()

    all_tickers = sorted(
        {
            sp["ticker"]
            for m in strategy["models"].values()
            for acc in m["accounts"].values()
            for sp in acc
        }
    )

    # 1. Always generate 2027-01 planned opening order sheet
    opening_df = build_2027_opening_order_sheet(strategy)
    opening_df.to_csv(SIM_DIR / "plan_2027_01_opening_orders.csv", index=False, encoding="utf-8-sig")
    print("[paper_portfolio] Saved 2027-01 opening order sheet:")
    print(opening_df[["model_id", "account", "ticker", "name", "target_amount_krw", "ref_price_20261230_krw", "est_buy_qty", "est_exec_amount_krw"]].to_string(index=False))

    # 2. Fetch unadjusted prices + dividends from 2026-01-01 to latest
    today_str = datetime.now().strftime("%Y-%m-%d")
    end_fetch = max(today_str, "2027-01-05")
    print(f"\n[paper_portfolio] Fetching unadjusted KRX prices & dividends for {len(all_tickers)} model tickers (2026-01-01 ~ {end_fetch})...")
    close_df, div_df = fetch_raw_close_and_dividends(all_tickers, start="2026-01-01", end=end_fetch)
    close_df.to_csv(SIM_DIR / "model_etf_unadj_close.csv", encoding="utf-8-sig")
    div_df.to_csv(SIM_DIR / "model_etf_dividends.csv", encoding="utf-8-sig")

    # 3. Mode: 2026 Full-Year Dress Rehearsal (2026-01-01 ~ 2026-12-31)
    if mode in ("all", "dress-rehearsal"):
        print("\n=== [Dress Rehearsal] 2026-01 ~ 2026-12 Real-Market Integer-Share Replay ===")
        rehearsal_summaries = []
        rehearsal_daily = []
        rehearsal_trades = []
        rehearsal_holdings = []
        for mid, mcfg in strategy["models"].items():
            d_df, t_df, h_df, summ = run_model_paper_simulation(
                mid, mcfg, strategy, close_df, div_df, start_date="2026-01-01", end_date="2026-12-31"
            )
            rehearsal_summaries.append(summ)
            rehearsal_daily.append(d_df.reset_index())
            rehearsal_trades.append(t_df)
            rehearsal_holdings.append(h_df)

        sum_df = pd.DataFrame(rehearsal_summaries)
        pd.concat(rehearsal_daily, ignore_index=True).to_csv(SIM_DIR / "rehearsal_2026_daily_nav.csv", index=False, encoding="utf-8-sig")
        pd.concat(rehearsal_trades, ignore_index=True).to_csv(SIM_DIR / "rehearsal_2026_trades.csv", index=False, encoding="utf-8-sig")
        pd.concat(rehearsal_holdings, ignore_index=True).to_csv(SIM_DIR / "rehearsal_2026_holdings.csv", index=False, encoding="utf-8-sig")
        sum_df.to_csv(SIM_DIR / "rehearsal_2026_summary.csv", index=False, encoding="utf-8-sig")
        print(sum_df[["model_id", "total_deposited_krw", "final_value_krw", "simple_return_pct", "xirr_pct", "twr_total_return_pct", "twr_mdd_pct", "twr_sharpe", "cum_net_div_krw", "max_irp_risky_pct", "rebalance_trades"]].to_string(index=False))

    # 4. Mode: 2027-01+ Live Forward Tracker
    if mode in ("all", "live"):
        live_2027_px = close_df.loc["2027-01-01":]
        if len(live_2027_px) == 0:
            status_payload = {
                "strategy_version": strategy["strategy_version"],
                "status": "READY_FOR_2027_01_LAUNCH",
                "checked_at": datetime.now().isoformat(),
                "latest_market_date": close_df.index.max().strftime("%Y-%m-%d") if len(close_df) else None,
                "message": "2027년 1월 첫 거래일 개장 전입니다. 2027-01 개장 이후 `python -m src.paper_portfolio --mode live`를 실행하면 실제 체결·수익률 원장이 자동 누적됩니다.",
            }
            (SIM_DIR / "live_2027_status.json").write_text(
                json.dumps(status_payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"\n[paper_portfolio] Live 2027+ status: READY_FOR_2027_01_LAUNCH (latest market date: {status_payload['latest_market_date']})")
        else:
            print(f"\n=== [Live 2027+ Forward Paper Portfolio] ({live_2027_px.index.min().date()} ~ {live_2027_px.index.max().date()}) ===")
            live_summaries, live_daily, live_trades, live_holdings = [], [], [], []
            for mid, mcfg in strategy["models"].items():
                d_df, t_df, h_df, summ = run_model_paper_simulation(
                    mid, mcfg, strategy, close_df, div_df, start_date="2027-01-01", end_date=None
                )
                live_summaries.append(summ)
                live_daily.append(d_df.reset_index())
                live_trades.append(t_df)
                live_holdings.append(h_df)
            pd.DataFrame(live_summaries).to_csv(SIM_DIR / "live_2027_summary.csv", index=False, encoding="utf-8-sig")
            pd.concat(live_daily, ignore_index=True).to_csv(SIM_DIR / "live_2027_daily_nav.csv", index=False, encoding="utf-8-sig")
            pd.concat(live_trades, ignore_index=True).to_csv(SIM_DIR / "live_2027_trades.csv", index=False, encoding="utf-8-sig")
            pd.concat(live_holdings, ignore_index=True).to_csv(SIM_DIR / "live_2027_holdings.csv", index=False, encoding="utf-8-sig")
            (SIM_DIR / "live_2027_status.json").write_text(
                json.dumps(
                    {
                        "strategy_version": strategy["strategy_version"],
                        "status": "ACTIVE",
                        "checked_at": datetime.now().isoformat(),
                        "latest_market_date": live_2027_px.index.max().strftime("%Y-%m-%d"),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DA-lab Virtual Paper-Trading Engine (2027-01+)")
    parser.add_argument("--mode", choices=["all", "live", "dress-rehearsal"], default="all")
    args = parser.parse_args()
    run_simulation_suite(mode=args.mode)
