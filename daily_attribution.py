import html
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# 视觉语义常量（与主程序静奢极简规范严格一致）
# ==========================================
C_INK = "#141413"
C_SUB = "#57554F"
C_MUTED = "#8A877E"
C_BORDER_STRONG = "#D8D4C8"

C_EXP_LONG = "#1B365D"
C_EXP_LONG_FILL = "rgba(27, 54, 93, 0.78)"
C_EXP_SHORT = "#5B6E82"
C_EXP_SHORT_FILL = "rgba(91, 110, 130, 0.72)"
C_EXP_CASH = "#C8C3B6"

C_POS = "#B83A2D"
C_POS_FILL = "rgba(184, 58, 45, 0.76)"
C_NEG = "#1E6B52"
C_NEG_FILL = "rgba(30, 107, 82, 0.76)"
C_FLAT = "#8A877E"

_WEEKDAY_CN = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def h_esc(val) -> str:
    return html.escape(str(val if val is not None else ""), quote=True)


def get_market_meta(ticker: str) -> dict:
    t = str(ticker or "").upper().strip()
    if t == "CASH":
        return {"market": "CASH", "market_cn": "现金", "ccy": "USD", "sym": "$", "b_cls": "sx-b-cash"}
    if t.endswith(".HK"):
        return {"market": "HK", "market_cn": "港股", "ccy": "HKD", "sym": "HK$", "b_cls": "sx-b-hk"}
    if t.endswith((".SS", ".SZ", ".BJ")):
        return {"market": "CN", "market_cn": "A股", "ccy": "CNY", "sym": "¥", "b_cls": "sx-b-cn"}
    return {"market": "US", "market_cn": "美股", "ccy": "USD", "sym": "$", "b_cls": "sx-b-us"}


def fmt_money(v, digits=0, sym="$"):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(x):
        return "—"
    if abs(x) < 0.5 * (10 ** (-digits)):
        x = 0.0
    sign = "-" if x < 0 else ""
    return f"{sign}{sym}{abs(x):,.{digits}f}"


def fmt_signed_money(v, digits=0, sym="$"):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(x):
        return "—"
    if abs(x) < 0.5 * (10 ** (-digits)):
        return f"{sym}{0:,.{digits}f}"
    sign = "+" if x > 0 else "-"
    return f"{sign}{sym}{abs(x):,.{digits}f}"


def fmt_shares(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(x):
        return "—"
    if abs(x - round(x)) < 1e-3:
        return f"{x:,.0f}"
    return f"{x:,.2f}"


def fmt_pct(v, digits=1, signed=True):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(x):
        return "—"
    if abs(x) < 0.5 * (10 ** (-digits)):
        x = 0.0
    return f"{x:+,.{digits}f}%" if signed else f"{x:,.{digits}f}%"


def color_for_pnl(v):
    if v is None or pd.isna(v):
        return C_FLAT
    if v > 1e-9:
        return C_POS
    if v < -1e-9:
        return C_NEG
    return C_FLAT


def pill_cls_for_pnl(v):
    if v is None or pd.isna(v):
        return "sx-pill-flat"
    if v > 1e-9:
        return "sx-pill-pos"
    if v < -1e-9:
        return "sx-pill-neg"
    return "sx-pill-flat"


def _is_closing_dust(prev_sh: float, raw_new_sh: float, px_usd: float) -> bool:
    if abs(raw_new_sh) <= 1e-6:
        return True
    if abs(prev_sh) <= 1e-6:
        return False
    return (abs(raw_new_sh) < 0.5) and (abs(raw_new_sh) * max(px_usd, 0.0) < 100.0)


def fmt_weekday_cn(dt) -> str:
    try:
        return _WEEKDAY_CN[dt.weekday()]
    except Exception:
        return ""


# ==========================================
# 1. 建仓成本 (VWAP) 与区间盈亏归因引擎
# ==========================================
def calculate_vwap_cost_basis(df_tx_enriched: pd.DataFrame, as_of_date=None):
    if df_tx_enriched is None or df_tx_enriched.empty:
        return {}
    end_ts = pd.to_datetime(as_of_date).normalize() if as_of_date is not None else df_tx_enriched["Date_Norm"].max()
    sub = df_tx_enriched[(df_tx_enriched["Date_Norm"] <= end_ts) & (df_tx_enriched["Ticker"] != "CASH")].copy()
    if sub.empty:
        return {}

    result = {}
    for ticker, grp in sub.groupby("Ticker", sort=False):
        net_shares = 0.0
        open_cost_local = 0.0
        open_cost_usd = 0.0

        for _, row in grp.iterrows():
            s = float(row["Shares"])
            p_loc = float(row["Price"])
            fx_m = float(row.get("FX_To_USD", 1.0))
            p_usd = p_loc * fx_m
            prev_net = net_shares
            raw_new_net = prev_net + s
            new_net = 0.0 if _is_closing_dust(prev_net, raw_new_net, p_usd) else raw_new_net

            if abs(prev_net) <= 1e-6:
                net_shares = new_net
                open_cost_local = abs(new_net) * p_loc
                open_cost_usd = abs(new_net) * p_usd
            elif abs(new_net) <= 1e-6:
                net_shares = 0.0
                open_cost_local = 0.0
                open_cost_usd = 0.0
            elif (prev_net > 0) == (new_net > 0):
                if abs(new_net) > abs(prev_net):
                    open_cost_local += abs(s) * p_loc
                    open_cost_usd += abs(s) * p_usd
                else:
                    scale = abs(new_net) / abs(prev_net)
                    open_cost_local *= scale
                    open_cost_usd *= scale
                net_shares = new_net
            else:
                rem = abs(new_net)
                open_cost_local = rem * p_loc
                open_cost_usd = rem * p_usd
                net_shares = new_net

        if abs(net_shares) > 1e-6:
            result[ticker] = {
                "vwap_local": open_cost_local / abs(net_shares),
                "vwap_usd": open_cost_usd / abs(net_shares),
                "direction": "多头" if net_shares > 0 else "空头",
                "net_shares": net_shares,
            }
    return result


def calculate_period_attribution(df_tx_enriched, daily_snapshots, start_date, end_date):
    valid_dates = sorted(daily_snapshots.keys())
    if not valid_dates:
        return pd.DataFrame(), None, None, 0.0, 0.0

    first_date = valid_dates[0]
    start_ts = pd.to_datetime(start_date).normalize()
    end_ts = pd.to_datetime(end_date).normalize()

    elig_end = [d for d in valid_dates if d <= end_ts]
    actual_end = elig_end[-1] if elig_end else valid_dates[-1]

    elig_start = [d for d in valid_dates if d <= start_ts]
    actual_start = elig_start[-1] if elig_start else first_date
    if actual_start > actual_end:
        actual_start = actual_end

    snap_end = daily_snapshots[actual_end]
    is_inception = actual_start <= first_date

    if is_inception:
        pos_usd_start = {}
        holdings_start = {}
        tx_mask = (df_tx_enriched["Date_Norm"] >= first_date) & (df_tx_enriched["Date_Norm"] <= actual_end)
        period_tx = df_tx_enriched.loc[tx_mask]
        cash_flows = period_tx[period_tx["Ticker"] == "CASH"]["Notional_USD"].sum() if not period_tx.empty else 0.0
        base_capital = cash_flows if abs(cash_flows) > 1e-6 else max(abs(snap_end["total_assets"]), 1.0)
        portfolio_period_pnl = snap_end["total_assets"] - cash_flows
        period_twr = snap_end["unit_nav"] / 1.0 - 1.0
    else:
        snap_start = daily_snapshots[actual_start]
        pos_usd_start = snap_start["pos_usd"]
        holdings_start = snap_start["holdings"]
        tx_mask = (df_tx_enriched["Date_Norm"] > actual_start) & (df_tx_enriched["Date_Norm"] <= actual_end)
        period_tx = df_tx_enriched.loc[tx_mask]
        cash_flows = period_tx[period_tx["Ticker"] == "CASH"]["Notional_USD"].sum() if not period_tx.empty else 0.0
        base_capital = snap_start["total_assets"] if abs(snap_start["total_assets"]) > 1e-6 else 1.0
        portfolio_period_pnl = (snap_end["total_assets"] - snap_start["total_assets"]) - cash_flows
        u0 = snap_start["unit_nav"] if snap_start["unit_nav"] > 0 else 1.0
        period_twr = snap_end["unit_nav"] / u0 - 1.0

    stock_tx = period_tx[period_tx["Ticker"] != "CASH"] if not period_tx.empty else pd.DataFrame()
    all_tickers = (
        set(holdings_start.keys())
        | set(snap_end["holdings"].keys())
        | (set(stock_tx["Ticker"].unique()) if not stock_tx.empty else set())
    )
    all_tickers.discard("CASH")

    rows = []
    for t in sorted(all_tickers):
        meta = get_market_meta(t)
        val_s = float(pos_usd_start.get(t, 0.0))
        val_e = float(snap_end["pos_usd"].get(t, 0.0))
        qty_e = float(snap_end["holdings"].get(t, 0.0))
        px_loc_e = float(snap_end["pos_local_px"].get(t, 0.0))

        cost_buy_usd = 0.0
        proceeds_sell_usd = 0.0
        add_capital_usd = 0.0
        if not stock_tx.empty:
            t_sub = stock_tx[stock_tx["Ticker"] == t]
            if not t_sub.empty:
                buys = t_sub[t_sub["Action"] == "BUY"]
                sells = t_sub[t_sub["Action"] == "SELL"]
                cost_buy_usd = float(buys["Notional_USD"].abs().sum())
                proceeds_sell_usd = float(sells["Notional_USD"].abs().sum())
                for _, r_sub in t_sub.iterrows():
                    eff_s = str(r_sub.get("Effect", "") or "")
                    if eff_s in ("建仓做多", "加仓多头", "建仓做空", "加仓空头"):
                        add_capital_usd += abs(float(r_sub["Notional_USD"]))
                    elif eff_s in ("反手做多", "反手做空"):
                        ps_s = r_sub.get("PostShares", np.nan)
                        if not pd.isna(ps_s):
                            add_capital_usd += (
                                abs(float(ps_s))
                                * float(r_sub["Price"])
                                * float(r_sub.get("FX_To_USD", 1.0))
                            )

        net_invest_usd = cost_buy_usd - proceeds_sell_usd
        pnl_usd = (val_e - val_s) - net_invest_usd
        capital_used = abs(val_s) + add_capital_usd
        if capital_used < 1e-6:
            capital_used = max(cost_buy_usd, proceeds_sell_usd)
        roi_pct = (pnl_usd / capital_used * 100.0) if capital_used > 1e-6 else 0.0
        contrib_pct = (pnl_usd / base_capital * 100.0) if abs(base_capital) > 1e-6 else 0.0

        is_dust = (abs(qty_e) < 0.5) and (abs(val_e) < 100.0)
        if not is_dust and qty_e > 1e-6:
            status = "多头"
        elif not is_dust and qty_e < -1e-6:
            status = "空头"
        else:
            status = "已平仓"
            qty_e = 0.0
            val_e = 0.0

        rows.append({
            "代码": t,
            "市场": meta["market_cn"],
            "市场码": meta["market"],
            "币种": meta["ccy"],
            "币种符号": meta["sym"],
            "总盈亏": pnl_usd,
            "贡献%": contrib_pct,
            "资本收益率%": roi_pct,
            "当前持仓": qty_e,
            "现价原币": px_loc_e,
            "当前市值": val_e,
            "类型": status,
            "价格来源": "昨收/成交价" if (t in snap_end["stale_tickers"]) else "行情",
        })

    df_perf = pd.DataFrame(rows)
    if not df_perf.empty:
        df_perf = df_perf.sort_values("总盈亏", ascending=False).reset_index(drop=True)
    return df_perf, snap_end, actual_end, portfolio_period_pnl, period_twr


# ==========================================
# 2. 每日净值变动精算拆解引擎（TWR 份额法 100% 闭合）
# ==========================================
def get_active_valuation_dates(df_tx_enriched, daily_snapshots) -> list:
    valid_dates = sorted(daily_snapshots.keys())
    if not valid_dates:
        return []
    tx_dates = set()
    if df_tx_enriched is not None and not df_tx_enriched.empty:
        for _, r_tx in df_tx_enriched.iterrows():
            d_n = r_tx.get("Date_Norm") if hasattr(r_tx, "get") else r_tx["Date_Norm"]
            if d_n is not None and not pd.isna(d_n):
                tx_dates.add(d_n)
    active = [d for d in valid_dates if (d.weekday() < 5) or (d in tx_dates)]
    return active if active else valid_dates


def _compute_day_step_attribution(actual_date, prev_date, snap_end: dict, snap_prev, day_tx_rows: list) -> dict:
    is_inception = (prev_date is None) or (snap_prev is None)
    if is_inception:
        pos_usd_prev = {}
        holdings_prev = {}
        pos_px_prev = {}
        mkt_px_prev = {}
        fx_prev = dict(snap_end.get("fx_to_usd", {"USD": 1.0}))
        assets_prev = 0.0
        u_prev = 1.0
    else:
        pos_usd_prev = snap_prev.get("pos_usd", {})
        holdings_prev = snap_prev.get("holdings", {})
        pos_px_prev = snap_prev.get("pos_local_px", {})
        mkt_px_prev = snap_prev.get("mkt_px_local", pos_px_prev)
        fx_prev = snap_prev.get("fx_to_usd", {"USD": 1.0})
        assets_prev = float(snap_prev.get("total_assets", 0.0))
        u_prev_raw = float(snap_prev.get("unit_nav", 1.0))
        u_prev = u_prev_raw if u_prev_raw > 0 else 1.0

    deposits_usd = 0.0
    withdrawals_usd = 0.0
    stock_tx_by_tkr = {}
    n_stock_trades = 0
    for r in day_tx_rows:
        t_r = str(r.get("Ticker", "") if hasattr(r, "get") else r["Ticker"])
        a_r = str((r.get("Action", "") if hasattr(r, "get") else r["Action"]) or "").upper().strip()
        if t_r == "CASH" or a_r in ("DEPOSIT", "WITHDRAW"):
            cf = float((r.get("Notional_USD", 0.0) if hasattr(r, "get") else r["Notional_USD"]) or 0.0)
            if cf >= 0:
                deposits_usd += cf
            else:
                withdrawals_usd += cf
        else:
            stock_tx_by_tkr.setdefault(t_r, []).append(r)
            n_stock_trades += 1

    net_cash_flow_usd = deposits_usd + withdrawals_usd
    assets_end = float(snap_end.get("total_assets", 0.0))
    u_end_raw = float(snap_end.get("unit_nav", u_prev))
    u_end = u_end_raw if u_end_raw > 0 else u_prev
    day_pnl_usd = (assets_end - assets_prev) - net_cash_flow_usd
    day_twr_ret = (u_end / u_prev - 1.0) if u_prev > 0 else 0.0
    day_twr_pct = day_twr_ret * 100.0
    day_twr_bps = day_twr_pct * 100.0
    unit_nav_delta = u_end - u_prev

    pre_w_units = float(snap_end.get("pre_withdraw_units", 0.0) or 0.0)
    base_capital_usd = assets_prev + deposits_usd
    if abs(base_capital_usd) <= 1e-6:
        if pre_w_units > 1e-9 and u_prev > 0:
            base_capital_usd = pre_w_units * u_prev
        else:
            base_capital_usd = max(abs(assets_end), 1.0)

    pos_px_end = snap_end.get("pos_local_px", {})
    mkt_px_end = snap_end.get("mkt_px_local", pos_px_end)
    spy_p0 = mkt_px_prev.get("SPY")
    spy_p1 = mkt_px_end.get("SPY")
    spy_ret_pct = None
    excess_pp = None
    if (
        not is_inception
        and spy_p0 is not None
        and spy_p1 is not None
        and not pd.isna(spy_p0)
        and not pd.isna(spy_p1)
        and float(spy_p0) > 0
        and float(spy_p1) > 0
    ):
        spy_ret_pct = (float(spy_p1) / float(spy_p0) - 1.0) * 100.0
        excess_pp = day_twr_pct - spy_ret_pct

    pos_usd_end = snap_end.get("pos_usd", {})
    holdings_end = snap_end.get("holdings", {})
    fx_end = snap_end.get("fx_to_usd", {"USD": 1.0})
    stale_end = snap_end.get("stale_tickers", set())

    all_tickers = sorted(
        (set(holdings_prev.keys()) | set(holdings_end.keys()) | set(stock_tx_by_tkr.keys())) - {"CASH"}
    )

    ticker_rows = []
    for t in all_tickers:
        q0 = float(holdings_prev.get(t, 0.0))
        q1 = float(holdings_end.get(t, 0.0))
        t_trades = stock_tx_by_tkr.get(t, [])
        if abs(q0) <= 1e-6 and abs(q1) <= 1e-6 and not t_trades:
            continue

        meta = get_market_meta(t)
        ccy = meta["ccy"]
        f0 = float(fx_prev.get(ccy, 1.0) or 1.0)
        f1 = float(fx_end.get(ccy, f0) or f0)
        v0 = float(pos_usd_prev.get(t, 0.0))
        v1 = float(pos_usd_end.get(t, 0.0))
        p0_mkt = float(pos_px_prev.get(t, mkt_px_prev.get(t, 0.0)) or 0.0)
        p1_mkt = float(pos_px_end.get(t, mkt_px_end.get(t, 0.0)) or 0.0)

        buy_cost_usd, sell_proc_usd = 0.0, 0.0
        buy_sh, buy_loc, sell_sh, sell_loc = 0.0, 0.0, 0.0, 0.0
        trade_vs_close_usd = 0.0
        for tr in t_trades:
            act_t = str((tr.get("Action", "") if hasattr(tr, "get") else tr["Action"]) or "").upper().strip()
            raw_sh = float((tr.get("Shares", 0.0) if hasattr(tr, "get") else tr["Shares"]) or 0.0)
            is_sell_tr = (act_t == "SELL") or (act_t != "BUY" and raw_sh < 0)
            sh_abs = abs(raw_sh)
            sh_signed = -sh_abs if is_sell_tr else sh_abs
            px_tr = float((tr.get("Price", 0.0) if hasattr(tr, "get") else tr["Price"]) or 0.0)
            fx_tr_raw = tr.get("FX_To_USD", f1) if hasattr(tr, "get") else tr["FX_To_USD"]
            fx_tr = float(fx_tr_raw if (fx_tr_raw is not None and not pd.isna(fx_tr_raw) and float(fx_tr_raw) > 0) else f1)
            notional_raw = tr.get("Notional_USD", None) if hasattr(tr, "get") else tr["Notional_USD"]
            notional_u = abs(float(notional_raw)) if (notional_raw is not None and not pd.isna(notional_raw)) else (sh_abs * px_tr * fx_tr)
            if is_sell_tr:
                sell_proc_usd += notional_u
                sell_sh += sh_abs
                sell_loc += sh_abs * px_tr
            else:
                buy_cost_usd += notional_u
                buy_sh += sh_abs
                buy_loc += sh_abs * px_tr
            if p1_mkt > 0:
                trade_vs_close_usd += sh_signed * (p1_mkt - px_tr) * fx_tr

        net_invest_usd = buy_cost_usd - sell_proc_usd
        pnl_usd = (v1 - v0) - net_invest_usd
        fx_pnl_usd = (q0 * p0_mkt * (f1 - f0)) if (abs(q0) > 1e-6 and p0_mkt > 0 and ccy != "USD") else 0.0
        trade_pnl_usd = trade_vs_close_usd if t_trades else 0.0
        price_pnl_usd = pnl_usd - trade_pnl_usd - fx_pnl_usd

        has_q0 = abs(q0) > 1e-6
        has_q1 = abs(q1) > 1e-6
        buy_vwap = (buy_loc / buy_sh) if buy_sh > 1e-6 else 0.0
        sell_vwap = (sell_loc / sell_sh) if sell_sh > 1e-6 else 0.0

        if (not has_q0) and has_q1:
            book_side = "多头" if q1 > 0 else "空头"
            role_lbl = "当日建多" if q1 > 0 else "当日建空"
            entry_vwap = buy_vwap if q1 > 0 else sell_vwap
            ref_p0 = entry_vwap if entry_vwap > 0 else p0_mkt
            ref_p1 = p1_mkt
            p0_tag, p1_tag = "建 ", ""
        elif has_q0 and (not has_q1):
            book_side = "多头" if q0 > 0 else "空头"
            role_lbl = "当日平多" if q0 > 0 else "当日平空"
            exit_vwap = sell_vwap if q0 > 0 else buy_vwap
            ref_p0 = p0_mkt
            ref_p1 = exit_vwap if exit_vwap > 0 else p1_mkt
            p0_tag, p1_tag = "", "平 "
        elif (not has_q0) and (not has_q1):
            first_act = str((t_trades[0].get("Action", "BUY") if hasattr(t_trades[0], "get") else t_trades[0]["Action"]) or "BUY").upper()
            book_side = "多头" if first_act == "BUY" else "空头"
            role_lbl = "日内回转"
            ref_p0 = buy_vwap if first_act == "BUY" else sell_vwap
            ref_p1 = sell_vwap if first_act == "BUY" else buy_vwap
            p0_tag = "买 " if first_act == "BUY" else "空 "
            p1_tag = "卖 " if first_act == "BUY" else "平 "
        elif (q0 > 0) != (q1 > 0):
            book_side = "多头" if q1 > 0 else "空头"
            role_lbl = "反手做多" if q1 > 0 else "反手做空"
            ref_p0, ref_p1 = p0_mkt, p1_mkt
            p0_tag, p1_tag = "", ""
        else:
            book_side = "多头" if q1 > 0 else "空头"
            if not t_trades:
                role_lbl = "多头" if q1 > 0 else "空头"
            elif abs(q1 - q0) <= 1e-6:
                role_lbl = "日内做T"
            elif abs(q1) > abs(q0):
                role_lbl = "当日加多" if q1 > 0 else "当日加空"
            else:
                role_lbl = "当日减多" if q1 > 0 else "当日减空"
            ref_p0, ref_p1 = p0_mkt, p1_mkt
            p0_tag, p1_tag = "", ""

        px_chg_pct = ((ref_p1 / ref_p0 - 1.0) * 100.0) if (ref_p0 > 0 and ref_p1 > 0) else 0.0
        w0_pct = (v0 / base_capital_usd * 100.0) if abs(base_capital_usd) > 1e-6 else 0.0
        w1_pct = (v1 / assets_end * 100.0) if abs(assets_end) > 1e-6 else 0.0
        raw_c = (pnl_usd / base_capital_usd * 100.0) if abs(base_capital_usd) > 1e-6 else 0.0

        ticker_rows.append({
            "代码": t,
            "市场": meta["market_cn"],
            "市场码": meta["market"],
            "币种": ccy,
            "币种符号": meta["sym"],
            "账本方向": book_side,
            "状态标签": role_lbl,
            "当日有交易": bool(t_trades),
            "期初持仓": 0.0 if not has_q0 else q0,
            "期末持仓": 0.0 if not has_q1 else q1,
            "参考前价": ref_p0,
            "参考现价": ref_p1,
            "前价标签": p0_tag,
            "现价标签": p1_tag,
            "单票变动%": px_chg_pct,
            "期初权重%": w0_pct,
            "期末权重%": w1_pct,
            "持仓涨跌_USD": price_pnl_usd,
            "日内交易_USD": trade_pnl_usd,
            "汇率变动_USD": fx_pnl_usd,
            "当日盈亏_USD": pnl_usd,
            "_raw_contrib": raw_c,
            "价格来源": "昨收/成交价" if (t in stale_end and has_q1) else "行情",
        })

    raw_sum_c = sum(r["_raw_contrib"] for r in ticker_rows)
    if ticker_rows and abs(day_pnl_usd) > 1e-6 and abs(raw_sum_c - day_twr_pct) > 1e-7:
        c_per_usd = day_twr_pct / day_pnl_usd
    else:
        c_per_usd = (100.0 / base_capital_usd) if abs(base_capital_usd) > 1e-6 else 0.0

    long_pnl_usd, short_pnl_usd = 0.0, 0.0
    long_contrib_pct, short_contrib_pct = 0.0, 0.0
    tot_price_pnl, tot_trade_pnl, tot_fx_pnl = 0.0, 0.0, 0.0

    for r in ticker_rows:
        c_pct = r["当日盈亏_USD"] * c_per_usd
        r["净值贡献%"] = c_pct
        r["净值贡献_bps"] = c_pct * 100.0
        r["Δ单位净值"] = (c_pct / 100.0) * u_prev
        r["持仓涨跌_贡献%"] = r["持仓涨跌_USD"] * c_per_usd
        r["日内交易_贡献%"] = r["日内交易_USD"] * c_per_usd
        r["汇率变动_贡献%"] = r["汇率变动_USD"] * c_per_usd
        r.pop("_raw_contrib", None)

        tot_price_pnl += r["持仓涨跌_USD"]
        tot_trade_pnl += r["日内交易_USD"]
        tot_fx_pnl += r["汇率变动_USD"]
        if r["账本方向"] == "多头":
            long_pnl_usd += r["当日盈亏_USD"]
            long_contrib_pct += c_pct
        else:
            short_pnl_usd += r["当日盈亏_USD"]
            short_contrib_pct += c_pct

    ticker_rows.sort(key=lambda r: (r["净值贡献%"], r["当日盈亏_USD"]), reverse=True)
    top_up = [
        (r["代码"], r["净值贡献%"], r["当日盈亏_USD"])
        for r in ticker_rows
        if (r["净值贡献%"] > 0.004 or r["当日盈亏_USD"] > 5.0)
    ][:3]
    top_down = [
        (r["代码"], r["净值贡献%"], r["当日盈亏_USD"])
        for r in reversed(ticker_rows)
        if (r["净值贡献%"] < -0.004 or r["当日盈亏_USD"] < -5.0)
    ][:3]

    return {
        "date": actual_date,
        "date_str": actual_date.strftime("%Y-%m-%d"),
        "weekday": fmt_weekday_cn(actual_date),
        "prev_date": prev_date,
        "prev_date_str": prev_date.strftime("%Y-%m-%d") if prev_date is not None else "",
        "is_inception": is_inception,
        "has_equity": bool(ticker_rows),
        "unit_nav_prev": u_prev,
        "unit_nav_end": u_end,
        "unit_nav_delta": unit_nav_delta,
        "day_twr_ret": day_twr_ret,
        "day_twr_pct": day_twr_pct,
        "day_twr_bps": day_twr_bps,
        "spy_ret_pct": spy_ret_pct,
        "excess_pp": excess_pp,
        "total_assets_prev": assets_prev,
        "total_assets_end": assets_end,
        "base_capital_usd": base_capital_usd,
        "deposits_usd": deposits_usd,
        "withdrawals_usd": withdrawals_usd,
        "net_cash_flow_usd": net_cash_flow_usd,
        "day_pnl_usd": day_pnl_usd,
        "long_pnl_usd": long_pnl_usd,
        "long_contrib_pct": long_contrib_pct,
        "short_pnl_usd": short_pnl_usd,
        "short_contrib_pct": short_contrib_pct,
        "price_pnl_usd": tot_price_pnl,
        "price_contrib_pct": tot_price_pnl * c_per_usd,
        "trade_pnl_usd": tot_trade_pnl,
        "trade_contrib_pct": tot_trade_pnl * c_per_usd,
        "fx_pnl_usd": tot_fx_pnl,
        "fx_contrib_pct": tot_fx_pnl * c_per_usd,
        "n_trades": n_stock_trades,
        "tickers": ticker_rows,
        "top_up": top_up,
        "top_down": top_down,
    }


def build_all_daily_attributions(df_tx_enriched, daily_snapshots):
    active_dates = get_active_valuation_dates(df_tx_enriched, daily_snapshots)
    if not active_dates:
        return [], {}

    tx_list = []
    if df_tx_enriched is not None and not df_tx_enriched.empty:
        for _, r_tx in df_tx_enriched.iterrows():
            d_n = r_tx.get("Date_Norm") if hasattr(r_tx, "get") else r_tx["Date_Norm"]
            if d_n is not None and not pd.isna(d_n):
                tx_list.append((d_n, r_tx))
    tx_list.sort(key=lambda x: x[0])

    tx_idx = 0
    n_tx_all = len(tx_list)
    by_date = {}
    for i, d_cur in enumerate(active_dates):
        d_prev = None if i == 0 else active_dates[i - 1]
        bucket = []
        while tx_idx < n_tx_all and tx_list[tx_idx][0] <= d_cur:
            if d_prev is None or tx_list[tx_idx][0] > d_prev:
                bucket.append(tx_list[tx_idx][1])
            tx_idx += 1
        snap_cur = daily_snapshots[d_cur]
        snap_prv = None if d_prev is None else daily_snapshots[d_prev]
        by_date[d_cur] = _compute_day_step_attribution(d_cur, d_prev, snap_cur, snap_prv, bucket)
    return active_dates, by_date


def calculate_single_day_attribution(df_tx_enriched, daily_snapshots, target_date, active_dates=None, daily_attr_map=None) -> dict:
    if active_dates is None or daily_attr_map is None:
        active_dates, daily_attr_map = build_all_daily_attributions(df_tx_enriched, daily_snapshots)
    if not active_dates:
        return {}
    t_raw = pd.to_datetime(target_date)
    t_ts = t_raw.normalize() if hasattr(t_raw, "normalize") else datetime(t_raw.year, t_raw.month, t_raw.day)
    elig = [d for d in active_dates if d <= t_ts]
    actual_d = elig[-1] if elig else active_dates[0]
    return daily_attr_map.get(actual_d, {})


def filter_daily_timeline(active_dates: list, daily_attr_map: dict, start_date, end_date) -> list:
    if not active_dates or not daily_attr_map:
        return []
    s_raw = pd.to_datetime(start_date)
    e_raw = pd.to_datetime(end_date)
    s_ts = s_raw.normalize() if hasattr(s_raw, "normalize") else datetime(s_raw.year, s_raw.month, s_raw.day)
    e_ts = e_raw.normalize() if hasattr(e_raw, "normalize") else datetime(e_raw.year, e_raw.month, e_raw.day)
    if s_ts > e_ts:
        s_ts = e_ts

    first_d = active_dates[0]
    elig_end = [d for d in active_dates if d <= e_ts]
    actual_end = elig_end[-1] if elig_end else active_dates[-1]

    if s_ts <= first_d:
        chosen = [d for d in active_dates if d <= actual_end]
    else:
        elig_start = [d for d in active_dates if d <= s_ts]
        actual_start = elig_start[-1] if elig_start else first_d
        if actual_start >= actual_end:
            chosen = [actual_end]
        else:
            chosen = [d for d in active_dates if (d > actual_start and d <= actual_end)]
    return [daily_attr_map[d] for d in chosen if d in daily_attr_map]


# ==========================================
# 3. 每日归因高定原生 HTML 台账渲染器
# ==========================================
def render_daily_single_html_table(day_res: dict) -> str:
    if not day_res:
        return ""
    tickers = day_res.get("tickers", [])
    if not tickers:
        return ""
    max_abs_c = max(max((abs(float(r["净值贡献%"])) for r in tickers), default=0.2), 0.15)
    parts = [
        '<div class="sx-tbl-wrap sx-tbl-scroll"><table class="sx-tbl"><thead><tr>',
        '<th>证券标的</th><th>仓位状态</th><th class="num">持仓数量</th>',
        '<th class="num">价格变动 (原币)</th><th class="num">期初 → 期末权重</th>',
        '<th class="num">当日净盈亏 (USD)</th><th class="num">当日净值贡献</th>',
        '</tr></thead><tbody>',
    ]
    for r in tickers:
        tkr = str(r["代码"])
        meta = get_market_meta(tkr)
        b_mkt = f'<span class="sx-badge {meta["b_cls"]}">{h_esc(r["市场码"])}</span>'
        role = str(r.get("状态标签", r.get("账本方向", "多头")))
        if ("平" in role) or ("回转" in role):
            b_cls_r = "sx-b-cash"
        elif r.get("账本方向") == "多头":
            b_cls_r = "sx-b-long"
        else:
            b_cls_r = "sx-b-short"
        b_role = f'<span class="sx-badge {b_cls_r}">{h_esc(role)}</span>'

        q0 = float(r.get("期初持仓", 0.0))
        q1 = float(r.get("期末持仓", 0.0))
        if abs(q1 - q0) > 1e-6:
            q0_s = "0" if abs(q0) <= 1e-6 else fmt_shares(q0)
            q1_s = "0" if abs(q1) <= 1e-6 else fmt_shares(q1)
            sh_html = f'<span style="color:#8A877E;">{q0_s} →</span> <b>{q1_s}</b>'
        else:
            sh_html = "—" if abs(q1) <= 1e-6 else fmt_shares(q1)

        px_dec = 3 if r["市场码"] == "HK" else 2
        sym = h_esc(r["币种符号"])
        p0 = float(r.get("参考前价", 0.0))
        p1 = float(r.get("参考现价", 0.0))
        t0_tag = h_esc(r.get("前价标签", ""))
        t1_tag = h_esc(r.get("现价标签", ""))
        p0_s = f"{t0_tag}{sym}{p0:,.{px_dec}f}" if p0 > 0 else "—"
        p1_s = f"{t1_tag}{sym}{p1:,.{px_dec}f}" if p1 > 0 else "—"
        chg_p = float(r.get("单票变动%", 0.0))
        chg_s = f' <span style="color:#6E6B63;font-size:0.75rem;">({chg_p:+.2f}%)</span>' if (p0 > 0 and p1 > 0) else ""
        px_html = f'<span style="color:#8A877E;">{p0_s} →</span> <b>{p1_s}</b>{chg_s}'

        w0 = float(r.get("期初权重%", 0.0))
        w1 = float(r.get("期末权重%", 0.0))
        w_html = f'<span style="color:#8A877E;">{w0:+.1f}% →</span> {w1:+.1f}%'

        pnl_v = float(r.get("当日盈亏_USD", 0.0))
        c_v = float(r.get("净值贡献%", 0.0))
        bps_v = float(r.get("净值贡献_bps", c_v * 100.0))
        p_col = color_for_pnl(c_v if abs(c_v) > 1e-9 else pnl_v)
        bar_w = min(100.0, abs(c_v) / max_abs_c * 100.0)
        bar_c = C_POS if c_v >= 0 else C_NEG

        tip_parts = [f"持仓涨跌 {fmt_signed_money(r.get('持仓涨跌_USD', 0.0), 0)}"]
        if abs(float(r.get("日内交易_USD", 0.0))) >= 1.0:
            tip_parts.append(f"日内交易 {fmt_signed_money(r.get('日内交易_USD', 0.0), 0)}")
        if abs(float(r.get("汇率变动_USD", 0.0))) >= 1.0:
            tip_parts.append(f"汇率折算 {fmt_signed_money(r.get('汇率变动_USD', 0.0), 0)}")
        pnl_tip = h_esc(" | ".join(tip_parts))

        parts.append(
            f'<tr>'
            f'<td><span class="sx-tkr-cell"><span class="sx-tkr-code">{h_esc(tkr)}</span>{b_mkt}</span></td>'
            f'<td>{b_role}</td>'
            f'<td class="num" style="white-space:nowrap;">{sh_html}</td>'
            f'<td class="num" style="white-space:nowrap;">{px_html}</td>'
            f'<td class="num" style="white-space:nowrap;">{w_html}</td>'
            f'<td class="num" style="color:{color_for_pnl(pnl_v)};font-weight:600;" title="{pnl_tip}">{fmt_signed_money(pnl_v, 0)}</td>'
            f'<td class="num" style="white-space:nowrap;"><span class="sx-w-cell"><span style="color:{p_col};font-weight:600;">{fmt_pct(c_v, 2, signed=True)}</span>'
            f'<span style="color:#8A877E;font-size:0.73rem;">({bps_v:+.0f}bp)</span>'
            f'<span class="sx-w-track"><span class="sx-w-fill" style="width:{bar_w:.1f}%;background:{bar_c};display:block;"></span></span></span></td>'
            f'</tr>'
        )

    tot_pnl = float(day_res.get("day_pnl_usd", 0.0))
    tot_c = float(day_res.get("day_twr_pct", 0.0))
    tot_bps = float(day_res.get("day_twr_bps", tot_c * 100.0))
    tot_col = color_for_pnl(tot_c if abs(tot_c) > 1e-9 else tot_pnl)
    u0_f = float(day_res.get("unit_nav_prev", 1.0))
    u1_f = float(day_res.get("unit_nav_end", 1.0))
    du_f = float(day_res.get("unit_nav_delta", u1_f - u0_f))
    n_l = sum(1 for r in tickers if r.get("账本方向") == "多头")
    n_s = sum(1 for r in tickers if r.get("账本方向") == "空头")
    lc_tot = float(day_res.get("long_contrib_pct", 0.0))
    sc_tot = float(day_res.get("short_contrib_pct", 0.0))

    parts.append(
        f'</tbody><tfoot><tr>'
        f'<td>组合当日合计 ({len(tickers)} 只)</td>'
        f'<td><span style="color:#6E6B63;font-size:0.76rem;font-weight:500;">多 {n_l} / 空 {n_s}</span></td>'
        f'<td class="num" colspan="2"><span style="color:#6E6B63;font-weight:500;">单位净值 {u0_f:.4f} → <b style="color:#141413;">{u1_f:.4f}</b> ({du_f:+.4f})</span></td>'
        f'<td class="num" style="white-space:nowrap;"><span style="color:#6E6B63;font-weight:500;">多 {fmt_pct(lc_tot, 2, signed=True)} · 空 {fmt_pct(sc_tot, 2, signed=True)}</span></td>'
        f'<td class="num" style="color:{color_for_pnl(tot_pnl)};">{fmt_signed_money(tot_pnl, 0)}</td>'
        f'<td class="num" style="color:{tot_col};white-space:nowrap;">{fmt_pct(tot_c, 2, signed=True)} <span style="font-size:0.73rem;font-weight:500;color:#6E6B63;">({tot_bps:+.0f}bp)</span></td>'
        f'</tr></tfoot></table></div>'
    )
    return "".join(parts)


def render_daily_timeline_html_table(day_list: list) -> str:
    if not day_list:
        return ""
    max_abs_d = max(max((abs(float(d.get("day_twr_pct", 0.0))) for d in day_list), default=0.5), 0.25)
    parts = [
        '<div class="sx-tbl-wrap sx-tbl-scroll"><table class="sx-tbl"><thead><tr>',
        '<th>估值日期</th><th class="num">单位净值</th><th class="num">当日涨跌</th>',
        '<th class="num">当日净盈亏</th><th class="num">相对 SPY</th><th class="num">多 / 空拆解</th>',
        '<th>核心正向拉动</th><th>主要负向拖累</th>',
        '</tr></thead><tbody>',
    ]
    for d in day_list:
        tags_extra = []
        n_tr = int(d.get("n_trades", 0) or 0)
        if n_tr > 0:
            tags_extra.append(f'<span class="sx-badge sx-b-us" style="font-size:0.61rem;padding:0 5px;">调仓{n_tr}</span>')
        cf_v = float(d.get("net_cash_flow_usd", 0.0) or 0.0)
        if abs(cf_v) > 0.5:
            cf_lbl = "入金" if cf_v > 0 else "出金"
            tags_extra.append(f'<span class="sx-badge sx-b-cash" style="font-size:0.61rem;padding:0 5px;">{cf_lbl}</span>')
        extra_html = (" " + " ".join(tags_extra)) if tags_extra else ""
        dt_cell = (
            f'<span style="font-family:JetBrains Mono,Inter,monospace;font-size:0.78rem;color:#141413;font-weight:500;">{h_esc(d.get("date_str", ""))}</span>'
            f' <span style="color:#8A877E;font-size:0.73rem;">{h_esc(d.get("weekday", ""))}</span>{extra_html}'
        )

        u_s = f'{float(d.get("unit_nav_end", 1.0)):.4f}'
        twr_v = float(d.get("day_twr_pct", 0.0))
        pnl_v = float(d.get("day_pnl_usd", 0.0))
        t_col = color_for_pnl(twr_v)
        bar_w = min(100.0, abs(twr_v) / max_abs_d * 100.0)
        bar_c = C_POS if twr_v >= 0 else C_NEG
        twr_html = (
            f'<span class="sx-w-cell"><span style="color:{t_col};font-weight:600;">{fmt_pct(twr_v, 2, signed=True)}</span>'
            f'<span class="sx-w-track"><span class="sx-w-fill" style="width:{bar_w:.1f}%;background:{bar_c};display:block;"></span></span></span>'
        )
        pnl_html = f'<span style="color:{color_for_pnl(pnl_v)};font-weight:600;">{fmt_signed_money(pnl_v, 0)}</span>'

        xs = d.get("excess_pp")
        if xs is not None and not pd.isna(xs):
            xs_html = f'<span style="color:{color_for_pnl(xs)};">{float(xs):+.2f}pp</span>'
        else:
            xs_html = '<span style="color:#C2BEB4;">—</span>'

        if d.get("has_equity"):
            lc = float(d.get("long_contrib_pct", 0.0))
            sc = float(d.get("short_contrib_pct", 0.0))
            ls_html = (
                f'<span style="color:{color_for_pnl(lc)};">多{lc:+.2f}%</span>'
                f' <span style="color:#D8D4C8;">·</span> '
                f'<span style="color:{color_for_pnl(sc)};">空{sc:+.2f}%</span>'
            )
        else:
            ls_html = '<span style="color:#C2BEB4;">纯现金</span>'

        top_up = d.get("top_up", [])
        if top_up:
            up_chips = "".join(
                f'<span class="sx-drv-up" title="当日盈亏 {h_esc(fmt_signed_money(u_p, 0))}"><span class="sx-drv-code">{h_esc(u_t)}</span><span>{u_c:+.2f}%</span></span>'
                for u_t, u_c, u_p in top_up
            )
            up_html = f'<span class="sx-drv-wrap">{up_chips}</span>'
        else:
            up_html = '<span style="color:#C2BEB4;">—</span>'

        top_dn = d.get("top_down", [])
        if top_dn:
            dn_chips = "".join(
                f'<span class="sx-drv-dn" title="当日盈亏 {h_esc(fmt_signed_money(d_p, 0))}"><span class="sx-drv-code">{h_esc(d_t)}</span><span>{d_c:+.2f}%</span></span>'
                for d_t, d_c, d_p in top_dn
            )
            dn_html = f'<span class="sx-drv-wrap">{dn_chips}</span>'
        else:
            dn_html = '<span style="color:#C2BEB4;">—</span>'

        parts.append(
            f'<tr>'
            f'<td style="white-space:nowrap;">{dt_cell}</td>'
            f'<td class="num" style="font-family:JetBrains Mono,Inter,monospace;font-size:0.79rem;">{u_s}</td>'
            f'<td class="num" style="white-space:nowrap;">{twr_html}</td>'
            f'<td class="num" style="white-space:nowrap;">{pnl_html}</td>'
            f'<td class="num" style="white-space:nowrap;">{xs_html}</td>'
            f'<td class="num" style="white-space:nowrap;font-size:0.78rem;">{ls_html}</td>'
            f'<td>{up_html}</td>'
            f'<td>{dn_html}</td>'
            f'</tr>'
        )
    parts.append('</tbody></table></div>')
    return "".join(parts)


# ==========================================
# 4. 「每日净值拆解」工作区视图组件
# ==========================================
def render_daily_attribution_tab(
    active_val_dates: list,
    all_daily_attr_map: dict,
    filter_start_ts,
    filter_end_ts,
    ui_pills_fn,
    make_bar_marker_fn,
    calc_hbar_range_fn,
    apply_chart_style_fn,
):
    if not active_val_dates:
        st.info("暂无可拆解的每日净值记录。")
        return

    iso_to_dt = {d.strftime("%Y-%m-%d"): d for d in active_val_dates}
    iso_asc = [d.strftime("%Y-%m-%d") for d in active_val_dates]
    iso_desc = list(reversed(iso_asc))
    latest_iso_d = iso_asc[-1]

    def _sx_set_daily_iso(target_iso: str, latest_s: str):
        st.session_state["_sx_daily_pinned_iso"] = None if target_iso == latest_s else target_iso

    def _sx_on_daily_box_change(latest_s: str):
        picked = st.session_state.get("_sx_daily_sel_box")
        st.session_state["_sx_daily_pinned_iso"] = None if picked == latest_s else picked

    pinned_iso_d = st.session_state.get("_sx_daily_pinned_iso")
    if pinned_iso_d not in iso_to_dt:
        cur_iso_d = latest_iso_d
        st.session_state["_sx_daily_pinned_iso"] = None
    else:
        cur_iso_d = pinned_iso_d
    st.session_state["_sx_daily_sel_box"] = cur_iso_d
    cur_idx_d = iso_asc.index(cur_iso_d)

    day_res = all_daily_attr_map[iso_to_dt[cur_iso_d]]
    d_twr_p = float(day_res["day_twr_pct"])
    d_twr_bps = float(day_res["day_twr_bps"])
    d_pnl_u = float(day_res["day_pnl_usd"])
    d_u0 = float(day_res["unit_nav_prev"])
    d_u1 = float(day_res["unit_nav_end"])
    d_du = float(day_res["unit_nav_delta"])
    d_xs = day_res.get("excess_pp")
    d_spy = day_res.get("spy_ret_pct")
    d_lc = float(day_res["long_contrib_pct"])
    d_sc = float(day_res["short_contrib_pct"])
    d_lp = float(day_res["long_pnl_usd"])
    d_sp = float(day_res["short_pnl_usd"])
    d_tc = float(day_res["trade_contrib_pct"])
    d_fc = float(day_res["fx_contrib_pct"])

    prev_cmp_txt = "建账首日" if day_res["is_inception"] else f'对比 {h_esc(day_res["prev_date_str"])}'
    stat_parts_d = []
    if d_xs is not None and not pd.isna(d_xs):
        spy_tip = f' title="当日 SPY {float(d_spy):+.2f}%"' if (d_spy is not None and not pd.isna(d_spy)) else ""
        stat_parts_d.append(
            f'<span{spy_tip}>相对 SPY <b style="color:{color_for_pnl(d_xs)};">{float(d_xs):+.2f}pp</b></span>'
        )
    stat_parts_d.append(
        f'<span>多头 <b style="color:{color_for_pnl(d_lc)};">{d_lc:+.2f}%</b> ({fmt_signed_money(d_lp, 0)})</span>'
    )
    stat_parts_d.append(
        f'<span>空头 <b style="color:{color_for_pnl(d_sc)};">{d_sc:+.2f}%</b> ({fmt_signed_money(d_sp, 0)})</span>'
    )
    if abs(d_tc) >= 0.01:
        stat_parts_d.append(
            f'<span>日内交易 <b style="color:{color_for_pnl(d_tc)};">{d_tc:+.2f}%</b></span>'
        )
    if abs(d_fc) >= 0.01:
        stat_parts_d.append(
            f'<span>汇率折算 <b style="color:{color_for_pnl(d_fc)};">{d_fc:+.2f}%</b></span>'
        )
    if abs(float(day_res["net_cash_flow_usd"])) > 0.5:
        cf_d = float(day_res["net_cash_flow_usd"])
        cf_tag = "当日入金" if cf_d > 0 else "当日出金"
        stat_parts_d.append(f'<span>{cf_tag} <b>{fmt_money(abs(cf_d), 0)}</b></span>')
    stats_d_html = '<span class="sx-sep">|</span>'.join(stat_parts_d)

    with st.container(border=True):
        st.markdown(
            f'<div class="sx-card-hdr">'
            f'<div class="sx-card-hdr-left">'
            f'<span class="sx-card-title">单日净值变动拆解</span>'
            f'<span class="sx-inline-hero" style="color:{color_for_pnl(d_twr_p)};">{d_twr_p:+.2f}%</span>'
            f'<span class="sx-pill {pill_cls_for_pnl(d_pnl_u)}">{fmt_signed_money(d_pnl_u, 0)} · {d_twr_bps:+.0f}bp</span>'
            f'<span style="font-size:0.75rem;color:#8A877E;">净值 {d_u0:.4f} → <b style="color:#141413;">{d_u1:.4f}</b> ({d_du:+.4f}) · {prev_cmp_txt}</span>'
            f'</div>'
            f'<div class="sx-inline-stats">{stats_d_html}</div></div>',
            unsafe_allow_html=True,
        )

        def _fmt_daily_opt(iso_k: str) -> str:
            info_k = all_daily_attr_map[iso_to_dt[iso_k]]
            tag_latest = " · 最新" if iso_k == latest_iso_d else ""
            return (
                f"{iso_k} ({info_k['weekday']})  ·  "
                f"{info_k['day_twr_pct']:+.2f}%  ({fmt_signed_money(info_k['day_pnl_usd'], 0)})"
                f"{tag_latest}"
            )

        dn1, dn2, dn3, dn4, dn5 = st.columns([0.55, 2.15, 0.55, 1.30, 0.80])
        with dn1:
            prev_target_iso = iso_asc[max(0, cur_idx_d - 1)]
            st.button(
                "◀ 前日",
                use_container_width=True,
                disabled=(cur_idx_d <= 0),
                key="_sx_btn_day_prev",
                on_click=_sx_set_daily_iso,
                args=(prev_target_iso, latest_iso_d),
            )
        with dn2:
            st.selectbox(
                "选择估值日期",
                options=iso_desc,
                format_func=_fmt_daily_opt,
                label_visibility="collapsed",
                key="_sx_daily_sel_box",
                on_change=_sx_on_daily_box_change,
                args=(latest_iso_d,),
            )
        with dn3:
            next_target_iso = iso_asc[min(len(iso_asc) - 1, cur_idx_d + 1)]
            st.button(
                "后日 ▶",
                use_container_width=True,
                disabled=(cur_idx_d >= len(iso_asc) - 1),
                key="_sx_btn_day_next",
                on_click=_sx_set_daily_iso,
                args=(next_target_iso, latest_iso_d),
            )
        with dn4:
            daily_metric_mode = ui_pills_fn(
                "单日拆解维度",
                ["净值贡献 (%)", "盈亏金额 ($)"],
                default="净值贡献 (%)",
                key="_sx_daily_metric_mode",
            )
        with dn5:
            day_tickers_list = day_res.get("tickers", [])
            export_day_df = pd.DataFrame(day_tickers_list) if day_tickers_list else pd.DataFrame()
            st.download_button(
                "导出单日 CSV",
                data=export_day_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"songxi_daily_attribution_{cur_iso_d.replace('-', '')}.csv",
                mime="text/csv",
                use_container_width=True,
                disabled=(not day_tickers_list),
            )

        day_tickers_list = day_res.get("tickers", [])
        if not day_tickers_list:
            if day_res["is_inception"] or abs(float(day_res["net_cash_flow_usd"])) > 0.5:
                st.info("当日为资金划转 / 纯现金持仓日，尚无股票持仓涨跌变动。")
            else:
                st.info("所选估值日无在途股票持仓或交易记录。")
        else:
            df_day_t = pd.DataFrame(day_tickers_list)
            use_pct_x = daily_metric_mode.startswith("净值贡献")
            x_col_d = "净值贡献%" if use_pct_x else "当日盈亏_USD"
            df_day_plot = df_day_t.sort_values(x_col_d, ascending=True).reset_index(drop=True)

            short_role_map = {
                "多头": "多",
                "空头": "空",
                "当日建多": "建多",
                "当日建空": "建空",
                "当日加多": "加多",
                "当日加空": "加空",
                "当日减多": "减多",
                "当日减空": "减空",
                "当日平多": "平多",
                "当日平空": "平空",
                "反手做多": "反多",
                "反手做空": "反空",
                "日内做T": "做T",
                "日内回转": "回转",
            }
            df_day_plot["标签"] = df_day_plot.apply(
                lambda r: f"{r['代码']} ({short_role_map.get(r['状态标签'], r['状态标签'])})",
                axis=1,
            )
            d_vals = df_day_plot[x_col_d].astype(float)
            d_fills = [C_POS_FILL if v >= 0 else C_NEG_FILL for v in d_vals]
            d_lines = [C_POS if v >= 0 else C_NEG for v in d_vals]

            if use_pct_x:
                bar_texts = [
                    f"{c:+.2f}% ({fmt_signed_money(u, 0)})"
                    for c, u in zip(df_day_plot["净值贡献%"], df_day_plot["当日盈亏_USD"])
                ]
            else:
                bar_texts = [
                    f"{fmt_signed_money(u, 0)} ({c:+.2f}%)"
                    for u, c in zip(df_day_plot["当日盈亏_USD"], df_day_plot["净值贡献%"])
                ]

            day_hovers = []
            for _, r_dp in df_day_plot.iterrows():
                px_d_c = 3 if r_dp["市场码"] == "HK" else 2
                sym_c = h_esc(r_dp["币种符号"])
                p0_c = float(r_dp["参考前价"])
                p1_c = float(r_dp["参考现价"])
                px_line = (
                    f"{h_esc(r_dp['前价标签'])}{sym_c}{p0_c:,.{px_d_c}f} → "
                    f"{h_esc(r_dp['现价标签'])}{sym_c}{p1_c:,.{px_d_c}f} ({r_dp['单票变动%']:+.2f}%)"
                    if (p0_c > 0 and p1_c > 0)
                    else "—"
                )
                sub_parts = [f"持仓涨跌 {fmt_signed_money(r_dp['持仓涨跌_USD'], 0)}"]
                if abs(float(r_dp["日内交易_USD"])) >= 1.0:
                    sub_parts.append(f"日内交易 {fmt_signed_money(r_dp['日内交易_USD'], 0)}")
                if abs(float(r_dp["汇率变动_USD"])) >= 1.0:
                    sub_parts.append(f"汇率折算 {fmt_signed_money(r_dp['汇率变动_USD'], 0)}")
                day_hovers.append(
                    f"<b>{h_esc(r_dp['代码'])}</b> · {h_esc(r_dp['市场'])}{h_esc(r_dp['状态标签'])}<br>"
                    f"价格 {px_line}<br>"
                    f"权重 {r_dp['期初权重%']:+.1f}% → {r_dp['期末权重%']:+.1f}%<br>"
                    f"净值贡献 <b>{r_dp['净值贡献%']:+.2f}%</b> ({r_dp['净值贡献_bps']:+.0f}bp · Δ净值 {r_dp['Δ单位净值']:+.4f})<br>"
                    f"当日盈亏 <b>{fmt_signed_money(r_dp['当日盈亏_USD'], 0)}</b> ({' · '.join(sub_parts)})"
                )

            fig_day = go.Figure(
                go.Bar(
                    y=df_day_plot["标签"],
                    x=d_vals,
                    orientation="h",
                    marker=make_bar_marker_fn(d_fills, d_lines),
                    text=bar_texts,
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=10.8, color=C_SUB),
                    hovertext=day_hovers,
                    hoverinfo="text",
                )
            )
            fig_day.add_vline(x=0, line_width=1, line_color=C_BORDER_STRONG)
            if use_pct_x:
                fig_day.update_xaxes(
                    ticksuffix="%",
                    range=calc_hbar_range_fn(d_vals, min_span=0.35, pad_mult=1.46),
                )
            else:
                fig_day.update_xaxes(
                    tickprefix="$",
                    range=calc_hbar_range_fn(d_vals, min_span=300.0, pad_mult=1.46),
                )
            apply_chart_style_fn(fig_day, height=max(265, len(df_day_plot) * 33 + 44), showlegend=False, orientation="h")
            fig_day.update_layout(margin=dict(l=16, r=36, t=6, b=10))
            st.plotly_chart(fig_day, use_container_width=True, config={"displayModeBar": False})

            st.markdown(render_daily_single_html_table(day_res), unsafe_allow_html=True)

    # Card 2: 观察区间逐日净值贡献序列与复盘台账
    timeline_days = filter_daily_timeline(active_val_dates, all_daily_attr_map, filter_start_ts, filter_end_ts)
    eq_timeline = [d for d in timeline_days if d.get("has_equity") or abs(float(d.get("net_cash_flow_usd", 0.0))) > 0.5]
    if not eq_timeline:
        eq_timeline = timeline_days

    if eq_timeline:
        active_move_days = [d for d in eq_timeline if d.get("has_equity")]
        up_cnt = sum(1 for d in active_move_days if float(d["day_twr_pct"]) > 1e-6)
        dn_cnt = sum(1 for d in active_move_days if float(d["day_twr_pct"]) < -1e-6)
        best_d = max(active_move_days, key=lambda x: float(x["day_twr_pct"])) if active_move_days else None
        worst_d = min(active_move_days, key=lambda x: float(x["day_twr_pct"])) if active_move_days else None

        tl_stats = [f"<span>区间交易日 <b>{len(eq_timeline)}</b> 天 (涨 {up_cnt} / 跌 {dn_cnt})</span>"]
        if best_d:
            tl_stats.append(
                f'<span>最佳单日 {h_esc(best_d["date_str"][5:])} <b style="color:{color_for_pnl(best_d["day_twr_pct"])};">{best_d["day_twr_pct"]:+.2f}%</b></span>'
            )
        if worst_d and worst_d["date_str"] != (best_d["date_str"] if best_d else ""):
            tl_stats.append(
                f'<span>最大单日回撤 {h_esc(worst_d["date_str"][5:])} <b style="color:{color_for_pnl(worst_d["day_twr_pct"])};">{worst_d["day_twr_pct"]:+.2f}%</b></span>'
            )

        with st.container(border=True):
            st.markdown(
                f'<div class="sx-card-hdr">'
                f'<div class="sx-card-hdr-left">'
                f'<span class="sx-card-title">区间逐日净值变动与驱动复盘</span>'
                f'<span style="font-size:0.75rem;color:#8A877E;">随上方观察区间联动 ({h_esc(eq_timeline[0]["date_str"])} — {h_esc(eq_timeline[-1]["date_str"])})</span>'
                f'</div>'
                f'<div class="sx-inline-stats">{"<span class=\"sx-sep\">|</span>".join(tl_stats)}</div></div>',
                unsafe_allow_html=True,
            )

            tc1, tc2, tc3 = st.columns([2.25, 2.05, 0.85])
            with tc1:
                tl_chart_mode = ui_pills_fn(
                    "逐日图表视图",
                    ["每日总涨跌 (%)", "多空贡献拆解 (%)", "每日盈亏 ($)"],
                    default="每日总涨跌 (%)",
                    key="_sx_tl_chart_mode",
                )
            with tc2:
                tl_log_filter = ui_pills_fn(
                    "复盘日志筛选",
                    ["全部交易日", "仅大幅波动 (≥0.5%)", "仅调仓日"],
                    default="全部交易日",
                    key="_sx_tl_log_filter",
                )
            with tc3:
                tl_export_rows = [
                    {
                        "日期": d["date_str"],
                        "星期": d["weekday"],
                        "单位净值": round(float(d["unit_nav_end"]), 4),
                        "当日涨跌_%": round(float(d["day_twr_pct"]), 4),
                        "当日盈亏_USD": round(float(d["day_pnl_usd"]), 2),
                        "相对SPY_pp": round(float(d["excess_pp"]), 4) if (d.get("excess_pp") is not None and not pd.isna(d.get("excess_pp"))) else np.nan,
                        "多头贡献_%": round(float(d["long_contrib_pct"]), 4),
                        "空头贡献_%": round(float(d["short_contrib_pct"]), 4),
                        "汇率折算_%": round(float(d["fx_contrib_pct"]), 4),
                        "当日调仓笔数": int(d["n_trades"]),
                        "核心正向拉动": " / ".join(f"{t} {c:+.2f}%" for t, c, _ in d.get("top_up", [])),
                        "主要负向拖累": " / ".join(f"{t} {c:+.2f}%" for t, c, _ in d.get("top_down", [])),
                    }
                    for d in reversed(eq_timeline)
                ]
                st.download_button(
                    "导出逐日 CSV",
                    data=pd.DataFrame(tl_export_rows).to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"songxi_daily_timeline_{eq_timeline[-1]['date_str'].replace('-', '')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            x_dates_tl = [d["date"] for d in eq_timeline]
            tl_hovers = []
            for d in eq_timeline:
                up_s = " · ".join(f"{h_esc(t)} {c:+.2f}%" for t, c, _ in d.get("top_up", [])) or "—"
                dn_s = " · ".join(f"{h_esc(t)} {c:+.2f}%" for t, c, _ in d.get("top_down", [])) or "—"
                xs_line = (
                    f" · vs SPY <b>{float(d['excess_pp']):+.2f}pp</b>"
                    if (d.get("excess_pp") is not None and not pd.isna(d.get("excess_pp")))
                    else ""
                )
                tl_hovers.append(
                    f"<b>{h_esc(d['date_str'])} ({h_esc(d['weekday'])})</b> · 净值 {d['unit_nav_end']:.4f}<br>"
                    f"当日变动 <b>{d['day_twr_pct']:+.2f}%</b> ({fmt_signed_money(d['day_pnl_usd'], 0)}){xs_line}<br>"
                    f"多头 {d['long_contrib_pct']:+.2f}% · 空头 {d['short_contrib_pct']:+.2f}%<br>"
                    f"拉动: {up_s}<br>"
                    f"拖累: {dn_s}"
                )

            fig_tl = go.Figure()
            if tl_chart_mode.startswith("多空贡献"):
                y_long_tl = [float(d["long_contrib_pct"]) for d in eq_timeline]
                y_short_tl = [float(d["short_contrib_pct"]) for d in eq_timeline]
                y_net_tl = [float(d["day_twr_pct"]) for d in eq_timeline]
                fig_tl.add_trace(
                    go.Bar(
                        x=x_dates_tl,
                        y=y_long_tl,
                        name="多头贡献",
                        marker=make_bar_marker_fn(C_EXP_LONG_FILL, C_EXP_LONG),
                        hovertemplate="多头贡献: <b>%{y:+.2f}%</b><extra></extra>",
                    )
                )
                fig_tl.add_trace(
                    go.Bar(
                        x=x_dates_tl,
                        y=y_short_tl,
                        name="空头贡献",
                        marker=make_bar_marker_fn(C_EXP_SHORT_FILL, C_EXP_SHORT),
                        hovertemplate="空头贡献: <b>%{y:+.2f}%</b><extra></extra>",
                    )
                )
                fig_tl.add_trace(
                    go.Scatter(
                        x=x_dates_tl,
                        y=y_net_tl,
                        name="当日总涨跌",
                        mode="lines+markers" if len(eq_timeline) <= 35 else "lines",
                        line=dict(color=C_INK, width=1.8),
                        marker=dict(size=5.5, color=C_INK, line=dict(width=1, color="#FFFFFF")),
                        hovertext=tl_hovers,
                        hoverinfo="text",
                    )
                )
                fig_tl.update_layout(barmode="relative")
                fig_tl.add_hline(y=0.0, line_width=1, line_color=C_BORDER_STRONG)
                fig_tl.update_yaxes(ticksuffix="%")
                apply_chart_style_fn(fig_tl, height=295, showlegend=True, orientation="v")
            else:
                is_tl_usd = tl_chart_mode.startswith("每日盈亏")
                y_tl = [float(d["day_pnl_usd"] if is_tl_usd else d["day_twr_pct"]) for d in eq_timeline]
                tl_fills = [C_POS_FILL if v >= 0 else C_NEG_FILL for v in y_tl]
                tl_lines = [C_POS if v >= 0 else C_NEG for v in y_tl]
                fig_tl.add_trace(
                    go.Bar(
                        x=x_dates_tl,
                        y=y_tl,
                        name="当日净值变动",
                        marker=make_bar_marker_fn(tl_fills, tl_lines),
                        hovertext=tl_hovers,
                        hoverinfo="text",
                    )
                )
                fig_tl.add_hline(y=0.0, line_width=1, line_color=C_BORDER_STRONG)
                if is_tl_usd:
                    fig_tl.update_yaxes(tickprefix="$", tickformat="~s")
                else:
                    fig_tl.update_yaxes(ticksuffix="%")
                apply_chart_style_fn(fig_tl, height=275, showlegend=False, orientation="v")
                fig_tl.update_layout(hovermode="closest")

            st.plotly_chart(fig_tl, use_container_width=True, config={"displayModeBar": False})

            rev_tl = list(reversed(eq_timeline))
            if tl_log_filter.startswith("仅大幅波动"):
                rev_tl = [d for d in rev_tl if abs(float(d["day_twr_pct"])) >= 0.5]
            elif tl_log_filter == "仅调仓日":
                rev_tl = [d for d in rev_tl if int(d.get("n_trades", 0)) > 0]

            if not rev_tl:
                st.info("当前日志筛选条件下暂无符合的交易日。")
            else:
                st.markdown(render_daily_timeline_html_table(rev_tl), unsafe_allow_html=True)
