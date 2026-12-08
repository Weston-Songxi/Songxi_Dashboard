import html
import re
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, date, timedelta
from streamlit_gsheets import GSheetsConnection

# ==========================================
# 1. 页面配置
# ==========================================
st.set_page_config(
    page_title="松熙 TMT 模拟仓 | Songxi Capital",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# 2. 静奢极简视觉系统 — Quiet Luxury & Swiss Editorial
# ==========================================
C_INK = "#141413"
C_SUB = "#57554F"
C_MUTED = "#8A877E"
C_BORDER = "#E8E5DC"
C_BORDER_STRONG = "#D8D4C8"
C_CARD = "#FFFFFF"
C_BG = "#F7F6F2"
C_ACCENT = "#9E472A"

# 敞口语义色（与盈亏红绿严格解耦）
C_EXP_LONG = "#1B365D"
C_EXP_LONG_FILL = "rgba(27, 54, 93, 0.78)"
C_EXP_SHORT = "#5B6E82"
C_EXP_SHORT_FILL = "rgba(91, 110, 130, 0.72)"
C_EXP_CASH = "#C8C3B6"
C_EXP_CASH_FILL = "rgba(200, 195, 182, 0.78)"

# 盈亏语义色（克制哑光朱砂红 / 深松石绿）
C_POS = "#B83A2D"
C_POS_FILL = "rgba(184, 58, 45, 0.76)"
C_NEG = "#1E6B52"
C_NEG_FILL = "rgba(30, 107, 82, 0.76)"
C_FLAT = "#8A877E"

# 曲线语义色
C_NAV = "#141413"
C_SPY = "#9E9A90"
C_DD = "#9E472A"

CHART_FONT = dict(
    family="Inter, IBM Plex Sans SC, Noto Sans SC, -apple-system, BlinkMacSystemFont, PingFang SC, sans-serif",
    size=11.5,
    color=C_INK,
)

DEFAULT_FX_PER_USD = {"USD": 1.0, "HKD": 7.78, "CNY": 7.25}
FX_BOUNDS = {"HKD": (7.40, 8.20), "CNY": (5.80, 8.80)}

st.markdown(
    """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&family=Noto+Sans+SC:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
@import url('https://cdn.jsdelivr.net/npm/lxgw-wenkai-screen-webfont@1.1.0/style.css');
@import url('https://cdn.jsdelivr.net/npm/@ibm/plex-sans-sc@1.1.0/css/ibm-plex-sans-sc-all.min.css');
:root, html, body { color-scheme: light; }
html, body, [class*="css"] { font-family: Inter, "IBM Plex Sans SC", "Noto Sans SC", -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale; }
.stApp { background: #F7F6F2; color: #141413; }
header[data-testid="stHeader"] { background: rgba(247, 246, 242, 0.86) !important; backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px); border-bottom: 1px solid rgba(232, 229, 220, 0.6); }
.block-container { padding-top: 1.05rem; padding-bottom: 3rem; max-width: min(1300px, 100%); }
[data-testid="stSidebar"] { background: #F0EEE8; border-right: 1px solid #E3E0D6; }
[data-testid="stSidebar"] .block-container { padding-top: 0.9rem; padding-bottom: 2rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p, [data-testid="stSidebar"] label { color: #262522; }
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"], section.main [data-testid="stVerticalBlockBorderWrapper"] { background: #FFFFFF; border: 1px solid #E8E5DC !important; border-radius: 14px !important; box-shadow: 0 1px 2px rgba(20, 20, 19, 0.02), 0 8px 24px rgba(20, 20, 19, 0.022); }
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] { background: #FAF9F6 !important; border: 1px solid #E0DDD2 !important; border-radius: 12px !important; box-shadow: 0 1px 2px rgba(20, 20, 19, 0.02) !important; }
.sx-sym { font-size: 0.78em; font-weight: 500; opacity: 0.58; margin-right: 1px; }
.sx-dec { font-size: 0.76em; font-weight: 400; color: #6E6B63; }
.sx-unit { font-size: 0.78em; font-weight: 500; opacity: 0.72; margin-left: 1px; }
.sx-desk-hdr { display: flex; align-items: center; gap: 10px; padding: 2px 0 10px 0; border-bottom: 1px solid #E2DFD5; margin-bottom: 10px; }
.sx-monogram { width: 28px; height: 28px; border-radius: 7px; background: #141413; color: #FFFFFF; font-family: "Newsreader", Georgia, serif; font-size: 0.84rem; font-weight: 600; letter-spacing: 0.03em; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; }
.sx-desk-eyebrow { font-size: 0.62rem; font-weight: 600; letter-spacing: 0.10em; color: #8A877E; text-transform: uppercase; line-height: 1.1; }
.sx-desk-title { font-family: "Newsreader", "LXGW WenKai Screen", "STKaiti", "Kaiti SC", "KaiTi", Georgia, serif; font-size: 1.15rem; font-weight: 600; color: #141413; line-height: 1.22; margin-top: 1px; letter-spacing: 0.02em; }
.sx-desk-acct { background: #FAF9F6; border: 1px solid #E0DDD2; border-radius: 11px; padding: 10px 12px; margin: 0 0 8px 0; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px 12px; }
.sx-desk-acct-k { font-size: 0.64rem; font-weight: 600; letter-spacing: 0.05em; color: #8A877E; text-transform: uppercase; }
.sx-desk-acct-v { font-family: Inter, "IBM Plex Sans SC", "Noto Sans SC", sans-serif; font-size: 0.88rem; font-weight: 600; color: #141413; font-variant-numeric: tabular-nums lining-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-top: 1px; }
.sx-masthead { container-type: inline-size; background: #FFFFFF; border: 1px solid #E8E5DC; border-radius: 16px; padding: 18px 26px 0 26px; margin-bottom: 12px; box-shadow: 0 1px 2px rgba(20, 20, 19, 0.02), 0 10px 28px rgba(20, 20, 19, 0.024); overflow: hidden; }
.sx-eyebrow-row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px 16px; padding-bottom: 11px; border-bottom: 1px solid #F1EFE8; font-size: 0.68rem; letter-spacing: 0.09em; text-transform: uppercase; color: #8A877E; font-weight: 600; }
.sx-fx-meta { font-family: "JetBrains Mono", Inter, monospace; font-size: 0.70rem; letter-spacing: 0.01em; text-transform: none; color: #6E6B63; font-weight: 500; font-variant-numeric: tabular-nums; display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.sx-live-dot { width: 6px; height: 6px; border-radius: 999px; background: #1E6B52; display: inline-block; box-shadow: 0 0 0 2px rgba(30, 107, 82, 0.16); }
.sx-hero-row { display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 14px 28px; padding: 15px 0 16px 0; }
.sx-title { font-family: "Newsreader", "LXGW WenKai Screen", "STKaiti", "Kaiti SC", "KaiTi", Georgia, serif; font-size: 2.14rem; font-weight: 600; color: #141413; margin: 0; line-height: 1.18; letter-spacing: 0.025em; }
.sx-subtitle { font-size: 0.80rem; color: #75726A; margin-top: 5px; letter-spacing: 0.01em; }
.sx-hero-right { display: flex; flex-direction: column; align-items: flex-end; gap: 4px; }
@media (max-width: 700px) { .sx-hero-right { align-items: flex-start; } }
.sx-hero-lbl { font-size: 0.66rem; letter-spacing: 0.08em; text-transform: uppercase; color: #8A877E; font-weight: 600; }
.sx-hero-val-row { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.sx-hero-nav-val { font-family: "Newsreader", Georgia, serif; font-size: 2.32rem; font-weight: 500; color: #141413; line-height: 1; font-variant-numeric: tabular-nums lining-nums; }
.sx-pill { display: inline-flex; align-items: center; padding: 2px 9px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; font-variant-numeric: tabular-nums; letter-spacing: 0.01em; }
.sx-pill-pos { background: rgba(184, 58, 45, 0.08); color: #B83A2D; }
.sx-pill-neg { background: rgba(30, 107, 82, 0.08); color: #1E6B52; }
.sx-pill-flat { background: rgba(138, 135, 126, 0.10); color: #57554F; }
.sx-kpi-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 1px; background: #F0EDE4; border-top: 1px solid #F0EDE4; margin: 0 -26px; }
@container (max-width: 960px) { .sx-kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@container (max-width: 560px) { .sx-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 1120px) { .sx-kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 640px) { .sx-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.sx-kpi-cell { background: #FFFFFF; padding: 13px 20px 14px 20px; min-width: 0; overflow: hidden; display: flex; flex-direction: column; justify-content: space-between; }
.sx-kpi-lbl { font-size: 0.67rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #8A877E; margin-bottom: 5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sx-kpi-val { font-size: 1.15rem; font-weight: 600; color: #141413; line-height: 1.22; font-variant-numeric: tabular-nums lining-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sx-kpi-sub { font-size: 0.72rem; color: #75726A; margin-top: 4px; font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sx-edge-bar { display: flex; height: 3px; width: calc(100% + 52px); margin: 0 -26px; background: #F0EDE4; }
.sx-period-meta { display: flex; align-items: center; justify-content: flex-end; height: 36px; font-size: 0.75rem; color: #75726A; font-variant-numeric: tabular-nums; gap: 8px; flex-wrap: wrap; }
@media (max-width: 820px) { .sx-period-meta { justify-content: flex-start; height: auto; padding-bottom: 4px; } }
.sx-card-hdr { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px 18px; margin: 0 0 12px 0; padding-bottom: 11px; border-bottom: 1px solid #F1EFE8; }
.sx-card-hdr-left { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }
.sx-card-title { font-family: "Newsreader", "LXGW WenKai Screen", "STKaiti", "Kaiti SC", "KaiTi", Georgia, serif; font-size: 1.15rem; font-weight: 600; color: #141413; letter-spacing: 0.02em; }
.sx-inline-hero { font-size: 1.14rem; font-weight: 600; font-variant-numeric: tabular-nums lining-nums; }
.sx-inline-stats { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; font-size: 0.75rem; color: #6E6B63; font-variant-numeric: tabular-nums; }
.sx-inline-stats b { color: #141413; font-weight: 600; }
.sx-sep { color: #DDD9CE; }
/* 高定机构级 HTML 台账表 */
.sx-tbl-wrap { width: 100%; overflow-x: auto; border-radius: 10px; border: 1px solid #EFECE4; background: #FFFFFF; }
.sx-tbl-scroll { max-height: 580px; overflow-y: auto; }
.sx-tbl { width: 100%; border-collapse: collapse; font-size: 0.82rem; font-variant-numeric: tabular-nums lining-nums; }
.sx-tbl thead th { position: sticky; top: 0; z-index: 2; background: #FAF9F5; color: #8A877E; font-size: 0.68rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; padding: 10px 14px; border-bottom: 1px solid #EAE7DD; text-align: left; white-space: nowrap; }
.sx-tbl thead th.num, .sx-tbl tbody td.num { text-align: right; }
.sx-tbl tbody tr { border-bottom: 1px solid #F3F1EA; transition: background 0.12s ease; }
.sx-tbl tbody tr:last-child { border-bottom: none; }
.sx-tbl tbody tr:hover { background: #FAF9F5; }
.sx-tbl tbody td { padding: 11px 14px; color: #141413; vertical-align: middle; }
.sx-tkr-cell { display: inline-flex; align-items: center; gap: 7px; white-space: nowrap; }
.sx-tkr-code { font-family: "JetBrains Mono", Inter, monospace; font-weight: 600; font-size: 0.83rem; color: #141413; }
.sx-badge { display: inline-flex; align-items: center; padding: 1px 6px; border-radius: 4px; font-size: 0.65rem; font-weight: 600; letter-spacing: 0.03em; white-space: nowrap; }
.sx-b-us { background: #EEF2F6; color: #1B365D; }
.sx-b-hk { background: #F6ECE7; color: #9A4226; }
.sx-b-cn { background: #F5EFE2; color: #7C581E; }
.sx-b-cash { background: #F2F0EA; color: #6E6B63; }
.sx-b-long { background: rgba(27, 54, 93, 0.09); color: #1B365D; }
.sx-b-short { background: rgba(91, 110, 130, 0.12); color: #475569; }
.sx-w-cell { display: inline-flex; align-items: center; justify-content: flex-end; gap: 8px; min-width: 108px; }
.sx-w-track { width: 52px; height: 5px; border-radius: 999px; background: #F0EDE4; overflow: hidden; display: inline-block; flex-shrink: 0; }
.sx-w-fill { height: 100%; border-radius: 999px; }
.sx-thesis { font-family: Inter, "LXGW WenKai Screen", "STKaiti", "Kaiti SC", "KaiTi", serif; color: #4A4842; font-size: 0.87rem; line-height: 1.52; letter-spacing: 0.015em; min-width: 180px; max-width: 370px; white-space: normal; word-break: break-word; }
.sx-edit-banner { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 6px 14px; background: #F6F5F0; border: 1px solid #E2DFD5; border-left: 3px solid #141413; border-radius: 9px; padding: 9px 14px; margin: 6px 0 12px 0; }
.sx-edit-banner-t { font-family: "Newsreader", "LXGW WenKai Screen", "STKaiti", "Kaiti SC", "KaiTi", Georgia, serif; font-size: 0.96rem; font-weight: 600; color: #141413; }
.sx-edit-banner-s { font-size: 0.74rem; color: #6E6B63; }
.sx-hold-ed-meta { padding: 3px 0 2px 0; display: flex; flex-direction: column; gap: 5px; }
.sx-hold-ed-sub { font-size: 0.73rem; color: #6E6B63; font-variant-numeric: tabular-nums; line-height: 1.4; }
.sx-hold-ed-div { height: 1px; background: #F1EFE8; margin: 4px 0 8px 0; }
/* 侧边栏行情卡、回执单与清仓摘要 */
.sx-mkt-badge { display: flex; flex-direction: column; gap: 4px; padding: 8px 11px; border-radius: 9px; font-size: 0.75rem; margin: 2px 0 8px 0; border: 1px solid #E2DFD5; background: #F4F2EC; color: #262522; font-variant-numeric: tabular-nums; }
.sx-mkt-pos { padding-top: 4px; border-top: 1px dashed #DFDCD2; font-size: 0.72rem; color: #57554F; }
.sx-receipt { background: #F6F5F0; border: 1px solid #E2DFD5; border-radius: 9px; padding: 9px 12px; margin: 6px 0 10px 0; font-size: 0.75rem; font-variant-numeric: tabular-nums; display: flex; flex-direction: column; gap: 5px; }
.sx-receipt-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.sx-receipt-k { color: #75726A; }
.sx-receipt-v { font-weight: 600; color: #141413; }
/* Tabs 与表单精修 */
.stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid #E8E5DC; background: transparent; margin-bottom: 10px; }
.stTabs [data-baseweb="tab"] { padding: 9px 14px; font-size: 0.88rem; font-weight: 500; color: #75726A; background: transparent; letter-spacing: 0.01em; }
.stTabs [data-baseweb="tab"]:hover { color: #141413; }
.stTabs [aria-selected="true"] { color: #141413 !important; font-weight: 600 !important; border-bottom: 2px solid #141413 !important; }
div[data-testid="stExpander"] { background: #FFFFFF; border: 1px solid #E8E5DC; border-radius: 11px; }
[data-testid="stSidebar"] div[data-testid="stExpander"] { background: #FAF9F6; border: 1px solid #E0DDD2; }
.stButton > button[kind="primary"], .stButton > button[data-testid="baseButton-primary"] { background: #141413 !important; border-color: #141413 !important; color: #FFFFFF !important; border-radius: 9px; font-weight: 500; letter-spacing: 0.02em; transition: all 0.15s ease; }
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="baseButton-primary"]:hover { background: #2C2B29 !important; border-color: #2C2B29 !important; }
.stButton > button, .stDownloadButton > button { border-radius: 9px; border-color: #DFDCD2; background: #FFFFFF; color: #141413; font-weight: 500; font-size: 0.82rem; transition: all 0.14s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: #141413; background: #FAF9F6; }
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div { border-radius: 8px !important; background: #FFFFFF !important; border-color: #DFDCD2 !important; }
[data-baseweb="textarea"] textarea { font-family: Inter, "LXGW WenKai Screen", "STKaiti", "Kaiti SC", "KaiTi", serif !important; font-size: 0.88rem !important; line-height: 1.5 !important; }
.sx-footer { margin-top: 28px; padding-top: 14px; border-top: 1px solid #E8E5DC; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px 16px; font-size: 0.68rem; letter-spacing: 0.07em; color: #8A877E; text-transform: uppercase; }
footer { visibility: hidden; }
.plotly-notifier, .modebar { display: none !important; }
</style>""",
    unsafe_allow_html=True,
)


# ==========================================
# 3. 通用安全格式化、灰度排版与多市场代码工具
# ==========================================
def h_esc(val) -> str:
    return html.escape(str(val if val is not None else ""), quote=True)


def fmt_thesis_html(raw_note) -> str:
    s = str(raw_note if raw_note is not None else "").strip()
    if not s:
        return '<span style="color:#C2BEB4;">—</span>'
    lines = [h_esc(ln.strip()) for ln in s.replace("\r\n", "\n").replace("\r", "\n").split("\n") if ln.strip()]
    return "<br>".join(lines) if lines else '<span style="color:#C2BEB4;">—</span>'


def queue_toast(msg: str):
    st.session_state["_sx_toast_msg"] = msg


def flush_toast():
    msg = st.session_state.pop("_sx_toast_msg", None)
    if msg and hasattr(st, "toast"):
        try:
            st.toast(msg)
        except Exception:
            pass


def ui_segmented(label: str, options: list, default: str, key: str):
    mem_key = f"{key}__mem"
    if mem_key not in st.session_state or st.session_state[mem_key] not in options:
        st.session_state[mem_key] = default if default in options else options[0]
    if hasattr(st, "segmented_control"):
        val = st.segmented_control(
            label,
            options,
            default=st.session_state[mem_key],
            label_visibility="collapsed",
            key=key,
        )
    elif hasattr(st, "pills"):
        val = st.pills(
            label,
            options,
            default=st.session_state[mem_key],
            label_visibility="collapsed",
            key=key,
        )
    else:
        idx = options.index(st.session_state[mem_key])
        val = st.radio(label, options, index=idx, horizontal=True, label_visibility="collapsed", key=key)
    if val is None:
        return st.session_state[mem_key]
    st.session_state[mem_key] = val
    return val


def ui_pills(label: str, options: list, default: str, key: str):
    mem_key = f"{key}__mem"
    if mem_key not in st.session_state or st.session_state[mem_key] not in options:
        st.session_state[mem_key] = default if default in options else options[0]
    if hasattr(st, "pills"):
        val = st.pills(
            label,
            options,
            default=st.session_state[mem_key],
            label_visibility="collapsed",
            key=key,
        )
    else:
        idx = options.index(st.session_state[mem_key])
        val = st.radio(label, options, index=idx, horizontal=True, label_visibility="collapsed", key=key)
    if val is None:
        return st.session_state[mem_key]
    st.session_state[mem_key] = val
    return val


def _infer_cn_suffix(six_digits: str) -> str:
    if six_digits.startswith(("6", "5", "900")):
        return f"{six_digits}.SS"
    if six_digits.startswith(("4", "8", "92")):
        return f"{six_digits}.BJ"
    return f"{six_digits}.SZ"


def normalize_ticker(raw: str, market_hint: str = "AUTO") -> str:
    if raw is None or (isinstance(raw, float) and (raw != raw)):
        return ""
    s = str(raw).strip().upper()
    s = s.replace("．", ".").replace("：", ":").replace("　", " ")
    if not s or s in ("NAN", "NONE", "NULL"):
        return ""
    if s == "CASH":
        return "CASH"

    s = re.sub(r"\s+EQUITY$", "", s).strip()

    m_pref = re.match(r"^(SH|SS|SSE|SZ|SZSE|BJ|BSE|HK|HKG|HKEX|US|NASDAQ|NYSE)[:\.\-\s]?([A-Z0-9\.]+)$", s)
    if m_pref:
        pref, body = m_pref.group(1), m_pref.group(2).strip(".")
        if pref in ("HK", "HKG", "HKEX"):
            if body.isdigit() and int(body) > 0:
                return f"{int(body):04d}.HK"
            return f"{body}.HK"
        if pref in ("SH", "SS", "SSE") and re.match(r"^\d{6}$", body):
            return f"{body}.SS"
        if pref in ("SZ", "SZSE") and re.match(r"^\d{6}$", body):
            return f"{body}.SZ"
        if pref in ("BJ", "BSE") and re.match(r"^\d{6}$", body):
            return f"{body}.BJ"
        if pref in ("US", "NASDAQ", "NYSE"):
            return body.replace(".", "-")

    m_sp = re.match(r"^([A-Z0-9\.]+)\s+(HK|SH|SS|SZ|BJ|CH|CN|US|UW|UN|UQ)$", s)
    if m_sp:
        code, mkt = m_sp.group(1), m_sp.group(2)
        if mkt == "HK":
            if code.isdigit() and int(code) > 0:
                return f"{int(code):04d}.HK"
            return f"{code}.HK"
        if mkt in ("SH", "SS"):
            return f"{code}.SS"
        if mkt == "SZ":
            return f"{code}.SZ"
        if mkt == "BJ":
            return f"{code}.BJ"
        if mkt in ("CH", "CN") and re.match(r"^\d{6}$", code):
            return _infer_cn_suffix(code)
        if mkt in ("US", "UW", "UN", "UQ"):
            return code.replace(".", "-")

    m_dot = re.match(r"^([A-Z0-9]+)\.(HK|SH|SS|SZ|BJ|CH|CN)$", s)
    if m_dot:
        code, suf = m_dot.group(1), m_dot.group(2)
        if suf == "HK":
            if code.isdigit() and int(code) > 0:
                return f"{int(code):04d}.HK"
            return f"{code}.HK"
        if suf in ("SH", "SS"):
            return f"{code}.SS"
        if suf == "SZ":
            return f"{code}.SZ"
        if suf == "BJ":
            return f"{code}.BJ"
        if suf in ("CH", "CN") and re.match(r"^\d{6}$", code):
            return _infer_cn_suffix(code)

    hint = (market_hint or "AUTO").upper()
    if hint == "HK":
        if s.isdigit() and int(s) > 0:
            return f"{int(s):04d}.HK"
        return s if s.endswith(".HK") else f"{s}.HK"
    if hint == "CN":
        if s.isdigit() and 0 < int(s) < 1_000_000:
            return _infer_cn_suffix(f"{int(s):06d}")
        return s
    if hint == "US":
        if re.match(r"^[A-Z]+\.[A-Z]$", s):
            return s.replace(".", "-")
        return s

    if re.match(r"^\d{6}$", s):
        return _infer_cn_suffix(s)
    if re.match(r"^\d{1,5}$", s) and int(s) > 0:
        return f"{int(s):04d}.HK"
    if re.match(r"^[A-Z]+\.[A-Z]$", s):
        return s.replace(".", "-")
    return s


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


def fmt_money_html(v, digits=0, sym="$", signed=False):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(x):
        return "—"
    if abs(x) < 0.5 * (10 ** (-digits)):
        x = 0.0
    sign = ("+" if x > 0 else ("-" if x < 0 else "")) if signed else ("-" if x < 0 else "")
    num_s = f"{abs(x):,.{digits}f}"
    if "." in num_s:
        ip, dp = num_s.split(".", 1)
        return f'{sign}<span class="sx-sym">{h_esc(sym)}</span>{ip}<span class="sx-dec">.{dp}</span>'
    return f'{sign}<span class="sx-sym">{h_esc(sym)}</span>{num_s}'


def fmt_unit_nav_html(v: float) -> str:
    s = f"{float(v):.4f}"
    ip, dp = s.split(".", 1)
    return f'{ip}<span class="sx-dec">.{dp}</span>'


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


def make_bar_marker(fill_colors, line_colors):
    try:
        return go.bar.Marker(
            color=fill_colors,
            line=dict(color=line_colors, width=1.1),
            cornerradius=4,
        )
    except Exception:
        return dict(color=fill_colors, line=dict(color=line_colors, width=1.1))


def calc_hbar_range(series, min_span=8.0, pad_mult=1.38):
    clean = pd.to_numeric(pd.Series(series), errors="coerce").dropna()
    if clean.empty:
        return [-min_span, min_span]
    lo = float(clean.min())
    hi = float(clean.max())
    span = max(abs(lo), abs(hi), min_span / pad_mult)
    if lo >= 0:
        left = -max(span * 0.06, min_span * 0.07)
        right = max(hi * pad_mult, min_span)
    elif hi <= 0:
        left = -max(abs(lo) * pad_mult, min_span)
        right = max(span * 0.06, min_span * 0.07)
    else:
        left = min(lo * pad_mult, -span * 0.22)
        right = max(hi * pad_mult, span * 0.22)
    return [left, right]


def apply_chart_style(fig, height=430, showlegend=True, orientation="v"):
    is_hbar = orientation == "h"
    fig.update_layout(
        height=height,
        font=CHART_FONT,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=8, r=18, t=26 if showlegend else 8, b=10),
        showlegend=showlegend,
        legend=dict(
            orientation="h",
            y=1.07,
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5, color=C_SUB),
        ),
        hovermode="closest" if is_hbar else "x unified",
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            font_size=12,
            font_family=CHART_FONT["family"],
            bordercolor=C_BORDER_STRONG,
        ),
    )
    if is_hbar:
        fig.update_xaxes(
            showgrid=True,
            gridcolor="#F3F1EA",
            zeroline=False,
            showline=False,
            tickfont=dict(size=10.8, color=C_MUTED),
        )
        fig.update_yaxes(
            showgrid=False,
            zeroline=False,
            showline=False,
            tickfont=dict(size=11.2, color=C_INK),
        )
    else:
        fig.update_xaxes(
            showgrid=False,
            zeroline=False,
            showline=True,
            linecolor="#ECE9E0",
            tickfont=dict(size=10.8, color=C_MUTED),
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="#F3F1EA",
            zeroline=False,
            showline=False,
            tickfont=dict(size=10.8, color=C_MUTED),
        )
    return fig


def badge_for_effect(eff: str) -> str:
    s = str(eff or "")
    if "多" in s:
        cls = "sx-b-long"
    elif "空" in s:
        cls = "sx-b-short"
    elif "转入" in s:
        cls = "sx-pill-pos"
    else:
        cls = "sx-b-cash"
    return f'<span class="sx-badge {cls}">{h_esc(s)}</span>'


flush_toast()
st.session_state["_sx_last_full_run_ts"] = datetime.now().timestamp()

# ==========================================
# 4. Google Sheets 数据存取与安全门禁
# ==========================================
conn = st.connection("gsheets", type=GSheetsConnection)


def _get_configured_pin() -> str:
    try:
        pin = st.secrets.get("admin_pin", "")
        return str(pin).strip() if pin else ""
    except Exception:
        return ""


def _clean_sheet_df(raw_df, cols):
    if raw_df is None or not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        return pd.DataFrame(columns=cols)
    df = raw_df.copy()
    for c in cols:
        if c not in df.columns:
            df[c] = "" if c in ("Ticker", "Action", "Reason") else 0.0
    df = df[cols].copy()
    dt_parsed = pd.to_datetime(df["Date"], errors="coerce")
    tkr_norm = df["Ticker"].apply(lambda x: normalize_ticker(x, "AUTO"))
    valid_mask = dt_parsed.notna() & (tkr_norm != "")
    df = df.loc[valid_mask].copy().reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["Date"] = dt_parsed.loc[valid_mask].dt.strftime("%Y-%m-%d").values
    df["Ticker"] = tkr_norm.loc[valid_mask].values
    df["Action"] = df["Action"].astype(str).str.upper().str.strip()
    df["Shares"] = pd.to_numeric(df["Shares"], errors="coerce").fillna(0.0)
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce").fillna(0.0)
    rsn_raw = df["Reason"]
    rsn_clean = rsn_raw.where(rsn_raw.notna(), "").astype(str)
    df["Reason"] = rsn_clean.apply(lambda s: "" if s.strip().lower() == "nan" else s)
    return df


@st.cache_data(ttl=120, show_spinner=False)
def load_data():
    cols = ["Date", "Ticker", "Action", "Shares", "Price", "Reason"]
    try:
        df = _clean_sheet_df(conn.read(ttl=120), cols)
        if df.empty:
            return pd.DataFrame(columns=cols + ["_row_id"])
        df["_row_id"] = np.arange(len(df), dtype=int)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        return df
    except Exception as e:
        if "429" in str(e):
            st.warning("行情或表格接口触发限流，已回退至最近缓存。")
        else:
            st.error(f"数据读取异常: {e}")
        return pd.DataFrame(columns=cols + ["_row_id"])


def apply_ledger_edits(updates_by_rid: dict, delete_rids: set, expected_meta: dict):
    cols = ["Date", "Ticker", "Action", "Shares", "Price", "Reason"]
    if not updates_by_rid and not delete_rids:
        return True, "noop"
    try:
        current_df = _clean_sheet_df(conn.read(ttl=0), cols)
        target_rids = set(updates_by_rid.keys()) | set(delete_rids)
        for rid in target_rids:
            if rid < 0 or rid >= len(current_df):
                load_data.clear()
                return False, "检测到云端账本行数已变更，已自动同步最新数据，请重新确认修改。"
            exp = expected_meta.get(rid)
            if exp:
                cur_tkr = str(current_df.at[rid, "Ticker"])
                cur_dt = str(current_df.at[rid, "Date"])
                if cur_tkr != exp["Ticker"] or cur_dt != exp["Date"]:
                    load_data.clear()
                    return False, "检测到云端账本在其他页面有更新，已自动刷新最新数据，请重新修改。"

        for rid, patch in updates_by_rid.items():
            if rid in delete_rids:
                continue
            for col_k, col_v in patch.items():
                if col_k in cols:
                    current_df.at[rid, col_k] = col_v

        if delete_rids:
            current_df = current_df.drop(index=list(delete_rids)).reset_index(drop=True)

        conn.update(data=current_df[cols])
        load_data.clear()
        return True, "ok"
    except Exception as e:
        return False, f"云端账本更新失败: {e}"


def save_transactions_batch(rows_list):
    cols = ["Date", "Ticker", "Action", "Shares", "Price", "Reason"]
    if not rows_list:
        return False
    try:
        current_df = _clean_sheet_df(conn.read(ttl=0), cols)
        new_rows_df = pd.DataFrame([{k: r.get(k, "") for k in cols} for r in rows_list])
        updated_df = pd.concat([current_df, new_rows_df], ignore_index=True)
        conn.update(data=updated_df)
        load_data.clear()
        return True
    except Exception as e:
        st.error(f"写入失败: {e}")
        return False


def save_transaction(new_row_dict):
    return save_transactions_batch([new_row_dict])


def delete_last_transaction():
    cols = ["Date", "Ticker", "Action", "Shares", "Price", "Reason"]
    try:
        current_df = _clean_sheet_df(conn.read(ttl=0), cols)
        if current_df.empty:
            return False
        updated_df = current_df.iloc[:-1].reset_index(drop=True)
        conn.update(data=updated_df)
        load_data.clear()
        return True
    except Exception as e:
        st.error(f"撤销失败: {e}")
        return False


def clear_all_data():
    try:
        empty_df = pd.DataFrame(columns=["Date", "Ticker", "Action", "Shares", "Price", "Reason"])
        conn.update(data=empty_df)
        load_data.clear()
        return True
    except Exception as e:
        st.error(f"清空失败: {e}")
        return False


# ==========================================
# 5. 时区安全多市场行情、60s 实时报价覆盖与汇率引擎
# ==========================================
def _positive(x):
    try:
        v = float(x)
        return v if (not pd.isna(v) and v > 0) else None
    except (TypeError, ValueError):
        return None


def _market_tz_for_ticker(ticker: str) -> str:
    mkt = get_market_meta(ticker)["market"]
    if mkt == "HK":
        return "Asia/Hong_Kong"
    if mkt == "CN":
        return "Asia/Shanghai"
    return "America/New_York"


def _to_local_date_index(idx, mkt_tz: str = None) -> pd.DatetimeIndex:
    dates = []
    for ts in idx:
        t = pd.Timestamp(ts)
        if mkt_tz and t.tzinfo is not None:
            try:
                t = t.tz_convert(mkt_tz)
            except Exception:
                pass
        dates.append(pd.Timestamp(year=t.year, month=t.month, day=t.day))
    return pd.DatetimeIndex(dates)


def _extract_yf_field(raw: pd.DataFrame, field: str, tickers_list: list, mkt_tz: str = None) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    out = pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        lvl1 = raw.columns.get_level_values(1)
        if field in lvl0:
            sub = raw[field].copy()
            out = sub.to_frame() if isinstance(sub, pd.Series) else sub
        elif field in lvl1:
            sub = raw.xs(field, axis=1, level=1).copy()
            out = sub.to_frame() if isinstance(sub, pd.Series) else sub
    else:
        if field in raw.columns:
            out = raw[[field]].copy()
            if len(tickers_list) == 1:
                out.columns = [tickers_list[0]]
    if out.empty:
        return pd.DataFrame()
    if len(tickers_list) == 1 and len(out.columns) == 1:
        out.columns = [tickers_list[0]]
    out.index = _to_local_date_index(out.index, mkt_tz=mkt_tz)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


@st.cache_data(ttl=900, show_spinner=False)
def _fetch_group_history_cached(tickers_tuple: tuple, start_date_str: str, mkt_tz: str) -> pd.DataFrame:
    start_ts = pd.to_datetime(start_date_str)
    buffer_date = (start_ts - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    t_list = list(tickers_tuple)
    out = pd.DataFrame()
    try:
        raw = yf.download(t_list, start=buffer_date, auto_adjust=True, progress=False, threads=True)
        out = _extract_yf_field(raw, "Close", t_list, mkt_tz=mkt_tz)
    except Exception:
        out = pd.DataFrame()

    # 单票兜底补偿：防止批量 yf.download 在共享云端 IP 下个别标的限流丢列
    missing = [t for t in t_list if (out.empty or t not in out.columns or out[t].dropna().empty)]
    for t_miss in missing:
        try:
            h_single = yf.Ticker(t_miss).history(start=buffer_date, interval="1d", auto_adjust=True)
            if h_single is not None and not h_single.empty and "Close" in h_single.columns:
                s = pd.to_numeric(h_single["Close"], errors="coerce").dropna()
                if not s.empty:
                    s.index = _to_local_date_index(s.index, mkt_tz=mkt_tz)
                    s = s[~s.index.duplicated(keep="last")].sort_index()
                    if out.empty:
                        out = s.to_frame(name=t_miss)
                    else:
                        out = out.reindex(out.index.union(s.index)).sort_index()
                        out[t_miss] = s
        except Exception:
            pass

    if out.empty or out.dropna(how="all").empty:
        raise RuntimeError("Empty market history; skip caching")
    return out


def _download_group_history(tickers_tuple: tuple, start_date_str: str, mkt_tz: str = "America/New_York"):
    if not tickers_tuple:
        return pd.DataFrame()
    try:
        return _fetch_group_history_cached(tickers_tuple, start_date_str, mkt_tz)
    except Exception:
        return pd.DataFrame()


def _is_closing_dust(prev_sh: float, new_sh: float, px_usd: float = 0.0) -> bool:
    if abs(new_sh) <= 1e-6:
        return True
    is_shrinking_or_crossed = (abs(prev_sh) > 1e-6) and (
        (prev_sh * new_sh < 0) or (abs(new_sh) < abs(prev_sh) - 1e-6)
    )
    if is_shrinking_or_crossed and abs(new_sh) < 0.5:
        if px_usd <= 0 or (abs(new_sh) * px_usd) < 100.0:
            return True
    return False


def get_currently_open_tickers(df_trans: pd.DataFrame) -> list:
    if df_trans is None or df_trans.empty:
        return []
    work = df_trans.copy()
    work["Date_Norm"] = pd.to_datetime(work["Date"], errors="coerce").dt.normalize()
    work["_seq"] = np.arange(len(work))
    work = work.sort_values(["Date_Norm", "_seq"], kind="mergesort")
    net_map = {}
    for _, r in work.iterrows():
        t = str(r["Ticker"])
        a = str(r["Action"]).upper().strip()
        if not t or t == "CASH" or a in ("DEPOSIT", "WITHDRAW"):
            continue
        qty = abs(float(r["Shares"]))
        p_loc = float(r["Price"])
        ccy = get_market_meta(t)["ccy"]
        px_u_est = p_loc / DEFAULT_FX_PER_USD.get(ccy, 1.0) if p_loc > 0 else 0.0
        is_sell = (a == "SELL") or (a != "BUY" and float(r["Shares"]) < 0)
        prev_sh = net_map.get(t, 0.0)
        raw_new = prev_sh + (-qty if is_sell else qty)
        net_map[t] = 0.0 if _is_closing_dust(prev_sh, raw_new, px_u_est) else raw_new
    return sorted([t for t, sh in net_map.items() if abs(sh) > 1e-6])


def _probe_single_live_quote(ticker: str, include_prepost: bool = False):
    t = normalize_ticker(ticker)
    if not t or t == "CASH":
        return None
    meta = get_market_meta(t)
    mkt = meta["market"]
    mkt_tz = _market_tz_for_ticker(t)
    tk = yf.Ticker(t)
    now_mkt = pd.Timestamp.now(tz=mkt_tz)
    mins_now = now_mkt.hour * 60 + now_mkt.minute
    is_wkday = now_mkt.weekday() < 5
    today_mkt_str = f"{now_mkt.year:04d}-{now_mkt.month:02d}-{now_mkt.day:02d}"

    if mkt == "US":
        in_reg_window = is_wkday and (570 <= mins_now <= 975)
    elif mkt == "HK":
        in_reg_window = is_wkday and (570 <= mins_now <= 985)
    else:
        in_reg_window = is_wkday and (565 <= mins_now <= 915)

    use_ext = bool(include_prepost) and (mkt == "US")

    def _read_intraday(iv: str, prepost_flag: bool):
        try:
            h = tk.history(period="5d", interval=iv, prepost=prepost_flag, auto_adjust=True)
            if h is not None and not h.empty and "Close" in h.columns:
                s = pd.to_numeric(h["Close"], errors="coerce").dropna()
                if not s.empty:
                    px = _positive(s.iloc[-1])
                    if px:
                        ts = pd.Timestamp(s.index[-1])
                        loc_ts = ts.tz_convert(mkt_tz) if ts.tzinfo is not None else ts
                        bj_ts = ts.tz_convert("Asia/Shanghai") if ts.tzinfo is not None else ts
                        dt_s = f"{loc_ts.year:04d}-{loc_ts.month:02d}-{loc_ts.day:02d}"
                        bj_s = f"{bj_ts.month:02d}-{bj_ts.day:02d} {bj_ts.hour:02d}:{bj_ts.minute:02d}"
                        bar_mins = loc_ts.hour * 60 + loc_ts.minute
                        if mkt == "US":
                            if 570 <= bar_mins < 960:
                                src = "美股盘中"
                            elif bar_mins < 570:
                                src = "美股盘前" if prepost_flag else "美股收盘"
                            else:
                                src = "美股盘后" if prepost_flag else "美股收盘"
                        else:
                            src = f"{meta['market_cn']}盘中" if in_reg_window else f"{meta['market_cn']}最新"
                        return {
                            "ticker": t,
                            "price": float(px),
                            "mkt_date": dt_s,
                            "source": src,
                            "quote_time_bj": bj_s,
                            "bar_mins": bar_mins,
                        }
        except Exception:
            pass
        return None

    def _read_daily_close():
        try:
            h1d = tk.history(period="10d", interval="1d", prepost=False, auto_adjust=True)
            if h1d is not None and not h1d.empty and "Close" in h1d.columns:
                s1d = pd.to_numeric(h1d["Close"], errors="coerce").dropna()
                if not s1d.empty:
                    px_d = _positive(s1d.iloc[-1])
                    if px_d:
                        ts_d = pd.Timestamp(s1d.index[-1])
                        loc_d = ts_d.tz_convert(mkt_tz) if ts_d.tzinfo is not None else ts_d
                        dt_s = f"{loc_d.year:04d}-{loc_d.month:02d}-{loc_d.day:02d}"
                        return {
                            "ticker": t,
                            "price": float(px_d),
                            "mkt_date": dt_s,
                            "source": f"{meta['market_cn']}盘中" if in_reg_window else f"{meta['market_cn']}收盘",
                            "quote_time_bj": dt_s[5:],
                            "bar_mins": 960,
                        }
        except Exception:
            pass
        return None

    # 1) 美股开启盘前/盘后：优先取 1m 含盘前盘后最新成交；若当日无盘后成交则对齐官方收盘拍卖价
    if use_ext:
        q_ext = _read_intraday("1m", True) or _read_intraday("5m", True)
        if q_ext:
            if 958 <= q_ext["bar_mins"] <= 960:
                q_d = _read_daily_close()
                if q_d and q_d["mkt_date"] >= q_ext["mkt_date"]:
                    return q_d
            return q_ext

    # 2) 常规交易时段盘中：优先取 1m / 5m 实时连续竞价成交
    if in_reg_window:
        q_intra = _read_intraday("1m", False) or _read_intraday("5m", False)
        if q_intra:
            return q_intra

    # 3) 休市 / 收盘后：优先取官方收盘价 (1d)，若刚收盘日线尚未滚动则用当日 1m 收盘兜底
    q_close = _read_daily_close()
    if q_close:
        close_mins = 900 if mkt == "CN" else 960
        if is_wkday and mins_now > close_mins and q_close["mkt_date"] < today_mkt_str:
            q_intra_fb = _read_intraday("1m", False) or _read_intraday("5m", False)
            if q_intra_fb and q_intra_fb["mkt_date"] > q_close["mkt_date"]:
                return q_intra_fb
        return q_close

    q_any = _read_intraday("1m", False) or _read_intraday("5m", False)
    if q_any:
        return q_any

    try:
        fi = tk.fast_info
        fi_px = _positive(getattr(fi, "last_price", None)) or _positive(getattr(fi, "previous_close", None))
        if fi_px:
            ref_dt = now_mkt
            if ref_dt.weekday() == 5:
                ref_dt -= pd.Timedelta(days=1)
            elif ref_dt.weekday() == 6:
                ref_dt -= pd.Timedelta(days=2)
            dt_s = f"{ref_dt.year:04d}-{ref_dt.month:02d}-{ref_dt.day:02d}"
            return {
                "ticker": t,
                "price": float(fi_px),
                "mkt_date": dt_s,
                "source": f"{meta['market_cn']}快照",
                "quote_time_bj": "",
                "bar_mins": 960,
            }
    except Exception:
        pass
    return None


@st.cache_data(ttl=55, show_spinner=False)
def _fetch_live_quotes_cached(tickers_tuple: tuple, include_prepost: bool) -> dict:
    if not tickers_tuple:
        return {}
    results = {}
    max_w = min(6, max(1, len(tickers_tuple)))
    with ThreadPoolExecutor(max_workers=max_w) as pool:
        fut_map = {pool.submit(_probe_single_live_quote, t, include_prepost): t for t in tickers_tuple}
        for fut in as_completed(fut_map):
            t_k = fut_map[fut]
            try:
                res = fut.result()
                if res and res.get("price", 0) > 0:
                    results[t_k] = res
            except Exception:
                pass
    if not results:
        raise RuntimeError("Empty live spot quotes; skip caching")
    bj_now = pd.Timestamp.now(tz="Asia/Shanghai").strftime("%H:%M:%S")
    return {"quotes": results, "synced_at_bj": bj_now}


def fetch_live_spot_quotes(tickers_list: list, include_prepost: bool = False):
    clean_t = tuple(sorted({normalize_ticker(t) for t in tickers_list if t and normalize_ticker(t) != "CASH"}))
    now_s = pd.Timestamp.now(tz="Asia/Shanghai").strftime("%H:%M:%S")
    if not clean_t:
        return {}, now_s
    try:
        payload = _fetch_live_quotes_cached(clean_t, bool(include_prepost))
        return payload.get("quotes", {}), payload.get("synced_at_bj", now_s)
    except Exception:
        return {}, now_s


@st.cache_data(ttl=120, show_spinner=False)
def get_spot_fx_per_usd() -> dict:
    rates = DEFAULT_FX_PER_USD.copy()
    pairs = [("HKD", "USDHKD=X"), ("CNY", "USDCNY=X")]
    for ccy, sym in pairs:
        lo, hi = FX_BOUNDS[ccy]
        val = None
        try:
            tk = yf.Ticker(sym)
            try:
                val = _positive(getattr(tk.fast_info, "last_price", None))
            except Exception:
                val = None
            if not val:
                h = tk.history(period="5d", auto_adjust=True)
                if h is not None and not h.empty:
                    val = _positive(h["Close"].dropna().iloc[-1])
        except Exception:
            val = None
        if val and lo <= val <= hi:
            rates[ccy] = float(val)
    return rates


def get_market_bundle(tickers: list, start_date, open_tickers: list = None, include_prepost: bool = False):
    clean_tickers = sorted({normalize_ticker(t) for t in tickers if t and normalize_ticker(t) != "CASH"} | {"SPY"})
    us_list, hk_list, cn_list = [], [], []
    for t in clean_tickers:
        mkt = get_market_meta(t)["market"]
        if mkt == "HK":
            hk_list.append(t)
        elif mkt == "CN":
            cn_list.append(t)
        else:
            us_list.append(t)

    start_str = str(pd.to_datetime(start_date).date())
    close_parts = []
    live_targets = sorted({normalize_ticker(t) for t in (open_tickers or []) if t and normalize_ticker(t) != "CASH"} | {"SPY"})

    with st.spinner("正在同步实时行情与汇率..."):
        for grp, tz_g in ((us_list, "America/New_York"), (hk_list, "Asia/Hong_Kong"), (cn_list, "Asia/Shanghai")):
            if grp:
                c_df = _download_group_history(tuple(grp), start_str, mkt_tz=tz_g)
                if not c_df.empty:
                    close_parts.append(c_df)

        live_quotes, synced_at_bj = fetch_live_spot_quotes(live_targets, include_prepost=include_prepost)

        fx_df = pd.DataFrame()
        fx_needed = []
        if hk_list:
            fx_needed.append("USDHKD=X")
        if cn_list:
            fx_needed.append("USDCNY=X")
        if fx_needed:
            fx_raw = _download_group_history(tuple(fx_needed), start_str, mkt_tz="Asia/Hong_Kong")
            if not fx_raw.empty:
                fx_df = fx_raw.copy()

    if close_parts:
        merged_close = pd.concat(close_parts, axis=1).sort_index()
        merged_close = merged_close[~merged_close.index.duplicated(keep="last")]
    else:
        merged_close = st.session_state.get("_last_raw_close", pd.DataFrame()).copy()

    # 将 60s 级在途持仓 + SPY 最新实时报价覆盖写入对应交易日，确保终端净值与市价 100% 同步
    if live_quotes:
        for t_q, q_info in live_quotes.items():
            px_q = q_info.get("price")
            dt_q_s = q_info.get("mkt_date")
            if not px_q or px_q <= 0 or not dt_q_s:
                continue
            dt_q = pd.Timestamp(dt_q_s).normalize()
            if merged_close.empty:
                merged_close = pd.DataFrame({t_q: [float(px_q)]}, index=pd.DatetimeIndex([dt_q]))
            else:
                if dt_q not in merged_close.index:
                    merged_close = merged_close.reindex(merged_close.index.union(pd.DatetimeIndex([dt_q]))).sort_index()
                if t_q not in merged_close.columns:
                    merged_close[t_q] = np.nan
                merged_close.loc[merged_close.index >= dt_q, t_q] = np.nan
                merged_close.loc[dt_q, t_q] = float(px_q)

    non_empty = merged_close.dropna(how="all") if not merged_close.empty else pd.DataFrame()
    if not non_empty.empty:
        st.session_state["_last_raw_close"] = non_empty.copy()
        last_real_date = non_empty.index.max()
        daily_idx = pd.date_range(start=non_empty.index.min(), end=last_real_date, freq="D")
        price_data = non_empty.reindex(daily_idx).ffill(limit=12)
        st.session_state["_last_price_data"] = price_data
    else:
        price_data = st.session_state.get("_last_price_data", pd.DataFrame())

    fx_clean = pd.DataFrame(index=price_data.index if not price_data.empty else pd.DatetimeIndex([]))
    spot_fx = get_spot_fx_per_usd()
    for ccy, sym in (("HKD", "USDHKD=X"), ("CNY", "USDCNY=X")):
        lo, hi = FX_BOUNDS[ccy]
        if not fx_df.empty and sym in fx_df.columns and not fx_clean.index.empty:
            s = pd.to_numeric(fx_df[sym], errors="coerce")
            s = s.where((s >= lo) & (s <= hi), np.nan)
            fx_clean[ccy] = s.reindex(fx_clean.index).ffill().bfill().fillna(spot_fx[ccy])
            fx_clean.iloc[-1, fx_clean.columns.get_loc(ccy)] = float(spot_fx[ccy])
        elif not fx_clean.index.empty:
            fx_clean[ccy] = float(spot_fx[ccy])

    return price_data, fx_clean, spot_fx, live_quotes, synced_at_bj


@st.cache_data(ttl=25, show_spinner=False)
def _get_anytime_price_cached(t: str, use_pp: bool):
    q = _probe_single_live_quote(t, include_prepost=use_pp)
    if q and q.get("price", 0) > 0:
        return float(q["price"]), str(q.get("source", "最新成交"))
    raise RuntimeError("No live price; skip caching")


def get_anytime_price(ticker: str, include_prepost: bool = None):
    t = normalize_ticker(ticker)
    if not t or t == "CASH":
        return 1.0, "美元本金"
    use_pp = bool(st.session_state.get("_sx_prepost", False)) if include_prepost is None else bool(include_prepost)
    try:
        return _get_anytime_price_cached(t, use_pp)
    except Exception:
        return 0.0, "手动输入"


# ==========================================
# 6. 基金份额法 (TWR) 净值与精确多币种归因引擎
# ==========================================
def _fx_mult_on_day(ccy: str, d_norm: pd.Timestamp, fx_data: pd.DataFrame, spot_fx: dict) -> float:
    if ccy == "USD":
        return 1.0
    per_usd = spot_fx.get(ccy, DEFAULT_FX_PER_USD.get(ccy, 1.0))
    if fx_data is not None and not fx_data.empty and ccy in fx_data.columns:
        if d_norm in fx_data.index:
            v = fx_data.loc[d_norm, ccy]
            if pd.notna(v) and float(v) > 0:
                per_usd = float(v)
        elif d_norm < fx_data.index[-1]:
            prior = fx_data.index[fx_data.index <= d_norm]
            if not prior.empty:
                v = fx_data.loc[prior[-1], ccy]
                if pd.notna(v) and float(v) > 0:
                    per_usd = float(v)
    return 1.0 / per_usd if per_usd > 0 else 1.0


def _order_priority(row) -> int:
    t = str(row["Ticker"])
    s = float(row["Shares"])
    a = str(row["Action"]).upper().strip()
    if t == "CASH" or a in ("DEPOSIT", "WITHDRAW"):
        if a == "WITHDRAW":
            return 2
        if a == "DEPOSIT":
            return 0
        return 0 if s >= 0 else 2
    return 1


def _classify_trade_effect(prev_sh: float, new_sh: float) -> str:
    if abs(prev_sh) <= 1e-6:
        return "建仓做多" if new_sh > 0 else "建仓做空"
    if prev_sh > 1e-6:
        if new_sh > prev_sh:
            return "加仓多头"
        if new_sh > 1e-6:
            return "减仓多头"
        if abs(new_sh) <= 1e-6:
            return "平多清仓"
        return "反手做空"
    if new_sh < prev_sh:
        return "加仓空头"
    if new_sh < -1e-6:
        return "减仓空头"
    if abs(new_sh) <= 1e-6:
        return "平空清仓"
    return "反手做多"


def round_order_shares(raw_qty: float, round_lot: bool = False, lot_size: int = 100) -> int:
    q = abs(float(raw_qty))
    if q <= 1e-9:
        return 0
    if round_lot and lot_size > 1:
        lots = int((q / float(lot_size)) + 0.5)
        return max(lot_size, lots * lot_size)
    return max(1, int(q + 0.5))


def compute_position_pct_order(
    held_shares: float,
    action_code: str,
    ratio: float,
    round_lot: bool = False,
    lot_size: int = 100,
):
    held_f = float(held_shares)
    act = str(action_code or "BUY").upper().strip()
    r = max(0.0, float(ratio))
    if abs(held_f) <= 1e-6 or r <= 1e-9:
        return 0, act, 0

    is_same_dir = (held_f > 0 and act == "BUY") or (held_f < 0 and act == "SELL")
    held_int = int(held_f + 0.5) if held_f > 0 else -int(abs(held_f) + 0.5)
    held_abs_int = abs(held_int)

    if is_same_dir:
        add_abs = round_order_shares(abs(held_f) * r, round_lot=round_lot, lot_size=lot_size)
        post_int = held_int + (add_abs if act == "BUY" else -add_abs)
        delta = post_int - held_f
        signed_sh = int(round(delta)) if abs(delta - round(delta)) < 1e-6 else delta
        return signed_sh, act, post_int

    if r >= 0.9999:
        delta = -held_f
        signed_sh = int(round(delta)) if abs(delta - round(delta)) < 1e-6 else delta
        eff_act = "SELL" if delta < 0 else "BUY"
        return signed_sh, eff_act, 0

    trim_abs = round_order_shares(abs(held_f) * r, round_lot=round_lot, lot_size=lot_size)
    if trim_abs >= held_abs_int:
        delta = -held_f
        signed_sh = int(round(delta)) if abs(delta - round(delta)) < 1e-6 else delta
        eff_act = "SELL" if delta < 0 else "BUY"
        return signed_sh, eff_act, 0

    rem_abs = held_abs_int - trim_abs
    post_int = rem_abs if held_f > 0 else -rem_abs
    delta = post_int - held_f
    signed_sh = int(round(delta)) if abs(delta - round(delta)) < 1e-6 else delta
    eff_act = "SELL" if delta < 0 else "BUY"
    return signed_sh, eff_act, post_int


def compute_nav_weight_order(
    nav_usd: float,
    px_local: float,
    fx_per_usd: float,
    held_shares: float,
    action_code: str,
    weight_pct: float,
    mode: str = "DELTA",
    round_lot: bool = False,
    lot_size: int = 100,
):
    held_f = float(held_shares)
    held_int = int(held_f + 0.5) if held_f >= 0 else -int(abs(held_f) + 0.5)
    act = str(action_code or "BUY").upper().strip()
    if nav_usd <= 0 or px_local <= 0 or fx_per_usd <= 0:
        return 0, act, held_int

    w_mode = str(mode or "DELTA").upper().strip()
    w_val = float(weight_pct)

    if w_mode == "TARGET":
        if abs(w_val) <= 1e-6:
            if abs(held_f) <= 1e-6:
                return 0, act, 0
            delta = -held_f
            signed_sh = int(round(delta)) if abs(delta - round(delta)) < 1e-6 else delta
            eff_act = "SELL" if delta < 0 else "BUY"
            return signed_sh, eff_act, 0

        raw_target_abs = (nav_usd * (abs(w_val) / 100.0) * fx_per_usd) / px_local
        target_abs_int = round_order_shares(raw_target_abs, round_lot=round_lot, lot_size=lot_size)
        post_int = target_abs_int if w_val > 0 else -target_abs_int
        delta = post_int - held_f
        if abs(delta) < 0.5:
            return 0, act, post_int
        signed_sh = int(round(delta)) if abs(delta - round(delta)) < 1e-6 else delta
        eff_act = "BUY" if delta > 0 else "SELL"
        return signed_sh, eff_act, post_int

    if abs(w_val) <= 1e-9:
        return 0, act, held_int
    raw_delta_abs = (nav_usd * (abs(w_val) / 100.0) * fx_per_usd) / px_local
    delta_abs_int = round_order_shares(raw_delta_abs, round_lot=round_lot, lot_size=lot_size)
    is_reducing = (held_f > 0 and act == "SELL") or (held_f < 0 and act == "BUY")
    if is_reducing and abs(held_int) >= 5 and abs(delta_abs_int - abs(held_int)) <= 1:
        post_int = 0
    else:
        post_int = held_int + (delta_abs_int if act == "BUY" else -delta_abs_int)
    delta = post_int - held_f
    signed_sh = int(round(delta)) if abs(delta - round(delta)) < 1e-6 else delta
    eff_act = "BUY" if delta > 0 else "SELL"
    return signed_sh, eff_act, post_int


def calculate_full_history(df_trans, price_data, fx_data, spot_fx, sys_start_date):
    if df_trans.empty:
        return pd.DataFrame(), {}, pd.DataFrame()

    sys_start_ts = pd.to_datetime(sys_start_date).normalize()
    work = df_trans.copy()
    work["Date_Norm"] = pd.to_datetime(work["Date"]).dt.normalize()
    work["_seq"] = np.arange(len(work))
    work["_prio"] = work.apply(_order_priority, axis=1)
    work = work.sort_values(["Date_Norm", "_prio", "_seq"], kind="mergesort").reset_index(drop=True)

    last_px_day = price_data.index.max() if not price_data.empty else pd.NaT
    last_tx_day = work["Date_Norm"].max() if not work.empty else pd.NaT
    valid_ends = [d for d in (last_px_day, last_tx_day) if pd.notna(d)]
    end_date = max(valid_ends) if valid_ends else pd.Timestamp.today().normalize()
    if end_date < sys_start_ts:
        end_date = sys_start_ts

    full_dates = pd.date_range(start=sys_start_ts, end=end_date, freq="D")
    past_trans = work[work["Date_Norm"] < sys_start_ts]
    curr_trans = work[work["Date_Norm"] >= sys_start_ts]
    trans_grouped = curr_trans.groupby("Date_Norm", sort=False)

    cash_usd = 0.0
    paid_in_usd = 0.0
    units = 0.0
    prev_unit_nav = 1.0
    holdings = {}
    last_px_local = {}
    enriched_tx_rows = []

    def exec_row(row, d_ref, nav_override=None):
        nonlocal cash_usd, paid_in_usd, units, prev_unit_nav
        t = str(row["Ticker"])
        s = float(row["Shares"])
        p_local = float(row["Price"])
        a = str(row["Action"]).upper().strip()
        meta = get_market_meta(t)
        fx_mult = _fx_mult_on_day(meta["ccy"], d_ref, fx_data, spot_fx)

        if t == "CASH" or a in ("DEPOSIT", "WITHDRAW"):
            if a == "WITHDRAW":
                signed_cf = -abs(s)
            elif a == "DEPOSIT":
                signed_cf = abs(s)
            else:
                signed_cf = s
            base_nav = nav_override if (nav_override is not None and nav_override > 0) else prev_unit_nav
            nav_ref = base_nav if base_nav > 0 else 1.0
            if signed_cf >= 0:
                units += signed_cf / nav_ref
            else:
                units = max(0.0, units + signed_cf / nav_ref)
            cash_usd += signed_cf
            paid_in_usd += signed_cf
            enriched_tx_rows.append({
                **row.to_dict(),
                "Action": "WITHDRAW" if signed_cf < 0 else "DEPOSIT",
                "Effect": "资金转入" if signed_cf >= 0 else "资金转出",
                "PostShares": np.nan,
                "Currency": "USD",
                "CurrSym": "$",
                "Market": "资金",
                "MarketCode": "CASH",
                "FX_To_USD": 1.0,
                "Notional_Local": signed_cf,
                "Notional_USD": signed_cf,
            })
            return

        if p_local > 0:
            last_px_local[t] = p_local
        qty = abs(s)
        notional_local = qty * p_local
        notional_usd = notional_local * fx_mult
        p_usd = p_local * fx_mult
        is_sell = (a == "SELL") or (a not in ("BUY",) and s < 0)
        prev_sh = holdings.get(t, 0.0)
        if is_sell:
            cash_usd += notional_usd
            raw_new_sh = prev_sh - qty
            signed_sh = -qty
            signed_usd = notional_usd
        else:
            cash_usd -= notional_usd
            raw_new_sh = prev_sh + qty
            signed_sh = qty
            signed_usd = -notional_usd

        new_sh = 0.0 if _is_closing_dust(prev_sh, raw_new_sh, p_usd) else raw_new_sh
        holdings[t] = new_sh

        effect_lbl = _classify_trade_effect(prev_sh, new_sh)
        enriched_tx_rows.append({
            **row.to_dict(),
            "Shares": signed_sh,
            "Action": "SELL" if is_sell else "BUY",
            "Effect": effect_lbl,
            "PostShares": 0.0 if abs(new_sh) <= 1e-6 else new_sh,
            "Currency": meta["ccy"],
            "CurrSym": meta["sym"],
            "Market": meta["market_cn"],
            "MarketCode": meta["market"],
            "FX_To_USD": fx_mult,
            "Notional_Local": signed_sh * p_local,
            "Notional_USD": -signed_usd,
        })

    for _, r in past_trans.iterrows():
        exec_row(r, r["Date_Norm"])

    first_valid_px = {}
    last_valid_px = {}
    if not price_data.empty:
        for col_c in price_data.columns:
            fv = price_data[col_c].first_valid_index()
            lv = price_data[col_c].last_valid_index()
            if fv is not None:
                first_valid_px[col_c] = fv
                last_valid_px[col_c] = lv

    nav_rows = []
    daily_snapshots = {}

    for d in full_dates:
        d_norm = d.normalize()
        day_grp = trans_grouped.get_group(d_norm) if d_norm in trans_grouped.groups else None

        # 1) 日初申购 (DEPOSIT) 与日内股票成交 (BUY / SELL)
        if day_grp is not None:
            for _, r in day_grp[day_grp["_prio"] < 2].iterrows():
                exec_row(r, d_norm)

        # 2) 日终盯市估值 (Mark-to-Market)
        stale_set = set()
        if not price_data.empty and d_norm in price_data.index:
            px_row = price_data.loc[d_norm]
            if isinstance(px_row, pd.Series):
                for t_px, p_val in px_row.items():
                    if pd.notna(p_val) and float(p_val) > 0:
                        last_px_local[t_px] = float(p_val)

        mkt_val_usd = 0.0
        long_mv_usd = 0.0
        short_mv_usd = 0.0
        pos_usd_map = {}
        pos_local_px = {}
        fx_today = {
            "USD": 1.0,
            "HKD": _fx_mult_on_day("HKD", d_norm, fx_data, spot_fx),
            "CNY": _fx_mult_on_day("CNY", d_norm, fx_data, spot_fx),
        }

        for t_h, sh in list(holdings.items()):
            if abs(sh) <= 1e-6:
                holdings[t_h] = 0.0
                continue
            p_loc = last_px_local.get(t_h)
            if p_loc is None or p_loc <= 0:
                continue
            fv_t = first_valid_px.get(t_h)
            lv_t = last_valid_px.get(t_h)
            is_px_missing = (
                fv_t is None
                or d_norm < fv_t
                or (d_norm in price_data.index and pd.isna(price_data.loc[d_norm, t_h]))
                or (d_norm not in price_data.index and (lv_t is None or (d_norm - lv_t).days > 12))
            )
            if is_px_missing:
                stale_set.add(t_h)
            ccy = get_market_meta(t_h)["ccy"]
            mv_u = sh * p_loc * fx_today[ccy]
            pos_usd_map[t_h] = mv_u
            pos_local_px[t_h] = p_loc
            mkt_val_usd += mv_u
            if mv_u >= 0:
                long_mv_usd += mv_u
            else:
                short_mv_usd += abs(mv_u)

        pre_withdraw_assets = cash_usd + mkt_val_usd
        if units > 1e-9:
            unit_nav = pre_withdraw_assets / units
            if unit_nav > 0:
                prev_unit_nav = unit_nav
        else:
            unit_nav = prev_unit_nav

        # 3) 日终赎回 (WITHDRAW)：按当日收盘单位净值注销份额，确保出金日 TWR 净值零扭曲
        if day_grp is not None:
            for _, r in day_grp[day_grp["_prio"] == 2].iterrows():
                exec_row(r, d_norm, nav_override=unit_nav)

        total_assets = cash_usd + mkt_val_usd
        cum_pnl = total_assets - paid_in_usd
        spy_val = last_px_local.get("SPY", np.nan)

        daily_snapshots[d_norm] = {
            "holdings": {k: v for k, v in holdings.items() if abs(v) > 1e-6},
            "pos_usd": pos_usd_map,
            "pos_local_px": pos_local_px,
            "fx_to_usd": fx_today,
            "stale_tickers": stale_set,
            "cash_usd": cash_usd,
            "paid_in_usd": paid_in_usd,
            "total_assets": total_assets,
            "unit_nav": unit_nav,
            "units": units,
        }
        nav_rows.append({
            "Date": d_norm,
            "Total Assets": total_assets,
            "Unit NAV": unit_nav,
            "Paid In": paid_in_usd,
            "Cumulative PnL": cum_pnl,
            "Cash": cash_usd,
            "Market Value": mkt_val_usd,
            "Long MV": long_mv_usd,
            "Short MV": short_mv_usd,
            "SPY": spy_val,
        })

    df_nav = pd.DataFrame(nav_rows)
    if not df_nav.empty:
        df_nav = df_nav.set_index("Date")
    df_tx_enriched = pd.DataFrame(enriched_tx_rows)
    return df_nav, daily_snapshots, df_tx_enriched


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
# 7. 高定原生 HTML 台账渲染器（零空行 / 完整转义）
# ==========================================
def render_holdings_html_table(rows_list: list) -> str:
    if not rows_list:
        return ""
    max_abs_w = max((abs(float(r["Pct"])) for r in rows_list), default=1.0)
    max_abs_w = max(max_abs_w, 1.0)
    parts = [
        '<div class="sx-tbl-wrap"><table class="sx-tbl"><thead><tr>',
        '<th>证券标的</th><th>方向</th><th class="num">持仓数量</th>',
        '<th class="num">成本 → 现价 (原币)</th><th class="num">市值 (USD)</th>',
        '<th class="num">净值权重</th><th class="num">未实现盈亏</th><th>投研逻辑 / 备注</th>',
        '</tr></thead><tbody>',
    ]
    for r in rows_list:
        tkr = r["Ticker"]
        m_code = r["MarketCode"]
        meta = get_market_meta(tkr)
        b_mkt = f'<span class="sx-badge {meta["b_cls"]}">{h_esc(m_code)}</span>'
        tp = r["Type"]
        if tp == "多头":
            b_side = '<span class="sx-badge sx-b-long">多头</span>'
            bar_col = C_EXP_LONG
        elif tp == "空头":
            b_side = '<span class="sx-badge sx-b-short">空头</span>'
            bar_col = C_EXP_SHORT
        else:
            b_side = '<span class="sx-badge sx-b-cash">现金</span>'
            bar_col = C_EXP_CASH

        px_dec = 3 if m_code == "HK" else 2
        sym = h_esc(r["CurrSym"])
        if tkr == "CASH":
            px_html = '<span style="color:#8A877E;">1.00 (USD)</span>'
            sh_html = "—"
        else:
            sh_html = fmt_shares(r["Shares"])
            cur_s = f'{sym}{r["LocalPx"]:,.{px_dec}f}'
            q_tip = h_esc(r.get("QuoteTip", ""))
            tip_attr = f' title="{q_tip}"' if q_tip else ""
            if r.get("VWAP") is not None:
                vw_s = f'{sym}{r["VWAP"]:,.{px_dec}f}'
                px_html = f'<span style="color:#8A877E;">{vw_s} →</span> <b{tip_attr}>{cur_s}</b>'
            else:
                px_html = f'<b{tip_attr}>{cur_s}</b>'

        mv_html = fmt_money_html(r["Value"], 0, "$", signed=False)
        w_val = float(r["Pct"])
        bar_w = min(100.0, abs(w_val) / max_abs_w * 100.0)
        w_html = (
            f'<span class="sx-w-cell"><span>{fmt_pct(w_val, 1, signed=True)}</span>'
            f'<span class="sx-w-track"><span class="sx-w-fill" style="width:{bar_w:.1f}%;background:{bar_col};display:block;"></span></span></span>'
        )

        pnl_u = r.get("PnL_USD")
        pnl_p = r.get("PnL_Pct")
        if pnl_u is None or pd.isna(pnl_u):
            pnl_html = '<span style="color:#8A877E;">—</span>'
        else:
            p_col = color_for_pnl(pnl_u)
            p_cls = pill_cls_for_pnl(pnl_p)
            pnl_html = (
                f'<span style="color:{p_col};font-weight:600;">{fmt_signed_money(pnl_u, 0)}</span>'
                f' &nbsp;<span class="sx-pill {p_cls}" style="padding:1px 7px;font-size:0.72rem;">{fmt_pct(pnl_p, 1, signed=True)}</span>'
            )

        note_html = fmt_thesis_html(r.get("Thesis", ""))
        parts.append(
            f'<tr>'
            f'<td><span class="sx-tkr-cell"><span class="sx-tkr-code">{h_esc(tkr)}</span>{b_mkt}</span></td>'
            f'<td>{b_side}</td>'
            f'<td class="num">{sh_html}</td>'
            f'<td class="num">{px_html}</td>'
            f'<td class="num" style="font-weight:600;">{mv_html}</td>'
            f'<td class="num">{w_html}</td>'
            f'<td class="num" style="white-space:nowrap;">{pnl_html}</td>'
            f'<td class="sx-thesis">{note_html}</td>'
            f'</tr>'
        )
    parts.append('</tbody></table></div>')
    return "".join(parts)


def render_attribution_html_table(df_attr: pd.DataFrame) -> str:
    if df_attr is None or df_attr.empty:
        return ""
    max_abs_c = max(float(df_attr["贡献%"].abs().max()), 0.5)
    parts = [
        '<div class="sx-tbl-wrap sx-tbl-scroll"><table class="sx-tbl"><thead><tr>',
        '<th>证券标的</th><th>期末状态</th><th class="num">区间净盈亏 (USD)</th>',
        '<th class="num">组合净值贡献</th><th class="num">单票资本回报</th>',
        '<th class="num">期末持仓</th><th class="num">期末市值 (USD)</th>',
        '</tr></thead><tbody>',
    ]
    for _, r in df_attr.iterrows():
        tkr = r["代码"]
        meta = get_market_meta(tkr)
        b_mkt = f'<span class="sx-badge {meta["b_cls"]}">{h_esc(r["市场码"])}</span>'
        st_lbl = r["类型"]
        if st_lbl == "多头":
            b_st = '<span class="sx-badge sx-b-long">在途多头</span>'
        elif st_lbl == "空头":
            b_st = '<span class="sx-badge sx-b-short">在途空头</span>'
        else:
            b_st = '<span class="sx-badge sx-b-cash">已平仓</span>'

        pnl_v = float(r["总盈亏"])
        c_v = float(r["贡献%"])
        roi_v = float(r["资本收益率%"])
        p_col = color_for_pnl(pnl_v)
        bar_w = min(100.0, abs(c_v) / max_abs_c * 100.0)
        bar_c = C_POS if c_v >= 0 else C_NEG

        qty_v = float(r["当前持仓"])
        mv_v = float(r["当前市值"])
        qty_s = "—" if abs(qty_v) < 0.5 else fmt_shares(qty_v)
        mv_s = "—" if abs(mv_v) < 1.0 else fmt_money_html(mv_v, 0, "$")

        parts.append(
            f'<tr>'
            f'<td><span class="sx-tkr-cell"><span class="sx-tkr-code">{h_esc(tkr)}</span>{b_mkt}</span></td>'
            f'<td>{b_st}</td>'
            f'<td class="num" style="color:{p_col};font-weight:600;">{fmt_signed_money(pnl_v, 0)}</td>'
            f'<td class="num"><span class="sx-w-cell"><span style="color:{p_col};">{fmt_pct(c_v, 2, signed=True)}</span>'
            f'<span class="sx-w-track"><span class="sx-w-fill" style="width:{bar_w:.1f}%;background:{bar_c};display:block;"></span></span></span></td>'
            f'<td class="num" style="color:{color_for_pnl(roi_v)};">{fmt_pct(roi_v, 1, signed=True)}</td>'
            f'<td class="num">{qty_s}</td>'
            f'<td class="num">{mv_s}</td>'
            f'</tr>'
        )
    parts.append('</tbody></table></div>')
    return "".join(parts)


def render_blotter_html_table(display_df: pd.DataFrame) -> str:
    if display_df is None or display_df.empty:
        return ""
    parts = [
        '<div class="sx-tbl-wrap sx-tbl-scroll"><table class="sx-tbl"><thead><tr>',
        '<th>日期</th><th>证券标的</th><th>交易动作</th>',
        '<th class="num">成交数量</th><th class="num">成交价 (原币)</th>',
        '<th class="num">成交额 (USD)</th><th class="num">交易后持仓</th>',
        '<th>投资逻辑 / 备注</th>',
        '</tr></thead><tbody>',
    ]
    for _, r in display_df.iterrows():
        dt_s = r["Date_Norm"].strftime("%Y-%m-%d")
        tkr = str(r["Ticker"])
        meta = get_market_meta(tkr)
        m_code = r.get("MarketCode", meta["market"])
        b_mkt = f'<span class="sx-badge {meta["b_cls"]}">{h_esc(m_code)}</span>'
        eff_html = badge_for_effect(r.get("Effect", r["Action"]))

        if tkr == "CASH":
            sh_s = "—"
            px_s = "—"
            post_s = "—"
        else:
            sh_s = fmt_shares(r["Shares"])
            px_dec = 3 if tkr.endswith(".HK") else 2
            px_s = f'{h_esc(r["CurrSym"])}{float(r["Price"]):,.{px_dec}f}'
            ps = r.get("PostShares", np.nan)
            if pd.isna(ps):
                post_s = "—"
            elif abs(float(ps)) <= 1e-6:
                post_s = '<span class="sx-badge sx-b-cash">已平仓</span>'
            else:
                post_s = fmt_shares(ps)

        notional_u = float(r["Notional_USD"])
        rsn_html = fmt_thesis_html(r.get("Reason", ""))

        parts.append(
            f'<tr>'
            f'<td style="color:#6E6B63;white-space:nowrap;font-family:JetBrains Mono,Inter,monospace;font-size:0.78rem;">{dt_s}</td>'
            f'<td><span class="sx-tkr-cell"><span class="sx-tkr-code">{h_esc(tkr)}</span>{b_mkt}</span></td>'
            f'<td>{eff_html}</td>'
            f'<td class="num">{sh_s}</td>'
            f'<td class="num">{px_s}</td>'
            f'<td class="num" style="font-weight:600;">{fmt_signed_money(notional_u, 0)}</td>'
            f'<td class="num">{post_s}</td>'
            f'<td class="sx-thesis">{rsn_html}</td>'
            f'</tr>'
        )
    parts.append('</tbody></table></div>')
    return "".join(parts)


def resolve_holdings_thesis_targets(df_tx_enriched: pd.DataFrame, as_of_ts):
    latest_reason_map = {}
    campaign_map = {}
    if df_tx_enriched is None or df_tx_enriched.empty:
        return latest_reason_map, campaign_map

    sub = df_tx_enriched[
        (df_tx_enriched["Date_Norm"] <= as_of_ts) & (df_tx_enriched["Ticker"] != "CASH")
    ]
    for _, r_tx in sub.iterrows():
        t_r = str(r_tx["Ticker"])
        rid = int(r_tx["_row_id"])
        ps_r = r_tx.get("PostShares", np.nan)
        eff_r = str(r_tx.get("Effect", "") or "")
        if (not pd.isna(ps_r)) and (abs(float(ps_r)) <= 1e-6):
            latest_reason_map.pop(t_r, None)
            campaign_map.pop(t_r, None)
            continue

        if ("反手" in eff_r) or (t_r not in campaign_map):
            latest_reason_map.pop(t_r, None)
            campaign_map[t_r] = {
                "all_rids": [rid],
                "source_rid": None,
                "entry_rid": rid,
            }
        else:
            campaign_map[t_r]["all_rids"].append(rid)
            if campaign_map[t_r]["entry_rid"] is None and ("建仓" in eff_r or "加仓" in eff_r):
                campaign_map[t_r]["entry_rid"] = rid

        txt_r = str(r_tx.get("Reason", "") or "").strip()
        if txt_r:
            latest_reason_map[t_r] = txt_r
            campaign_map[t_r]["source_rid"] = rid

    return latest_reason_map, campaign_map


def plan_holdings_thesis_patches(submitted_map: dict, current_reason_map: dict, campaign_map: dict):
    updates_by_rid = {}
    changed_tickers = []
    for tkr, raw_new in submitted_map.items():
        new_txt = str(raw_new if raw_new is not None else "").replace("\r\n", "\n").replace("\r", "\n").strip()
        old_txt = str(current_reason_map.get(tkr, "") or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if new_txt == old_txt:
            continue
        c_info = campaign_map.get(tkr)
        if not c_info or not c_info.get("all_rids"):
            continue
        changed_tickers.append(tkr)
        if new_txt:
            target_rid = c_info.get("source_rid")
            if target_rid is None:
                target_rid = c_info.get("entry_rid")
            if target_rid is None:
                target_rid = c_info["all_rids"][-1]
            updates_by_rid[int(target_rid)] = {"Reason": new_txt}
        else:
            for rid in c_info["all_rids"]:
                updates_by_rid[int(rid)] = {"Reason": ""}
    return updates_by_rid, changed_tickers


def plan_blotter_edits(edited_df: pd.DataFrame, orig_by_rid: dict):
    updates_by_rid = {}
    delete_rids = set()
    errors = []
    if edited_df is None or edited_df.empty:
        return updates_by_rid, delete_rids, errors

    for rid_raw, erow in edited_df.iterrows():
        rid = int(rid_raw)
        orig = orig_by_rid.get(rid)
        if orig is None:
            continue

        del_val = erow.get("删除", False)
        if (not pd.isna(del_val)) and bool(del_val):
            delete_rids.add(rid)
            continue

        dt_ts = pd.to_datetime(erow.get("日期"), errors="coerce")
        if pd.isna(dt_ts):
            errors.append(f"原记录 {orig['Date']} · {orig['Ticker']}：日期不能为空或格式无效。")
            continue
        new_dt_s = dt_ts.strftime("%Y-%m-%d")

        raw_act = str(erow.get("指令") or "").strip().upper()
        if raw_act not in ("BUY", "SELL", "DEPOSIT", "WITHDRAW"):
            errors.append(f"{new_dt_s} · {orig['Ticker']}：交易指令无效。")
            continue

        raw_tkr_in = "" if pd.isna(erow.get("代码")) else str(erow.get("代码")).strip()
        if raw_act in ("DEPOSIT", "WITHDRAW"):
            new_tkr = "CASH"
        else:
            new_tkr = normalize_ticker(raw_tkr_in, "AUTO")
            if not new_tkr:
                errors.append(f"{new_dt_s}：证券代码不能为空。")
                continue
            if new_tkr == "CASH":
                raw_act = "DEPOSIT" if raw_act == "BUY" else "WITHDRAW"

        raw_qty = pd.to_numeric(erow.get("数量 / 本金"), errors="coerce")
        if pd.isna(raw_qty) or float(raw_qty) <= 0:
            errors.append(f"{new_dt_s} · {new_tkr}：数量 / 本金须大于 0。")
            continue

        if new_tkr == "CASH":
            raw_px_f = 1.0
        else:
            raw_px = pd.to_numeric(erow.get("成交价 (原币)"), errors="coerce")
            if pd.isna(raw_px) or float(raw_px) <= 0:
                errors.append(f"{new_dt_s} · {new_tkr}：成交价须大于 0。")
                continue
            raw_px_f = float(raw_px)

        raw_rsn_val = erow.get("投资逻辑 / 备注", "")
        new_rsn = "" if pd.isna(raw_rsn_val) else str(raw_rsn_val).replace("\r\n", "\n").replace("\r", "\n").strip()
        orig_rsn = str(orig["Reason"] or "").replace("\r\n", "\n").replace("\r", "\n").strip()

        orig_abs_sh = abs(float(orig["Shares"]))
        qty_changed = abs(float(raw_qty) - orig_abs_sh) > 1e-6
        if qty_changed and new_tkr != "CASH":
            eff_abs_sh = float(max(1, int(float(raw_qty) + 0.5)))
        else:
            eff_abs_sh = float(raw_qty) if qty_changed else orig_abs_sh
        new_sh = -eff_abs_sh if raw_act in ("SELL", "WITHDRAW") else eff_abs_sh

        orig_px = float(orig["Price"])
        if new_tkr == "CASH":
            new_px = orig_px if orig["Ticker"] == "CASH" else 1.0
        else:
            px_changed = abs(raw_px_f - orig_px) > 1e-6
            new_px = raw_px_f if px_changed else orig_px

        patch = {}
        if new_dt_s != orig["Date"]:
            patch["Date"] = new_dt_s
        if new_tkr != orig["Ticker"]:
            patch["Ticker"] = new_tkr
        if raw_act != orig["Action"]:
            patch["Action"] = raw_act
        if abs(new_sh - float(orig["Shares"])) > 1e-6:
            patch["Shares"] = int(round(new_sh)) if new_tkr != "CASH" else float(new_sh)
        if abs(new_px - orig_px) > 1e-6:
            patch["Price"] = float(new_px)
        if new_rsn != orig_rsn:
            patch["Reason"] = new_rsn

        if patch:
            updates_by_rid[rid] = patch

    return updates_by_rid, delete_rids, errors


# ==========================================
# 8. 初始化数据与净值序列
# ==========================================
df_trans = load_data()
if not df_trans.empty:
    min_db_date = df_trans["Date"].min().date()
    st.session_state["sys_start_date"] = min_db_date
else:
    st.session_state["sys_start_date"] = date.today()

_use_prepost_quotes = bool(st.session_state.get("_sx_prepost", False))
if not df_trans.empty:
    stock_tickers = df_trans[df_trans["Ticker"] != "CASH"]["Ticker"].unique().tolist()
    active_open_tkrs = get_currently_open_tickers(df_trans)
    price_data, fx_data, spot_fx, live_quotes_map, quotes_synced_bj = get_market_bundle(
        stock_tickers,
        st.session_state["sys_start_date"],
        open_tickers=active_open_tkrs,
        include_prepost=_use_prepost_quotes,
    )
    df_nav_full, daily_snapshots, df_tx_enriched = calculate_full_history(
        df_trans, price_data, fx_data, spot_fx, st.session_state["sys_start_date"]
    )
    vwap_live_map = calculate_vwap_cost_basis(df_tx_enriched)
else:
    price_data = pd.DataFrame()
    fx_data = pd.DataFrame()
    spot_fx = get_spot_fx_per_usd()
    live_quotes_map = {}
    quotes_synced_bj = pd.Timestamp.now(tz="Asia/Shanghai").strftime("%H:%M:%S")
    df_nav_full = pd.DataFrame()
    daily_snapshots = {}
    df_tx_enriched = pd.DataFrame()
    vwap_live_map = {}


# ==========================================
# 9. 侧边栏：极简静奢交易台 (Trading Console)
# ==========================================
with st.sidebar:
    st.markdown(
        '<div class="sx-desk-hdr">'
        '<span class="sx-monogram">SX</span>'
        '<div><div class="sx-desk-eyebrow">SONGXI TRADING DESK</div>'
        '<div class="sx-desk-title">松熙 · 交易台</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    if not df_nav_full.empty and daily_snapshots:
        latest_snap_date = max(daily_snapshots.keys())
        latest_snap = daily_snapshots[latest_snap_date]
        current_nav = float(latest_snap["total_assets"])
        current_cash_balance = float(latest_snap["cash_usd"])
        current_holdings = latest_snap["holdings"]
        current_pos_usd = latest_snap["pos_usd"]
    else:
        current_nav = 0.0
        current_cash_balance = 0.0
        current_holdings = {}
        current_pos_usd = {}

    open_book = []
    n_open_long = 0
    n_open_short = 0
    long_mv_desk = 0.0
    short_mv_desk = 0.0
    if current_holdings:
        latest_local_px_map = latest_snap.get("pos_local_px", {}) if not df_nav_full.empty and daily_snapshots else {}
        for tkr, sh in current_holdings.items():
            mv_u = float(current_pos_usd.get(tkr, 0.0))
            if abs(sh) < 0.5 and abs(mv_u) < 100.0:
                continue
            w = (mv_u / current_nav * 100.0) if abs(current_nav) > 1e-6 else 0.0
            m_info = get_market_meta(tkr)
            if sh > 0:
                n_open_long += 1
                long_mv_desk += mv_u
            else:
                n_open_short += 1
                short_mv_desk += abs(mv_u)
            open_book.append({
                "Ticker": tkr,
                "Shares": float(sh),
                "MV_USD": mv_u,
                "Weight": w,
                "LastLocalPx": float(latest_local_px_map.get(tkr, 0.0)),
                "Meta": m_info,
            })
        open_book.sort(key=lambda x: abs(x["Weight"]), reverse=True)

    if current_nav > 0 or open_book:
        desk_cash_pct = (current_cash_balance / current_nav * 100.0) if abs(current_nav) > 1e-6 else 0.0
        desk_net_pct = ((long_mv_desk - short_mv_desk) / current_nav * 100.0) if abs(current_nav) > 1e-6 else 0.0
        desk_gross_pct = ((long_mv_desk + short_mv_desk) / current_nav * 100.0) if abs(current_nav) > 1e-6 else 0.0
        cash_tag_lbl = "融资负债" if current_cash_balance < -0.5 else "可用现金"
        st.markdown(
            f'<div class="sx-desk-acct">'
            f'<div><div class="sx-desk-acct-k">净资产</div><div class="sx-desk-acct-v">{fmt_money(current_nav)}</div></div>'
            f'<div><div class="sx-desk-acct-k">{cash_tag_lbl} ({desk_cash_pct:+.1f}%)</div><div class="sx-desk-acct-v">{fmt_money(current_cash_balance)}</div></div>'
            f'<div><div class="sx-desk-acct-k">在途头寸</div><div class="sx-desk-acct-v">{n_open_long} 多 · {n_open_short} 空</div></div>'
            f'<div><div class="sx-desk-acct-k">净 / 毛敞口</div><div class="sx-desk-acct-v">{desk_net_pct:+.0f}% / {desk_gross_pct:.0f}%</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    if st.button("↻ 同步行情与云端账本", use_container_width=True):
        load_data.clear()
        _fetch_group_history_cached.clear()
        _fetch_live_quotes_cached.clear()
        get_spot_fx_per_usd.clear()
        _get_anytime_price_cached.clear()
        st.session_state.pop("_last_price_data", None)
        st.session_state.pop("_last_raw_close", None)
        queue_toast("已强制刷新最新实时股价、汇率与云端账本")
        st.rerun()

    _tg_fn = getattr(st, "toggle", st.checkbox)
    sg_c1, sg_c2 = st.columns(2)
    with sg_c1:
        auto_refresh_on = _tg_fn("60s 自动刷新", value=True, key="_sx_auto_refresh")
    with sg_c2:
        _tg_fn("美股盘前/盘后", value=False, key="_sx_prepost")

    configured_pin = _get_configured_pin()
    desk_unlocked = True
    if configured_pin and not st.session_state.get("_desk_pin_ok", False):
        desk_unlocked = False
        with st.container(border=True):
            st.markdown("**工作台已锁定**")
            pin_in = st.text_input("输入管理口令解锁", type="password", key="_pin_entry")
            if st.button("解锁", use_container_width=True):
                if pin_in == configured_pin:
                    st.session_state["_desk_pin_ok"] = True
                    st.rerun()
                else:
                    st.error("口令不正确")

    if desk_unlocked:
        desk_mode = ui_segmented(
            "交易模式",
            ["常规下单", "比例减仓 / 清仓"],
            default="常规下单",
            key="_sx_desk_mode",
        )

        if desk_mode == "比例减仓 / 清仓":
            with st.container(border=True):
                if not open_book:
                    st.info("当前暂无在途持仓。")
                else:
                    close_date = st.date_input("执行日期", date.today(), key="_close_date_in")
                    valid_close_tkrs = [p["Ticker"] for p in open_book]
                    book_map = {p["Ticker"]: p for p in open_book}

                    if st.session_state.pop("_reset_close_sel", False) or ("_close_sel_tkrs" not in st.session_state):
                        st.session_state["_close_sel_tkrs"] = []
                    else:
                        st.session_state["_close_sel_tkrs"] = [
                            x for x in st.session_state["_close_sel_tkrs"] if x in valid_close_tkrs
                        ]

                    qb1, qb2, qb3, qb4 = st.columns(4)
                    if qb1.button("全选", use_container_width=True, key="_qb_all"):
                        st.session_state["_close_sel_tkrs"] = list(valid_close_tkrs)
                    if qb2.button("全选多", use_container_width=True, key="_qb_long"):
                        st.session_state["_close_sel_tkrs"] = [p["Ticker"] for p in open_book if p["Shares"] > 0]
                    if qb3.button("全选空", use_container_width=True, key="_qb_short"):
                        st.session_state["_close_sel_tkrs"] = [p["Ticker"] for p in open_book if p["Shares"] < 0]
                    if qb4.button("清空", use_container_width=True, key="_qb_none"):
                        st.session_state["_close_sel_tkrs"] = []

                    def _fmt_close_opt(tkr_opt: str) -> str:
                        item = book_map[tkr_opt]
                        sh_v = item["Shares"]
                        act_tag = "多" if sh_v > 0 else "空"
                        return f"{tkr_opt} · {act_tag} {fmt_shares(abs(sh_v))}股 ({item['Weight']:+.1f}%)"

                    sel_close_tkrs = st.multiselect(
                        "选择调仓标的",
                        options=valid_close_tkrs,
                        format_func=_fmt_close_opt,
                        placeholder="选择单只或多只持仓...",
                        key="_close_sel_tkrs",
                    )

                    _BATCH_RATIOS = ["100% 清仓", "75%", "50%", "1/3", "25%", "自定义"]
                    trim_choice = ui_pills(
                        "减仓比例",
                        _BATCH_RATIOS,
                        default="100% 清仓",
                        key="_sx_batch_trim_pill",
                    )
                    if trim_choice == "自定义":
                        custom_trim_pct = st.number_input(
                            "自定义减仓比例 (%，自动取整股)",
                            min_value=1.0,
                            max_value=100.0,
                            value=30.0,
                            step=5.0,
                            key="_sx_batch_trim_custom",
                        )
                        trim_ratio = custom_trim_pct / 100.0
                        trim_lbl = f"{custom_trim_pct:g}%"
                    elif trim_choice == "100% 清仓":
                        trim_ratio = 1.0
                        trim_lbl = "100%"
                    elif trim_choice == "1/3":
                        trim_ratio = 1.0 / 3.0
                        trim_lbl = "1/3"
                    else:
                        trim_ratio = float(trim_choice.rstrip("%")) / 100.0
                        trim_lbl = trim_choice

                    if sel_close_tkrs:
                        has_hk_sel = any(book_map[t]["Meta"]["market"] == "HK" for t in sel_close_tkrs)
                        has_lot_mkt = any(book_map[t]["Meta"]["market"] in ("HK", "CN") for t in sel_close_tkrs)
                        batch_round_lot = False
                        if has_lot_mkt and trim_ratio < 0.9999:
                            batch_round_lot = st.checkbox(
                                "港股 / A股按 100 股整手取整",
                                value=False,
                                key="_sx_batch_lot_chk",
                            )

                        init_rows = []
                        exact_sh_lookup = {}
                        post_sh_lookup = {}
                        for tkr_c in sel_close_tkrs:
                            b_item = book_map[tkr_c]
                            sh_held = b_item["Shares"]
                            m_c = b_item["Meta"]
                            live_p, _ = get_anytime_price(tkr_c)
                            ref_p = live_p if live_p > 0 else b_item["LastLocalPx"]
                            tgt_act = "SELL" if sh_held > 0 else "BUY"
                            use_lot_c = batch_round_lot and (m_c["market"] in ("HK", "CN"))
                            close_sh, _, post_sh_c = compute_position_pct_order(
                                sh_held,
                                tgt_act,
                                trim_ratio,
                                round_lot=use_lot_c,
                            )
                            exact_sh_lookup[tkr_c] = close_sh
                            post_sh_lookup[tkr_c] = post_sh_c
                            if post_sh_c == 0:
                                op_lbl_c = "平多" if sh_held > 0 else "平空"
                            else:
                                op_lbl_c = "减多" if sh_held > 0 else "减空"
                            init_rows.append({
                                "代码": tkr_c,
                                "操作": op_lbl_c,
                                "调仓股数": int(round(close_sh)),
                                "剩余": int(post_sh_c),
                                "成交价": float(round(ref_p, 3 if m_c["market"] == "HK" else 2)),
                            })

                        ed_key = (
                            f"_close_ed_{round(trim_ratio, 4):.4f}_{int(batch_round_lot)}_"
                            + "_".join(sorted(sel_close_tkrs))
                        )
                        st.caption("股数已自动四舍五入取整，双击「成交价」可按实际成交修改：")
                        edited_close_df = st.data_editor(
                            pd.DataFrame(init_rows),
                            hide_index=True,
                            use_container_width=True,
                            disabled=["代码", "操作", "调仓股数", "剩余"],
                            column_config={
                                "代码": st.column_config.TextColumn("代码", width="small"),
                                "操作": st.column_config.TextColumn("方向", width="small"),
                                "调仓股数": st.column_config.NumberColumn("调仓(整股)", format="%+d"),
                                "剩余": st.column_config.NumberColumn("剩余", format="%d"),
                                "成交价": st.column_config.NumberColumn(
                                    "成交价",
                                    min_value=0.0,
                                    step=0.001 if has_hk_sel else 0.01,
                                    format="%.3f" if has_hk_sel else "%.2f",
                                ),
                            },
                            key=ed_key,
                        )

                        net_cash_delta = 0.0
                        est_realized_pnl_usd = 0.0
                        has_vwap_ref = False
                        invalid_px_tkrs = []
                        batch_payload = []
                        close_note = st.text_input(
                            "调仓备注 (可选)",
                            value="",
                            placeholder="如：止盈 / 控敞口按比例减仓...",
                            key="_close_reason_in",
                        )

                        for _, erow in edited_close_df.iterrows():
                            t_c = str(erow["代码"])
                            px_c = float(erow["成交价"]) if pd.notna(erow["成交价"]) else 0.0
                            if px_c <= 0:
                                invalid_px_tkrs.append(t_c)
                            sh_close_exact = exact_sh_lookup[t_c]
                            if abs(sh_close_exact) <= 1e-9:
                                continue
                            post_c = post_sh_lookup[t_c]
                            sh_delta_cash_dir = -sh_close_exact
                            ccy_c = book_map[t_c]["Meta"]["ccy"]
                            fx_per_u = float(spot_fx.get(ccy_c, 1.0))
                            fx_m_c = 1.0 / fx_per_u if fx_per_u > 0 else 1.0
                            px_usd_c = px_c * fx_m_c
                            net_cash_delta += sh_delta_cash_dir * px_usd_c

                            vw_info = vwap_live_map.get(t_c)
                            if vw_info and px_c > 0:
                                has_vwap_ref = True
                                vw_u = float(vw_info["vwap_usd"])
                                if sh_delta_cash_dir > 0:
                                    est_realized_pnl_usd += (px_usd_c - vw_u) * abs(sh_close_exact)
                                else:
                                    est_realized_pnl_usd += (vw_u - px_usd_c) * abs(sh_close_exact)

                            is_selling = sh_close_exact < 0
                            if post_c == 0:
                                default_tag = "平多清仓" if is_selling else "平空清仓"
                            else:
                                default_tag = f"比例减多 ({trim_lbl})" if is_selling else f"比例减空 ({trim_lbl})"
                            batch_payload.append({
                                "Date": close_date.strftime("%Y-%m-%d"),
                                "Ticker": t_c,
                                "Action": "SELL" if is_selling else "BUY",
                                "Shares": int(round(sh_close_exact))
                                if abs(sh_close_exact - round(sh_close_exact)) < 1e-6
                                else float(sh_close_exact),
                                "Price": float(px_c),
                                "Reason": close_note.strip() if close_note.strip() else default_tag,
                            })

                        new_cash_after = current_cash_balance + net_cash_delta
                        new_cash_w = (new_cash_after / current_nav * 100.0) if abs(current_nav) > 1e-6 else 0.0
                        pnl_row_html = (
                            f'<div class="sx-receipt-row"><span class="sx-receipt-k">预计兑现盈亏</span>'
                            f'<span class="sx-receipt-v" style="color:{color_for_pnl(est_realized_pnl_usd)};">{fmt_signed_money(est_realized_pnl_usd)}</span></div>'
                            if has_vwap_ref
                            else ""
                        )
                        after_cash_lbl = "清仓后现金" if trim_ratio >= 0.9999 else "减仓后现金"
                        st.markdown(
                            f'<div class="sx-receipt">'
                            f'<div class="sx-receipt-row"><span class="sx-receipt-k">净现金变动</span>'
                            f'<span class="sx-receipt-v">{fmt_signed_money(net_cash_delta)}</span></div>'
                            f'<div class="sx-receipt-row"><span class="sx-receipt-k">{after_cash_lbl}</span>'
                            f'<span class="sx-receipt-v">{fmt_money(new_cash_after)} ({new_cash_w:+.1f}%)</span></div>'
                            f'{pnl_row_html}</div>',
                            unsafe_allow_html=True,
                        )

                        btn_txt_b = (
                            f"确认一键清仓 ({len(batch_payload)} 只)"
                            if trim_ratio >= 0.9999
                            else f"确认比例减仓 ({len(batch_payload)} 只 · {trim_lbl})"
                        )
                        if st.button(btn_txt_b, use_container_width=True, type="primary", disabled=(not batch_payload)):
                            if invalid_px_tkrs:
                                st.error("请填写大于 0 的成交价：" + "、".join(invalid_px_tkrs))
                            else:
                                if save_transactions_batch(batch_payload):
                                    st.session_state["_reset_close_sel"] = True
                                    done_msg = (
                                        f"已完成 {len(batch_payload)} 只标的清仓"
                                        if trim_ratio >= 0.9999
                                        else f"已完成 {len(batch_payload)} 只标的按比例减仓 ({trim_lbl} · 自动取整)"
                                    )
                                    queue_toast(done_msg)
                                    st.rerun()

        else:
            with st.container(border=True):
                tx_action_label = st.selectbox(
                    "交易指令",
                    [
                        "BUY · 买入 / 平空",
                        "SELL · 卖出 / 做空",
                        "DEPOSIT · 资金转入 ($)",
                        "WITHDRAW · 资金转出 ($)",
                    ],
                )
                is_cash_op = ("DEPOSIT" in tx_action_label) or ("WITHDRAW" in tx_action_label)
                tx_action_code = (
                    "DEPOSIT"
                    if "DEPOSIT" in tx_action_label
                    else ("WITHDRAW" if "WITHDRAW" in tx_action_label else ("BUY" if "BUY" in tx_action_label else "SELL"))
                )

                if not is_cash_op:
                    mkt_choice = ui_segmented(
                        "交易市场",
                        ["自动", "美股 US", "港股 HK", "A股 CN"],
                        default="自动",
                        key="_sx_mkt_hint",
                    )
                    hint_map = {"自动": "AUTO", "美股 US": "US", "港股 HK": "HK", "A股 CN": "CN"}
                    mkt_hint = hint_map.get(mkt_choice, "AUTO")
                else:
                    mkt_hint = "AUTO"

                if st.session_state.pop("_reset_order_tkr", False):
                    st.session_state["_raw_tkr_input"] = ""

                c_d, c_t = st.columns([1.05, 1.15])
                with c_d:
                    tx_date = st.date_input("日期", date.today())
                with c_t:
                    raw_ticker = st.text_input(
                        "代码",
                        value="",
                        placeholder="NVDA / 0700 / 300308",
                        disabled=is_cash_op,
                        key="_raw_tkr_input",
                    )

                tx_ticker = "CASH" if is_cash_op else normalize_ticker(raw_ticker, mkt_hint)
                meta = get_market_meta(tx_ticker)
                ccy = meta["ccy"]
                sym = meta["sym"]
                fx_per_usd = float(spot_fx.get(ccy, 1.0))
                fx_to_usd_now = 1.0 / fx_per_usd if fx_per_usd > 0 else 1.0

                is_hk_ord = (mkt_hint == "HK") or (meta["market"] == "HK")
                px_dec_ord = 3 if is_hk_ord else 2
                fetched_px = 0.0
                held_now = float(current_holdings.get(tx_ticker, 0.0)) if (tx_ticker and tx_ticker != "CASH") else 0.0
                held_mv_u = float(current_pos_usd.get(tx_ticker, 0.0)) if (tx_ticker and tx_ticker != "CASH") else 0.0
                if tx_ticker and tx_ticker != "CASH":
                    fetched_px, px_src = get_anytime_price(tx_ticker)
                    fx_txt = "" if ccy == "USD" else f" · 汇率 {fx_per_usd:.2f}"
                    px_txt = f"{sym}{fetched_px:,.{px_dec_ord}f} ({h_esc(px_src)})" if fetched_px > 0 else "请手动输入成交价"
                    if abs(held_now) > 1e-6:
                        held_dir = "多头" if held_now > 0 else "空头"
                        held_w = (held_mv_u / current_nav * 100.0) if abs(current_nav) > 1e-6 else 0.0
                        vw_cur = vwap_live_map.get(tx_ticker)
                        vw_str = f" · 均价 {sym}{vw_cur['vwap_local']:,.{px_dec_ord}f}" if vw_cur else ""
                        pos_ctx_html = (
                            f'<div class="sx-mkt-pos">在途: <b>{held_dir} {fmt_shares(held_now)} 股</b>'
                            f' ({held_w:+.1f}%){vw_str}</div>'
                        )
                    else:
                        pos_ctx_html = '<div class="sx-mkt-pos">当前无在途持仓</div>'

                    st.markdown(
                        f'<div class="sx-mkt-badge">'
                        f'<div><span class="sx-badge {meta["b_cls"]}">{meta["market"]}</span> &nbsp;<b>{h_esc(tx_ticker)}</b> · {ccy}{fx_txt}</div>'
                        f'<div style="color:#57554F;font-size:0.72rem;">参考价: {px_txt}</div>'
                        f'{pos_ctx_html}</div>',
                        unsafe_allow_html=True,
                    )

                order_sig = f"{tx_action_code}|{tx_ticker}"
                if st.session_state.get("_last_order_sig") != order_sig:
                    st.session_state["_last_order_sig"] = order_sig
                    st.session_state["order_tx_price"] = (
                        1.0 if is_cash_op else float(round(fetched_px, px_dec_ord) if fetched_px > 0 else 0.0)
                    )

                effective_action_code = tx_action_code
                if is_cash_op:
                    tx_price = 1.0
                    cash_amt = st.number_input("金额 (USD $)", min_value=0.0, value=100000.0, step=10000.0)
                    final_shares = -abs(cash_amt) if tx_action_code == "WITHDRAW" else abs(cash_amt)
                else:
                    tx_price = st.number_input(
                        f"成交价 ({ccy} {sym})",
                        min_value=0.0,
                        step=0.001 if is_hk_ord else 0.01,
                        format="%.3f" if is_hk_ord else "%.2f",
                        key="order_tx_price",
                    )
                    input_mode = ui_segmented(
                        "数量模式",
                        ["按股数", "按持仓 %", "按净值 %"],
                        default="按股数",
                        key="_sx_qty_mode",
                    )
                    if input_mode == "按股数":
                        tx_shares_int = int(
                            st.number_input(
                                "成交股数 (整股)",
                                min_value=0,
                                value=100,
                                step=100 if meta["market"] in ("HK", "CN") else 10,
                                format="%d",
                            )
                        )
                        est_usd = tx_shares_int * tx_price * fx_to_usd_now
                        est_w = (est_usd / current_nav * 100.0) if current_nav > 0 else 0.0
                        if tx_price > 0 and tx_shares_int > 0:
                            st.caption(f"约 {fmt_money(est_usd)} · 占净值 {est_w:.2f}%")
                        final_shares = -tx_shares_int if tx_action_code == "SELL" else tx_shares_int
                    elif input_mode == "按持仓 %":
                        if abs(held_now) <= 1e-6:
                            st.caption("当前无在途持仓，建新仓请切换至「按净值 %」或「按股数」")
                            final_shares = 0
                        else:
                            is_same_dir_ord = (held_now > 0 and tx_action_code == "BUY") or (
                                held_now < 0 and tx_action_code == "SELL"
                            )
                            _POS_PILLS = ["25%", "1/3", "50%", "75%", "100%", "自定义"]
                            pos_pill = ui_pills(
                                "持仓增减比例",
                                _POS_PILLS,
                                default="50%",
                                key="_sx_pos_scale_pill",
                            )
                            if pos_pill == "自定义":
                                pos_custom_pct = st.number_input(
                                    "增减现有持仓比例 (%)",
                                    min_value=1.0,
                                    max_value=500.0 if is_same_dir_ord else 100.0,
                                    value=20.0,
                                    step=5.0,
                                    key="_sx_pos_scale_custom",
                                )
                                pos_ratio = pos_custom_pct / 100.0
                            elif pos_pill == "1/3":
                                pos_ratio = 1.0 / 3.0
                            else:
                                pos_ratio = float(pos_pill.rstrip("%")) / 100.0

                            round_lot_pos = False
                            if meta["market"] in ("HK", "CN") and (is_same_dir_ord or pos_ratio < 0.9999):
                                round_lot_pos = st.checkbox("按 100 股整手取整", value=False, key="_sx_pos_lot")

                            final_shares, effective_action_code, post_sh_est = compute_position_pct_order(
                                held_now,
                                tx_action_code,
                                pos_ratio,
                                round_lot=round_lot_pos,
                            )
                            act_cn_p = "买入" if effective_action_code == "BUY" else "卖出"
                            post_lbl_p = "已平仓" if post_sh_est == 0 else f"{fmt_shares(post_sh_est)} 股"
                            usd_part_p = (
                                f" · 约 {fmt_money(abs(final_shares) * tx_price * fx_to_usd_now)}"
                                if tx_price > 0
                                else ""
                            )
                            st.caption(
                                f"自动取整：{act_cn_p} {fmt_shares(abs(final_shares))} 股"
                                f"（持仓 {fmt_shares(held_now)} → {post_lbl_p}）{usd_part_p}"
                            )
                    else:
                        nav_w_sub = ui_segmented(
                            "净值权重模式",
                            ["增减权重 Δ%", "调至目标权重 %"],
                            default="增减权重 Δ%",
                            key="_sx_nav_w_submode",
                        )
                        if nav_w_sub == "调至目标权重 %":
                            tx_pct = st.number_input(
                                "目标净值权重 (%，空头填负数，0 为清仓)",
                                min_value=-200.0,
                                max_value=200.0,
                                value=5.0,
                                step=0.5,
                                key="_sx_nav_target_pct",
                            )
                            w_mode_code = "TARGET"
                        else:
                            tx_pct = st.number_input(
                                "增减净值权重 (%)",
                                min_value=0.0,
                                max_value=200.0,
                                value=5.0,
                                step=0.5,
                                key="_sx_nav_delta_pct",
                            )
                            w_mode_code = "DELTA"

                        round_lot = False
                        if meta["market"] in ("HK", "CN"):
                            round_lot = st.checkbox("按 100 股整手取整", value=False, key="_sx_nav_lot")

                        if tx_price > 0 and current_nav > 0:
                            final_shares, effective_action_code, post_sh_est = compute_nav_weight_order(
                                current_nav,
                                tx_price,
                                fx_per_usd,
                                held_now,
                                tx_action_code,
                                tx_pct,
                                mode=w_mode_code,
                                round_lot=round_lot,
                            )
                            if abs(final_shares) > 0:
                                act_cn_w = "买入" if effective_action_code == "BUY" else "卖出"
                                actual_usd = abs(final_shares) * tx_price * fx_to_usd_now
                                post_w_est = (
                                    post_sh_est * tx_price * fx_to_usd_now / current_nav * 100.0
                                    if current_nav > 0
                                    else 0.0
                                )
                                post_lbl_w = (
                                    "已平仓 (0.0%)"
                                    if post_sh_est == 0
                                    else f"{fmt_shares(post_sh_est)} 股 ({post_w_est:+.1f}%)"
                                )
                                st.caption(
                                    f"自动取整：{act_cn_w} {fmt_shares(abs(final_shares))} 股"
                                    f" · 约 {fmt_money(actual_usd)} → 调后 {post_lbl_w}"
                                )
                            else:
                                st.caption("当前持仓已处于目标权重整数股附近，无需调仓")
                        else:
                            final_shares = 0

                tx_reason = st.text_area(
                    "投资逻辑 / 备注",
                    height=60,
                    placeholder="核心催化剂、估值或风控依据...",
                )

                if st.button("预览指令", use_container_width=True, type="primary"):
                    if not is_cash_op and not tx_ticker:
                        st.error("请输入有效的证券代码")
                    elif abs(final_shares) <= 0:
                        st.error("数量或金额须大于 0")
                    elif not is_cash_op and tx_price <= 0:
                        st.error("成交价须大于 0")
                    else:
                        clean_sh_save = (
                            float(final_shares)
                            if is_cash_op
                            else (
                                int(round(final_shares))
                                if abs(final_shares - round(final_shares)) < 1e-6
                                else float(final_shares)
                            )
                        )
                        st.session_state["show_preview"] = True
                        st.session_state["temp_trade"] = {
                            "Date": tx_date.strftime("%Y-%m-%d"),
                            "Ticker": tx_ticker,
                            "Action": effective_action_code,
                            "Shares": clean_sh_save,
                            "Price": float(1.0 if is_cash_op else tx_price),
                            "Reason": tx_reason.strip(),
                            "_meta": meta,
                            "_fx_to_usd": fx_to_usd_now,
                        }

            # 极简无滚动条的商业级交易预检回执卡
            if st.session_state.get("show_preview") and st.session_state.get("temp_trade"):
                t = st.session_state["temp_trade"]
                t_meta = t["_meta"]
                t_fx = t["_fx_to_usd"]
                with st.container(border=True):
                    if t["Ticker"] == "CASH":
                        op_txt = "资金转入" if t["Action"] == "DEPOSIT" else "资金转出"
                        old_cash = current_cash_balance
                        new_cash = old_cash + t["Shares"]
                        new_nav = current_nav + t["Shares"]
                        receipt_html = (
                            f'<div style="font-size:0.78rem;font-weight:600;margin-bottom:4px;">指令确认 · {op_txt}</div>'
                            f'<div class="sx-receipt">'
                            f'<div class="sx-receipt-row"><span class="sx-receipt-k">变动金额</span><span class="sx-receipt-v">{fmt_signed_money(t["Shares"])}</span></div>'
                            f'<div class="sx-receipt-row"><span class="sx-receipt-k">现金余额</span><span class="sx-receipt-v">{fmt_money(old_cash)} → {fmt_money(new_cash)}</span></div>'
                            f'<div class="sx-receipt-row"><span class="sx-receipt-k">组合净资产</span><span class="sx-receipt-v">{fmt_money(current_nav)} → {fmt_money(new_nav)}</span></div>'
                            f'</div>'
                        )
                    else:
                        old_sh = float(current_holdings.get(t["Ticker"], 0.0))
                        raw_new_sh = old_sh + t["Shares"]
                        new_sh = 0.0 if _is_closing_dust(old_sh, raw_new_sh, t["Price"] * t_fx) else raw_new_sh
                        eff_preview = _classify_trade_effect(old_sh, new_sh)
                        trade_usd = t["Shares"] * t["Price"] * t_fx
                        old_mv_usd = float(current_pos_usd.get(t["Ticker"], old_sh * t["Price"] * t_fx))
                        new_mv_usd = 0.0 if abs(new_sh) <= 1e-6 else (new_sh * t["Price"] * t_fx)
                        new_cash = current_cash_balance - trade_usd
                        denom = current_nav if abs(current_nav) > 1e-6 else max(abs(new_mv_usd), 1.0)
                        old_w = old_mv_usd / denom * 100.0
                        new_w = 0.0 if abs(new_sh) <= 1e-6 else (new_mv_usd / denom * 100.0)
                        new_sh_lbl = "已平仓" if abs(new_sh) <= 1e-6 else fmt_shares(new_sh)
                        px_d = 3 if t_meta["market"] == "HK" else 2
                        receipt_html = (
                            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">'
                            f'<span style="font-size:0.80rem;font-weight:600;">{h_esc(t["Ticker"])} · {t["Date"]}</span>'
                            f'{badge_for_effect(eff_preview)}</div>'
                            f'<div class="sx-receipt">'
                            f'<div class="sx-receipt-row"><span class="sx-receipt-k">成交明细</span>'
                            f'<span class="sx-receipt-v">{fmt_shares(t["Shares"])}股 @ {h_esc(t_meta["sym"])}{t["Price"]:,.{px_d}f}</span></div>'
                            f'<div class="sx-receipt-row"><span class="sx-receipt-k">折合美元</span>'
                            f'<span class="sx-receipt-v">{fmt_money(abs(trade_usd))}</span></div>'
                            f'<div class="sx-receipt-row"><span class="sx-receipt-k">持仓股数</span>'
                            f'<span class="sx-receipt-v">{fmt_shares(old_sh)} → {new_sh_lbl}</span></div>'
                            f'<div class="sx-receipt-row"><span class="sx-receipt-k">净值权重</span>'
                            f'<span class="sx-receipt-v">{old_w:+.1f}% → {new_w:+.1f}%</span></div>'
                            f'<div class="sx-receipt-row"><span class="sx-receipt-k">交易后现金</span>'
                            f'<span class="sx-receipt-v">{fmt_money(new_cash)}</span></div>'
                            f'</div>'
                        )
                    st.markdown(receipt_html, unsafe_allow_html=True)
                    b1, b2 = st.columns(2)
                    if b1.button("确认提交", use_container_width=True, type="primary"):
                        row_to_save = {k: t[k] for k in ["Date", "Ticker", "Action", "Shares", "Price", "Reason"]}
                        if save_transaction(row_to_save):
                            st.session_state["show_preview"] = False
                            st.session_state.pop("temp_trade", None)
                            st.session_state["_reset_order_tkr"] = True
                            queue_toast(f"已写入：{t['Ticker']}")
                            st.rerun()
                    if b2.button("取消", use_container_width=True):
                        st.session_state["show_preview"] = False
                        st.session_state.pop("temp_trade", None)
                        st.rerun()

    if open_book:
        with st.expander(f"在途持仓速览 ({len(open_book)})", expanded=False):
            mini_lines = ['<div style="display:flex;flex-direction:column;gap:6px;font-size:0.75rem;font-variant-numeric:tabular-nums;">']
            for p_it in open_book:
                s_b = '<span class="sx-badge sx-b-long">多</span>' if p_it["Shares"] > 0 else '<span class="sx-badge sx-b-short">空</span>'
                mini_lines.append(
                    f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                    f'<span>{s_b} &nbsp;<b>{h_esc(p_it["Ticker"])}</b></span>'
                    f'<span style="color:#57554F;">{fmt_shares(p_it["Shares"])}股 · <b>{p_it["Weight"]:+.1f}%</b></span></div>'
                )
            mini_lines.append('</div>')
            st.markdown("".join(mini_lines), unsafe_allow_html=True)

    with st.expander("账本备份与维护", expanded=False):
        if not df_trans.empty:
            export_cols = ["Date", "Ticker", "Action", "Shares", "Price", "Reason"]
            csv_bytes = (
                df_trans[export_cols]
                .assign(Date=df_trans["Date"].dt.strftime("%Y-%m-%d"))
                .to_csv(index=False)
                .encode("utf-8-sig")
            )
            st.download_button(
                "导出全量云端流水 (CSV)",
                data=csv_bytes,
                file_name=f"songxi_portfolio_backup_{date.today().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
            if desk_unlocked:
                if st.session_state.pop("_reset_undo_chk", False):
                    st.session_state["_confirm_undo_last"] = False
                last_r = df_trans.iloc[-1]
                st.caption(
                    f"最近: {last_r['Date'].strftime('%Y-%m-%d')} · {last_r['Ticker']} · {last_r['Action']} · {fmt_shares(last_r['Shares'])}"
                )
                undo_ok = st.checkbox("确认撤销最近一笔", key="_confirm_undo_last")
                if st.button("撤销最近一笔", disabled=not undo_ok, use_container_width=True):
                    if delete_last_transaction():
                        st.session_state["_reset_undo_chk"] = True
                        queue_toast("已撤销最近一笔流水")
                        st.rerun()

        st.markdown("---")
        confirm_wipe_chk = st.checkbox("已知晓清空操作不可恢复", key="_wipe_chk")
        confirm_wipe_txt = st.text_input("输入 CLEAR SONGXI 确认", value="", key="_wipe_txt")
        can_wipe = desk_unlocked and confirm_wipe_chk and (confirm_wipe_txt.strip() == "CLEAR SONGXI")
        if st.button("永久清空所有数据", disabled=not can_wipe, use_container_width=True):
            if clear_all_data():
                st.session_state.clear()
                st.rerun()


# ==========================================
# 10. 主界面刊头 — 静奢极简 5 列核心总览
# ==========================================
if df_trans.empty or df_nav_full.empty:
    st.markdown(
        '<div class="sx-masthead" style="padding-bottom:24px;">'
        '<div class="sx-eyebrow-row"><span>SONGXI CAPITAL · GLOBAL TMT PORTFOLIO</span>'
        '<span class="sx-fx-meta">USD BASE · US / HK / CN</span></div>'
        '<div style="padding:18px 0 6px 0;">'
        '<h1 class="sx-title">松熙 TMT 模拟仓</h1>'
        '<p class="sx-subtitle">支持美股、港股与 A 股多空仓位统一美元净值核算。请先在左侧交易台录入初始本金 (DEPOSIT)。</p>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    st.stop()

latest_row = df_nav_full.iloc[-1]
orig_meta_by_rid = {}
for _, r_orig in df_trans.iterrows():
    rid_o = int(r_orig["_row_id"])
    t_o = str(r_orig["Ticker"])
    a_o = str(r_orig["Action"]).upper().strip()
    sh_o = float(r_orig["Shares"])
    if t_o == "CASH" or a_o in ("DEPOSIT", "WITHDRAW"):
        canon_a = "WITHDRAW" if (a_o == "WITHDRAW" or sh_o < 0) else "DEPOSIT"
    else:
        canon_a = "SELL" if (a_o == "SELL" or (a_o != "BUY" and sh_o < 0)) else "BUY"
    orig_meta_by_rid[rid_o] = {
        "Date": r_orig["Date"].strftime("%Y-%m-%d"),
        "Ticker": t_o,
        "Action": canon_a,
        "Shares": sh_o,
        "Price": float(r_orig["Price"]),
        "Reason": str(r_orig["Reason"]),
    }
latest_dt = latest_row.name
date_str = latest_dt.strftime("%Y-%m-%d")
nav_usd = float(latest_row["Total Assets"])
unit_nav_now = float(latest_row["Unit NAV"])
paid_in_now = float(latest_row["Paid In"])
cum_pnl_usd = float(latest_row["Cumulative PnL"])
cash_now = float(latest_row["Cash"])
mkt_now = float(latest_row["Market Value"])
long_mv_now = float(latest_row["Long MV"])
short_mv_now = float(latest_row["Short MV"])

since_incept_twr = unit_nav_now - 1.0
net_exp_pct = (mkt_now / nav_usd * 100.0) if abs(nav_usd) > 1e-6 else 0.0
gross_exp_pct = ((long_mv_now + short_mv_now) / nav_usd * 100.0) if abs(nav_usd) > 1e-6 else 0.0
long_exp_pct = (long_mv_now / nav_usd * 100.0) if abs(nav_usd) > 1e-6 else 0.0
short_exp_pct = (short_mv_now / nav_usd * 100.0) if abs(nav_usd) > 1e-6 else 0.0
cash_pct = (cash_now / nav_usd * 100.0) if abs(nav_usd) > 1e-6 else 0.0


def get_twr_ret(days: int):
    target = latest_dt - timedelta(days=days)
    past = df_nav_full[df_nav_full.index <= target]
    if past.empty:
        return None
    u_past = float(past.iloc[-1]["Unit NAV"])
    return (unit_nav_now / u_past - 1.0) if u_past > 0 else None


ret_1d = None
bday_nav_df = df_nav_full[df_nav_full.index.dayofweek < 5]
if len(bday_nav_df) >= 2:
    u_prev_bday = float(bday_nav_df["Unit NAV"].iloc[-2])
    u_curr_bday = float(bday_nav_df["Unit NAV"].iloc[-1])
    if u_prev_bday > 0:
        ret_1d = u_curr_bday / u_prev_bday - 1.0

ret_1w = get_twr_ret(7)
ret_1m = get_twr_ret(30)

spy_total_ret = None
spy_excess = None
if "SPY" in df_nav_full.columns:
    spy_valid = df_nav_full["SPY"].dropna()
    if len(spy_valid) >= 2 and float(spy_valid.iloc[0]) > 0:
        spy_total_ret = float(spy_valid.iloc[-1]) / float(spy_valid.iloc[0]) - 1.0
        spy_excess = since_incept_twr - spy_total_ret
    elif len(spy_valid) == 1:
        spy_total_ret = 0.0
        spy_excess = since_incept_twr

bday_unit = bday_nav_df["Unit NAV"] if len(bday_nav_df) >= 2 else df_nav_full["Unit NAV"]
full_peak = bday_unit.cummax()
full_dd = (bday_unit / full_peak.replace(0, np.nan) - 1.0) * 100.0
max_dd_full = float(full_dd.min()) if full_dd.notna().any() else 0.0

daily_rets = bday_unit.where(bday_unit > 0).pct_change().replace([np.inf, -np.inf], np.nan).dropna()
if len(daily_rets) >= 5 and float(daily_rets.std()) > 1e-9:
    sharpe_est = float((daily_rets.mean() / daily_rets.std()) * np.sqrt(252))
    risk_sub_str = f"最大回撤 {max_dd_full:.1f}% · Sharpe {sharpe_est:.2f}"
else:
    risk_sub_str = f"历史最大回撤 {max_dd_full:.1f}%"

si_cls = pill_cls_for_pnl(since_incept_twr)
si_txt = f"成立以来 {since_incept_twr * 100:+.2f}%"
d1_html = (
    f'<span style="font-size:0.76rem;color:{color_for_pnl(ret_1d)};font-weight:600;">日 {ret_1d * 100:+.2f}%</span>'
    if ret_1d is not None
    else ""
)

c_pnl_col = color_for_pnl(cum_pnl_usd)
c_xs_col = color_for_pnl(spy_excess) if spy_excess is not None else C_FLAT
xs_val_html = f'{spy_excess * 100:+.1f}<span class="sx-unit">pp</span>' if spy_excess is not None else "—"
xs_sub_txt = f"同期 SPY {spy_total_ret * 100:+.1f}%" if spy_total_ret is not None else "基准同步中"

r1w_s = f"{ret_1w * 100:+.1f}%" if ret_1w is not None else "—"
r1m_s = f"{ret_1m * 100:+.1f}%" if ret_1m is not None else "—"
cash_lbl = "融资负债" if cash_now < -0.5 else "现金储备"

tot_bar = max(long_mv_now + short_mv_now + max(cash_now, 0.0), 1.0)
w_long_bar = long_mv_now / tot_bar * 100.0
w_short_bar = short_mv_now / tot_bar * 100.0
w_cash_bar = max(cash_now, 0.0) / tot_bar * 100.0

quote_mode_lbl = "实时行情(含盘前盘后)" if _use_prepost_quotes else "实时行情"
masthead_html = (
    f'<div class="sx-masthead">'
    f'<div class="sx-eyebrow-row">'
    f'<span>SONGXI CAPITAL &nbsp;·&nbsp; GLOBAL TMT LONG / SHORT</span>'
    f'<span class="sx-fx-meta"><span class="sx-live-dot"></span><span>{quote_mode_lbl} {h_esc(quotes_synced_bj)}</span>'
    f'<span>·</span><span>估值 {date_str}</span>'
    f'<span>·</span><span>USD/HKD {spot_fx["HKD"]:.2f}</span>'
    f'<span>·</span><span>USD/CNY {spot_fx["CNY"]:.2f}</span></span>'
    f'</div>'
    f'<div class="sx-hero-row">'
    f'<div>'
    f'<h1 class="sx-title">松熙 TMT 模拟仓</h1>'
    f'<div class="sx-subtitle">美股 · 港股 · A股多市场统一美元净值核算（基金份额法 TWR）</div>'
    f'</div>'
    f'<div class="sx-hero-right">'
    f'<span class="sx-hero-lbl">单位净值 · UNIT NAV</span>'
    f'<div class="sx-hero-val-row">'
    f'<span class="sx-hero-nav-val">{fmt_unit_nav_html(unit_nav_now)}</span>'
    f'<span class="sx-pill {si_cls}">{si_txt}</span>'
    f'{d1_html}'
    f'</div></div>'
    f'</div>'
    f'<div class="sx-kpi-grid">'
    f'<div class="sx-kpi-cell">'
    f'<div class="sx-kpi-lbl">组合净资产 (AUM)</div>'
    f'<div class="sx-kpi-val">{fmt_money_html(nav_usd, 0, "$")}</div>'
    f'<div class="sx-kpi-sub">累计本金 {fmt_money(paid_in_now)}</div>'
    f'</div>'
    f'<div class="sx-kpi-cell">'
    f'<div class="sx-kpi-lbl">累计投资净盈亏</div>'
    f'<div class="sx-kpi-val" style="color:{c_pnl_col};">{fmt_money_html(cum_pnl_usd, 0, "$", signed=True)}</div>'
    f'<div class="sx-kpi-sub">1周 {r1w_s} &nbsp;·&nbsp; 1月 {r1m_s}</div>'
    f'</div>'
    f'<div class="sx-kpi-cell">'
    f'<div class="sx-kpi-lbl">相对基准 (vs SPY)</div>'
    f'<div class="sx-kpi-val" style="color:{c_xs_col};">{xs_val_html}</div>'
    f'<div class="sx-kpi-sub">{xs_sub_txt}</div>'
    f'</div>'
    f'<div class="sx-kpi-cell">'
    f'<div class="sx-kpi-lbl">多空敞口结构</div>'
    f'<div class="sx-kpi-val">净 {net_exp_pct:+.1f}<span class="sx-unit">%</span></div>'
    f'<div class="sx-kpi-sub">多 {long_exp_pct:.0f}% · 空 -{short_exp_pct:.0f}% · 毛 {gross_exp_pct:.0f}%</div>'
    f'</div>'
    f'<div class="sx-kpi-cell">'
    f'<div class="sx-kpi-lbl">{cash_lbl}与风控</div>'
    f'<div class="sx-kpi-val">{fmt_money_html(cash_now, 0, "$")} <span class="sx-dec" style="font-size:0.74rem;">({cash_pct:+.1f}%)</span></div>'
    f'<div class="sx-kpi-sub">{risk_sub_str}</div>'
    f'</div>'
    f'</div>'
    f'<div class="sx-edge-bar" title="多头 {long_exp_pct:.1f}% / 空头 {short_exp_pct:.1f}% / 现金 {cash_pct:.1f}%">'
    f'<div style="width:{w_long_bar:.2f}%;background:{C_EXP_LONG};"></div>'
    f'<div style="width:{w_short_bar:.2f}%;background:{C_EXP_SHORT};"></div>'
    f'<div style="width:{w_cash_bar:.2f}%;background:{C_EXP_CASH};"></div>'
    f'</div>'
    f'</div>'
)
st.markdown(masthead_html, unsafe_allow_html=True)
latest_snap_obj = daily_snapshots.get(latest_dt, {})
latest_open_tkrs = set(latest_snap_obj.get("holdings", {}).keys())
latest_stale_open = sorted(t for t in latest_snap_obj.get("stale_tickers", set()) if t in latest_open_tkrs)
if latest_stale_open:
    st.warning(
        "行情提示：以下在途标的暂未获取到最新实时报价（当前暂沿用最近收盘或成交价估值）："
        + "、".join(latest_stale_open)
        + "。可点击左侧「↻ 同步行情与云端账本」重试。"
    )


# ==========================================
# 11. 极简无边框区间控制栏
# ==========================================
_PERIODS = ["1周", "1月", "3月", "YTD", "1年", "ALL", "自定义"]
c_p_left, c_p_right = st.columns([3.4, 2.3])
with c_p_left:
    time_range = ui_pills("观察区间", _PERIODS, default="1月", key="_sx_period_bar")

ref_end_date = latest_dt.date()
start_filter = st.session_state["sys_start_date"]
end_filter = ref_end_date

if time_range == "自定义":
    with c_p_right:
        cs1, cs2 = st.columns(2)
        start_filter = cs1.date_input("起始日期", start_filter, label_visibility="collapsed")
        end_filter = cs2.date_input("截止日期", ref_end_date, label_visibility="collapsed")
else:
    if time_range == "YTD":
        start_filter = max(date(ref_end_date.year - 1, 12, 31), start_filter)
    elif time_range == "1年":
        start_filter = max(ref_end_date - timedelta(days=365), start_filter)
    elif time_range == "3月":
        start_filter = max(ref_end_date - timedelta(days=90), start_filter)
    elif time_range == "1月":
        start_filter = max(ref_end_date - timedelta(days=30), start_filter)
    elif time_range == "1周":
        start_filter = max(ref_end_date - timedelta(days=7), start_filter)

filter_start_ts = pd.Timestamp(start_filter).normalize()
filter_end_ts = pd.Timestamp(end_filter).normalize()
if filter_start_ts > filter_end_ts:
    filter_start_ts = filter_end_ts

df_nav_filtered = df_nav_full[
    (df_nav_full.index >= filter_start_ts) & (df_nav_full.index <= filter_end_ts)
].copy()

df_perf_period, snap_period_end, actual_end_ts, period_net_pnl, period_twr_ret = calculate_period_attribution(
    df_tx_enriched, daily_snapshots, filter_start_ts, filter_end_ts
)

_is_win_inception = filter_start_ts <= df_nav_full.index.min()
if _is_win_inception:
    mask_tx_window = (df_tx_enriched["Date_Norm"] >= filter_start_ts) & (df_tx_enriched["Date_Norm"] <= filter_end_ts)
else:
    mask_tx_window = (df_tx_enriched["Date_Norm"] > filter_start_ts) & (df_tx_enriched["Date_Norm"] <= filter_end_ts)
df_tx_window = df_tx_enriched.loc[mask_tx_window].copy()
n_trades_window = int((df_tx_window["Ticker"] != "CASH").sum()) if not df_tx_window.empty else 0

if time_range != "自定义":
    with c_p_right:
        win_s = df_nav_filtered.index.min().strftime("%Y-%m-%d") if not df_nav_filtered.empty else filter_start_ts.strftime("%Y-%m-%d")
        win_e = actual_end_ts.strftime("%Y-%m-%d") if actual_end_ts is not None else filter_end_ts.strftime("%Y-%m-%d")
        st.markdown(
            f'<div class="sx-period-meta">'
            f'<span>{win_s} — {win_e}</span>'
            f'<span class="sx-sep">·</span>'
            f'<span>在途 {n_open_long}多 / {n_open_short}空</span>'
            f'<span class="sx-sep">·</span>'
            f'<span>期间调仓 {n_trades_window} 笔</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

pos_data = []
stale_names = []
nav_end = float(snap_period_end["total_assets"]) if snap_period_end else 0.0
cash_period_end = float(snap_period_end["cash_usd"]) if snap_period_end else 0.0

if not df_perf_period.empty:
    stale_names = [
        r["代码"]
        for _, r in df_perf_period.iterrows()
        if r.get("价格来源") == "昨收/成交价" and r.get("类型") != "已平仓"
    ]
    for _, row in df_perf_period.iterrows():
        if row["类型"] != "已平仓" and abs(row["当前持仓"]) > 1e-6:
            pos_data.append({
                "Ticker": row["代码"],
                "Market": row["市场"],
                "MarketCode": row["市场码"],
                "Currency": row["币种"],
                "CurrSym": row["币种符号"],
                "Shares": float(row["当前持仓"]),
                "LocalPx": float(row["现价原币"]),
                "Value": float(row["当前市值"]),
                "Pct": (float(row["当前市值"]) / nav_end * 100.0) if abs(nav_end) > 1e-6 else 0.0,
                "Type": row["类型"],
                "PxSrc": row["价格来源"],
            })
    if abs(cash_period_end) > 0.5:
        pos_data.append({
            "Ticker": "CASH",
            "Market": "现金",
            "MarketCode": "CASH",
            "Currency": "USD",
            "CurrSym": "$",
            "Shares": cash_period_end,
            "LocalPx": 1.0,
            "Value": cash_period_end,
            "Pct": (cash_period_end / nav_end * 100.0) if abs(nav_end) > 1e-6 else 0.0,
            "Type": "现金",
            "PxSrc": "",
        })


# ==========================================
# 12. 四大核心工作区 Tabs（去冗余 · 首屏直出）
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs([
    "净值与风险",
    "持仓台账与敞口",
    "区间盈亏归因",
    "交易流水",
])

# ------------------------------------------
# TAB 1: 一屏直出净值走势、超额、敞口演变与回撤
# ------------------------------------------
with tab1:
    if df_nav_filtered.empty:
        st.info("所选日期区间内暂无净值记录。")
    else:
        plot_src = df_nav_filtered.copy()
        first_all_dt = df_nav_full.index.min()
        is_from_inception = df_nav_filtered.index.min() <= first_all_dt

        wk_src = plot_src[plot_src.index.dayofweek < 5]
        if not wk_src.empty:
            if is_from_inception:
                if plot_src.index[0] not in wk_src.index:
                    wk_src = pd.concat([plot_src.iloc[[0]], wk_src]).sort_index()
            else:
                prior_wk = df_nav_full[
                    (df_nav_full.index <= df_nav_filtered.index.min()) & (df_nav_full.index.dayofweek < 5)
                ]
                if not prior_wk.empty and prior_wk.index[-1] not in wk_src.index:
                    wk_src = pd.concat([prior_wk.iloc[[-1]], wk_src]).sort_index()
            plot_src = wk_src

        plot_df = plot_src.copy()
        u_base = 1.0 if is_from_inception else float(plot_df["Unit NAV"].iloc[0] or 1.0)
        assets_base = float(
            plot_df["Paid In"].iloc[0]
            if (is_from_inception and plot_df["Paid In"].iloc[0] > 0)
            else plot_df["Total Assets"].iloc[0]
        )
        if assets_base <= 0:
            assets_base = 1.0

        plot_df["Idx_Fund"] = plot_df["Unit NAV"] / u_base * 100.0

        has_spy = False
        spy_p_pct = None
        if "SPY" in plot_df.columns:
            spy_clean = plot_df["SPY"].ffill().bfill().dropna()
            if not spy_clean.empty and float(spy_clean.iloc[0]) > 0:
                has_spy = True
                spy_b = float(spy_clean.iloc[0])
                spy_filled = plot_df["SPY"].ffill().bfill()
                plot_df["Idx_SPY"] = spy_filled / spy_b * 100.0
                spy_p_pct = float(plot_df["Idx_SPY"].iloc[-1]) - 100.0
                pme_units = assets_base / spy_b
                pme_vals = [assets_base]
                paid_arr = plot_df["Paid In"].to_numpy(dtype=float)
                spy_arr = spy_filled.to_numpy(dtype=float)
                for idx_p in range(1, len(plot_df)):
                    cf_delta = paid_arr[idx_p] - paid_arr[idx_p - 1]
                    if abs(cf_delta) > 1e-6 and spy_arr[idx_p] > 0:
                        pme_units += cf_delta / spy_arr[idx_p]
                    pme_vals.append(pme_units * spy_arr[idx_p])
                plot_df["Assets_SPY_PME"] = pme_vals

        dd_peak = plot_df["Unit NAV"].cummax()
        dd_series = (plot_df["Unit NAV"] / dd_peak.replace(0, np.nan) - 1.0) * 100.0

        p_ret_pct = period_twr_ret * 100.0
        alpha_p_pct = (p_ret_pct - spy_p_pct) if spy_p_pct is not None else None
        dd_min_p = float(dd_series.min()) if dd_series.notna().any() else 0.0
        hi_u = float(plot_df["Unit NAV"].max())
        lo_u = float(plot_df["Unit NAV"].min())

        p_daily_rets = plot_df["Unit NAV"].where(plot_df["Unit NAV"] > 0).pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        win_day_part = ""
        if len(p_daily_rets) >= 3:
            win_days = int((p_daily_rets > 0).sum())
            act_days = int((p_daily_rets.abs() > 1e-9).sum())
            if act_days > 0:
                win_day_part = f'<span class="sx-sep">|</span><span>日胜率 <b>{win_days / act_days * 100:.0f}%</b> ({win_days}/{act_days})</span>'

        alpha_part = (
            f'<span>相对 SPY <b style="color:{color_for_pnl(alpha_p_pct)};">{alpha_p_pct:+.2f}pp</b></span>'
            if alpha_p_pct is not None
            else ""
        )

        with st.container(border=True):
            st.markdown(
                f'<div class="sx-card-hdr">'
                f'<div class="sx-card-hdr-left">'
                f'<span class="sx-card-title">区间收益与回撤走势</span>'
                f'<span class="sx-inline-hero" style="color:{color_for_pnl(period_twr_ret)};">{p_ret_pct:+.2f}%</span>'
                f'<span class="sx-pill {pill_cls_for_pnl(period_net_pnl)}">{fmt_signed_money(period_net_pnl)}</span>'
                f'</div>'
                f'<div class="sx-inline-stats">'
                f'{alpha_part}'
                f'<span class="sx-sep">|</span>'
                f'<span>区间最大回撤 <b>{dd_min_p:.2f}%</b></span>'
                f'<span class="sx-sep">|</span>'
                f'<span>净值高低 <b>{hi_u:.4f}</b> / {lo_u:.4f}</span>'
                f'{win_day_part}'
                f'</div></div>',
                unsafe_allow_html=True,
            )

            ctrl1, ctrl2 = st.columns([3.8, 1.1])
            with ctrl1:
                _scales = [
                    "净值指数 (100)",
                    "总资产 ($)",
                    "超额收益 (vs SPY)",
                    "多空敞口 (%)",
                ]
                nav_scale = ui_pills("图表维度", _scales, default="净值指数 (100)", key="sx_nav_scale")
            with ctrl2:
                show_trades = st.checkbox(
                    "标注调仓时点",
                    value=False,
                    key="sx_trade_marks",
                    disabled=nav_scale.startswith("多空敞口"),
                )

            line_mode = "lines+markers" if len(plot_df) <= 2 else "lines"
            fig_nav = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                row_heights=[0.76, 0.24],
                vertical_spacing=0.045,
            )

            if nav_scale.startswith("多空敞口"):
                denom_s = plot_df["Total Assets"].replace(0, np.nan)
                long_exp_s = (plot_df["Long MV"] / denom_s * 100.0).fillna(0.0)
                short_exp_s = (-plot_df["Short MV"] / denom_s * 100.0).fillna(0.0)
                net_exp_s = (plot_df["Market Value"] / denom_s * 100.0).fillna(0.0)

                fig_nav.add_trace(
                    go.Scatter(
                        x=plot_df.index,
                        y=long_exp_s,
                        name="多头敞口",
                        mode=line_mode,
                        line=dict(color=C_EXP_LONG, width=1.5),
                        fill="tozeroy",
                        fillcolor="rgba(27, 54, 93, 0.10)",
                        hovertemplate="多头敞口: <b>+%{y:.1f}%</b><extra></extra>",
                    ),
                    row=1,
                    col=1,
                )
                fig_nav.add_trace(
                    go.Scatter(
                        x=plot_df.index,
                        y=short_exp_s,
                        name="空头敞口",
                        mode=line_mode,
                        line=dict(color=C_EXP_SHORT, width=1.5),
                        fill="tozeroy",
                        fillcolor="rgba(91, 110, 130, 0.13)",
                        hovertemplate="空头敞口: <b>%{y:.1f}%</b><extra></extra>",
                    ),
                    row=1,
                    col=1,
                )
                fig_nav.add_trace(
                    go.Scatter(
                        x=plot_df.index,
                        y=net_exp_s,
                        name="净敞口",
                        mode=line_mode,
                        line=dict(color=C_INK, width=2.1),
                        hovertemplate="净敞口: <b>%{y:+.1f}%</b><extra></extra>",
                    ),
                    row=1,
                    col=1,
                )
                fig_nav.add_hline(y=0.0, line_dash="dot", line_color="#D8D4C8", line_width=1, row=1, col=1)
                fig_nav.update_yaxes(ticksuffix="%", row=1, col=1)
            else:
                if nav_scale.startswith("净值指数"):
                    y_main = plot_df["Idx_Fund"]
                    y_bench = plot_df["Idx_SPY"] if has_spy else None
                    ref_hline = 100.0
                    main_ht = "松熙组合: <b>%{y:.2f}</b><extra></extra>"
                    bench_ht = "标普 500 (SPY): %{y:.2f}<extra></extra>"
                    y_tick_kw = dict(tickformat=".1f")
                elif nav_scale.startswith("总资产"):
                    y_main = plot_df["Total Assets"]
                    y_bench = plot_df["Assets_SPY_PME"] if (has_spy and "Assets_SPY_PME" in plot_df.columns) else None
                    ref_hline = assets_base
                    main_ht = "组合净资产: <b>$%{y:,.0f}</b><extra></extra>"
                    bench_ht = "SPY 等额现金流基准: $%{y:,.0f}<extra></extra>"
                    y_tick_kw = dict(tickprefix="$", tickformat="~s")
                else:
                    y_main = (plot_df["Idx_Fund"] - plot_df["Idx_SPY"]) if has_spy else (plot_df["Idx_Fund"] - 100.0)
                    y_bench = None
                    ref_hline = 0.0
                    main_ht = "累计超额: <b>%{y:+.2f}pp</b><extra></extra>"
                    bench_ht = ""
                    y_tick_kw = dict(ticksuffix="pp")

                # 隐形基准锚线 + 柔和净值呼吸阴影（不破坏 Y 轴自适应缩放）
                fig_nav.add_trace(
                    go.Scatter(
                        x=plot_df.index,
                        y=[ref_hline] * len(plot_df),
                        mode="lines",
                        line=dict(color="rgba(0,0,0,0)", width=0),
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=1,
                    col=1,
                )
                fig_nav.add_trace(
                    go.Scatter(
                        x=plot_df.index,
                        y=y_main,
                        name="松熙组合" if not nav_scale.startswith("超额") else "相对超额 (pp)",
                        mode=line_mode,
                        line=dict(color=C_NAV, width=2.25),
                        fill="tonexty",
                        fillcolor="rgba(20, 20, 19, 0.035)" if not nav_scale.startswith("超额") else "rgba(158, 71, 42, 0.07)",
                        hovertemplate=main_ht,
                    ),
                    row=1,
                    col=1,
                )
                if y_bench is not None:
                    fig_nav.add_trace(
                        go.Scatter(
                            x=plot_df.index,
                            y=y_bench,
                            name="标普 500 (SPY)",
                            mode=line_mode,
                            line=dict(color=C_SPY, width=1.45, dash="dot"),
                            hovertemplate=bench_ht,
                        ),
                        row=1,
                        col=1,
                    )

                # 终端最新估值锚点 (End-of-Line Anchor Dot)
                if not y_main.dropna().empty:
                    last_x = y_main.dropna().index[-1]
                    last_y = float(y_main.dropna().iloc[-1])
                    fig_nav.add_trace(
                        go.Scatter(
                            x=[last_x],
                            y=[last_y],
                            mode="markers",
                            marker=dict(size=7.5, color=C_NAV, line=dict(width=2, color="#FFFFFF")),
                            showlegend=False,
                            hoverinfo="skip",
                        ),
                        row=1,
                        col=1,
                    )

                fig_nav.add_hline(y=ref_hline, line_dash="dot", line_color="#DCD8CC", line_width=1, row=1, col=1)
                fig_nav.update_yaxes(**y_tick_kw, row=1, col=1)

                vis_trades = df_tx_window[df_tx_window["Ticker"] != "CASH"].copy()
                if show_trades and not vis_trades.empty:
                    n_days = vis_trades["Date_Norm"].nunique()
                    annotate = n_days <= 6
                    ay_offsets = [-34, 38, -54, 54]
                    for idx_day, (d_tx, grp) in enumerate(vis_trades.groupby("Date_Norm")):
                        if plot_df.empty:
                            continue
                        if d_tx in plot_df.index:
                            d_plot = d_tx
                        else:
                            near_idx = plot_df.index.get_indexer([d_tx], method="nearest")[0]
                            d_plot = plot_df.index[near_idx]
                        y_pt = float(y_main.loc[d_plot])
                        has_b = any(a == "BUY" for a in grp["Action"])
                        has_s = any(a == "SELL" for a in grp["Action"])
                        mk_col = C_ACCENT if (has_b and has_s) else (C_EXP_LONG if has_b else C_EXP_SHORT)
                        mk_sym = "diamond" if (has_b and has_s) else "circle"

                        hover_lines = [f"<b>{d_tx.strftime('%Y-%m-%d')}</b>"]
                        card_lines = []
                        for _, r_tx in grp.iterrows():
                            tag_c = C_EXP_LONG if r_tx["Action"] == "BUY" else C_EXP_SHORT
                            eff_txt = h_esc(r_tx.get("Effect") or ("买入" if r_tx["Action"] == "BUY" else "卖出"))
                            tkr_esc = h_esc(r_tx["Ticker"])
                            raw_rsn = str(r_tx.get("Reason", "") or "").strip()
                            rsn_lines = [h_esc(x.strip()) for x in raw_rsn.splitlines() if x.strip()]
                            rsn_esc = "<br>".join(rsn_lines)
                            card_lines.append(f"<span style='color:{tag_c}'><b>{eff_txt} {tkr_esc}</b></span>")
                            hover_lines.append(
                                f"<span style='color:{tag_c}'><b>{eff_txt} {tkr_esc}</b></span> · "
                                f"{h_esc(r_tx['CurrSym'])}{abs(r_tx['Notional_Local']):,.0f} ({fmt_money(abs(r_tx['Notional_USD']))})"
                                + (f"<br><span style='color:#57554F;font-family:LXGW WenKai Screen,STKaiti,KaiTi,serif'>{rsn_esc}</span>" if rsn_esc else "")
                            )
                        fig_nav.add_trace(
                            go.Scatter(
                                x=[d_plot],
                                y=[y_pt],
                                mode="markers",
                                marker=dict(symbol=mk_sym, size=8.5, color=mk_col, line=dict(width=1.5, color="#FFFFFF")),
                                showlegend=False,
                                hovertext="<br>".join(hover_lines),
                                hoverinfo="text",
                            ),
                            row=1,
                            col=1,
                        )
                        if annotate:
                            txt = "<br>".join(card_lines[:3]) + (
                                f"<br>+{len(card_lines) - 3}" if len(card_lines) > 3 else ""
                            )
                            fig_nav.add_annotation(
                                x=d_plot,
                                y=y_pt,
                                text=txt,
                                showarrow=True,
                                arrowhead=0,
                                arrowwidth=1,
                                arrowcolor=mk_col,
                                ax=0,
                                ay=ay_offsets[idx_day % len(ay_offsets)],
                                bgcolor="#FFFFFF",
                                bordercolor=C_BORDER_STRONG,
                                borderwidth=1,
                                borderpad=4,
                                font=dict(size=10.2, color=C_INK),
                                row=1,
                                col=1,
                            )

            fig_nav.add_trace(
                go.Scatter(
                    x=dd_series.index,
                    y=dd_series,
                    name="动态回撤",
                    mode=line_mode,
                    fill="tozeroy",
                    line=dict(color=C_DD, width=1.1),
                    fillcolor="rgba(158, 71, 42, 0.11)",
                    showlegend=False,
                    hovertemplate="动态回撤: <b>%{y:.2f}%</b><extra></extra>",
                ),
                row=2,
                col=1,
            )
            fig_nav.update_yaxes(ticksuffix="%", row=2, col=1)
            apply_chart_style(fig_nav, height=465, showlegend=True, orientation="v")
            st.plotly_chart(fig_nav, use_container_width=True, config={"displayModeBar": False})


# ------------------------------------------
# TAB 2: 高定 HTML 资产台账与哑光圆角分布图
# ------------------------------------------
with tab2:
    if not pos_data:
        st.info("该区间期末无在途持仓。")
    else:
        df_pos = pd.DataFrame(pos_data)
        eq_pos = df_pos[df_pos["Ticker"] != "CASH"]

        long_p = float(eq_pos.loc[eq_pos["Type"] == "多头", "Pct"].sum())
        short_p = float(eq_pos.loc[eq_pos["Type"] == "空头", "Pct"].sum())
        cash_p = float(df_pos.loc[df_pos["Ticker"] == "CASH", "Pct"].sum())

        us_net_p = float(eq_pos.loc[eq_pos["MarketCode"] == "US", "Pct"].sum())
        hk_net_p = float(eq_pos.loc[eq_pos["MarketCode"] == "HK", "Pct"].sum())
        cn_net_p = float(eq_pos.loc[eq_pos["MarketCode"] == "CN", "Pct"].sum())

        vwap_map = calculate_vwap_cost_basis(df_tx_enriched, as_of_date=actual_end_ts)
        latest_reason_map, campaign_map = resolve_holdings_thesis_targets(df_tx_enriched, actual_end_ts)

        is_latest_hold_view = (actual_end_ts is not None) and (actual_end_ts >= latest_dt)
        enriched_pos = []
        cost_rows = []
        for r_pos in pos_data:
            tkr = r_pos["Ticker"]
            item = dict(r_pos)
            item["VWAP"] = None
            item["PnL_Pct"] = np.nan
            item["PnL_USD"] = np.nan
            item["Thesis"] = latest_reason_map.get(tkr, "") if tkr != "CASH" else ""
            q_live = live_quotes_map.get(tkr) if (is_latest_hold_view and tkr != "CASH") else None
            if q_live:
                qt_t = f" ({q_live['quote_time_bj']})" if q_live.get("quote_time_bj") else ""
                item["QuoteTip"] = f"数据源: {q_live.get('source', '最新行情')}{qt_t}"
            else:
                item["QuoteTip"] = ""
            if tkr != "CASH":
                c_info = vwap_map.get(tkr)
                cur_loc = float(r_pos["LocalPx"])
                if c_info and cur_loc > 0:
                    vwap_loc = float(c_info["vwap_local"])
                    vwap_usd = float(c_info["vwap_usd"])
                    direction = c_info["direction"]
                    qty_abs = abs(float(r_pos["Shares"]))
                    cur_usd_per_sh = abs(float(r_pos["Value"])) / qty_abs if qty_abs > 1e-6 else 0.0
                    if direction == "多头":
                        pnl_loc_pct = (cur_loc - vwap_loc) / vwap_loc * 100.0 if vwap_loc > 0 else 0.0
                        pnl_usd_abs = (cur_usd_per_sh - vwap_usd) * qty_abs
                    else:
                        pnl_loc_pct = (vwap_loc - cur_loc) / vwap_loc * 100.0 if vwap_loc > 0 else 0.0
                        pnl_usd_abs = (vwap_usd - cur_usd_per_sh) * qty_abs
                    item["VWAP"] = vwap_loc
                    item["PnL_Pct"] = pnl_loc_pct
                    item["PnL_USD"] = pnl_usd_abs
                    cost_rows.append({
                        "代码": tkr,
                        "市场": r_pos["Market"],
                        "币种符号": r_pos["CurrSym"],
                        "方向": direction,
                        "建仓均价": vwap_loc,
                        "现价": cur_loc,
                        "浮盈亏%": pnl_loc_pct,
                        "浮盈亏$": pnl_usd_abs,
                        "权重%": r_pos["Pct"],
                    })
            enriched_pos.append(item)

        with st.container(border=True):
            mkt_parts = [f"US <b>{us_net_p:+.1f}%</b>"]
            if abs(hk_net_p) > 0.05 or any(x["MarketCode"] == "HK" for x in enriched_pos):
                mkt_parts.append(f"HK <b>{hk_net_p:+.1f}%</b>")
            if abs(cn_net_p) > 0.05 or any(x["MarketCode"] == "CN" for x in enriched_pos):
                mkt_parts.append(f"CN <b>{cn_net_p:+.1f}%</b>")
            mkt_inline_html = " · ".join(mkt_parts)

            st.markdown(
                f'<div class="sx-card-hdr">'
                f'<div class="sx-card-hdr-left">'
                f'<span class="sx-card-title">持仓资产台账</span>'
                f'<span style="font-size:0.76rem;color:#8A877E;">截至 {actual_end_ts.strftime("%Y-%m-%d")}</span>'
                f'</div>'
                f'<div class="sx-inline-stats">'
                f'<span>多头 <b style="color:{C_EXP_LONG};">+{long_p:.1f}%</b></span>'
                f'<span>空头 <b style="color:{C_EXP_SHORT};">{short_p:.1f}%</b></span>'
                f'<span>现金 <b>{cash_p:+.1f}%</b></span>'
                f'<span class="sx-sep">|</span>'
                f'<span>{mkt_inline_html}</span>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

            tb_c1, tb_c2, tb_c3 = st.columns([3.05, 1.05, 0.95])
            with tb_c1:
                hold_sort = ui_pills(
                    "持仓排序",
                    ["按仓位权重", "按浮盈亏金额", "按浮盈亏幅度"],
                    default="按仓位权重",
                    key="_sx_hold_sort",
                )

            stocks_only = [x for x in enriched_pos if x["Ticker"] != "CASH"]
            cash_only = [x for x in enriched_pos if x["Ticker"] == "CASH"]
            if hold_sort == "按浮盈亏金额":
                stocks_only.sort(key=lambda x: (-1e18 if pd.isna(x["PnL_USD"]) else float(x["PnL_USD"])), reverse=True)
            elif hold_sort == "按浮盈亏幅度":
                stocks_only.sort(key=lambda x: (-1e18 if pd.isna(x["PnL_Pct"]) else float(x["PnL_Pct"])), reverse=True)
            else:
                stocks_only.sort(key=lambda x: abs(float(x["Pct"])), reverse=True)
            ordered_pos = stocks_only + cash_only

            is_editing_hold = bool(st.session_state.get("_sx_edit_hold_open", False)) and bool(stocks_only)
            with tb_c2:
                hold_btn_lbl = "收起编辑" if is_editing_hold else "✎ 编辑逻辑 / 备注"
                if st.button(hold_btn_lbl, use_container_width=True, key="_sx_btn_hold_edit", disabled=(not stocks_only)):
                    if not desk_unlocked:
                        st.session_state["_sx_edit_hold_open"] = False
                        queue_toast("请先在左侧交易台输入管理口令解锁编辑权限")
                    else:
                        st.session_state["_sx_edit_hold_open"] = not is_editing_hold
                        st.session_state["_sx_hold_ed_rev"] = st.session_state.get("_sx_hold_ed_rev", 0) + 1
                    st.rerun()

            with tb_c3:
                export_hold_df = pd.DataFrame([
                    {
                        "代码": r["Ticker"],
                        "市场": r["Market"],
                        "方向": r["Type"],
                        "币种": r["Currency"],
                        "数量": r["Shares"],
                        "建仓均价": r["VWAP"],
                        "现价": r["LocalPx"],
                        "市值_USD": r["Value"],
                        "权重_%": r["Pct"],
                        "浮盈亏_%": r["PnL_Pct"],
                        "浮盈亏_USD": r["PnL_USD"],
                        "投研逻辑": r.get("Thesis", ""),
                    }
                    for r in ordered_pos
                ])
                st.download_button(
                    "导出持仓 CSV",
                    data=export_hold_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"songxi_holdings_{actual_end_ts.strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            if is_editing_hold and desk_unlocked:
                st.markdown(
                    '<div class="sx-edit-banner">'
                    '<span class="sx-edit-banner-t">编辑在途持仓 · 投研逻辑与备注</span>'
                    '<span class="sx-edit-banner-s">支持回车多行分点（如 1）... 2）...），清空即移除备注；如需更正历史成交价格请前往「交易流水 → ✎ 编辑流水」</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                hold_ed_rev = st.session_state.get("_sx_hold_ed_rev", 0)
                with st.form("_sx_hold_thesis_form", border=False):
                    submitted_theses = {}
                    for idx_h, r_h in enumerate(stocks_only):
                        tkr_h = r_h["Ticker"]
                        meta_h = get_market_meta(tkr_h)
                        b_mkt_h = f'<span class="sx-badge {meta_h["b_cls"]}">{h_esc(r_h["MarketCode"])}</span>'
                        b_side_h = (
                            '<span class="sx-badge sx-b-long">多头</span>'
                            if r_h["Type"] == "多头"
                            else '<span class="sx-badge sx-b-short">空头</span>'
                        )
                        px_d_h = 3 if r_h["MarketCode"] == "HK" else 2
                        sym_h = h_esc(r_h["CurrSym"])
                        px_part_h = (
                            f'{sym_h}{r_h["VWAP"]:,.{px_d_h}f} → {sym_h}{r_h["LocalPx"]:,.{px_d_h}f}'
                            if r_h.get("VWAP") is not None
                            else f'现价 {sym_h}{r_h["LocalPx"]:,.{px_d_h}f}'
                        )
                        pnl_u_h = r_h.get("PnL_USD")
                        pnl_part_h = (
                            f' · <span style="color:{color_for_pnl(pnl_u_h)};font-weight:600;">{fmt_signed_money(pnl_u_h, 0)}</span>'
                            if (pnl_u_h is not None and not pd.isna(pnl_u_h))
                            else ""
                        )
                        cm_l, cm_r = st.columns([1.35, 3.65])
                        with cm_l:
                            st.markdown(
                                f'<div class="sx-hold-ed-meta">'
                                f'<div class="sx-tkr-cell"><span class="sx-tkr-code">{h_esc(tkr_h)}</span>{b_mkt_h}{b_side_h}</div>'
                                f'<div class="sx-hold-ed-sub">权重 <b>{fmt_pct(r_h["Pct"], 1, signed=True)}</b>{pnl_part_h}<br>{px_part_h}</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                        with cm_r:
                            cur_thesis_h = str(r_h.get("Thesis", "") or "")
                            n_ln_h = max(2, cur_thesis_h.count("\n") + 1)
                            box_h = min(156, max(72, n_ln_h * 24 + 26))
                            submitted_theses[tkr_h] = st.text_area(
                                f"{tkr_h} 投研逻辑",
                                value=cur_thesis_h,
                                height=box_h,
                                placeholder=f"输入 {tkr_h} 核心投研逻辑、催化剂、估值或风控备注（支持回车换行）...",
                                label_visibility="collapsed",
                                key=f"_sx_ht_{hold_ed_rev}_{tkr_h}",
                            )
                        if idx_h < len(stocks_only) - 1:
                            st.markdown('<div class="sx-hold-ed-div"></div>', unsafe_allow_html=True)

                    hb1, hb2, _ = st.columns([1.15, 0.85, 3.2])
                    save_hold_ok = hb1.form_submit_button("保存逻辑修改", type="primary", use_container_width=True)
                    cancel_hold_ok = hb2.form_submit_button("取消", use_container_width=True)

                if cancel_hold_ok:
                    st.session_state["_sx_edit_hold_open"] = False
                    st.rerun()
                if save_hold_ok:
                    h_patches, changed_tkrs = plan_holdings_thesis_patches(
                        submitted_theses, latest_reason_map, campaign_map
                    )
                    if not h_patches:
                        st.session_state["_sx_edit_hold_open"] = False
                        queue_toast("未检测到投研逻辑变更")
                        st.rerun()
                    else:
                        ok_h, msg_h = apply_ledger_edits(h_patches, set(), orig_meta_by_rid)
                        if ok_h:
                            st.session_state["_sx_edit_hold_open"] = False
                            st.session_state["_sx_hold_ed_rev"] = hold_ed_rev + 1
                            preview_names = "、".join(changed_tkrs[:4]) + (" 等" if len(changed_tkrs) > 4 else "")
                            queue_toast(f"已更新 {len(changed_tkrs)} 只持仓逻辑（{preview_names}）")
                            st.rerun()
                        else:
                            st.error(msg_h)
            else:
                st.markdown(render_holdings_html_table(ordered_pos), unsafe_allow_html=True)
            if stale_names:
                st.caption("估值提示：部分标的当日沿用最近收盘或成交价估值 — " + " · ".join(stale_names))

        col_w, col_c = st.columns(2)
        with col_w:
            with st.container(border=True):
                st.markdown(
                    '<div class="sx-card-hdr"><span class="sx-card-title">仓位权重分布</span>'
                    '<span class="sx-inline-stats"><span>占净资产比例 (%)</span></span></div>',
                    unsafe_allow_html=True,
                )
                df_w = df_pos.assign(_abs=df_pos["Pct"].abs()).sort_values("_abs", ascending=True).copy()
                df_w["Label"] = df_w.apply(
                    lambda r: "CASH" if r["Ticker"] == "CASH" else f"{r['Ticker']}",
                    axis=1,
                )
                w_fills = [
                    C_EXP_CASH_FILL if r["Ticker"] == "CASH" else (C_EXP_LONG_FILL if r["Value"] >= 0 else C_EXP_SHORT_FILL)
                    for _, r in df_w.iterrows()
                ]
                w_lines = [
                    C_EXP_CASH if r["Ticker"] == "CASH" else (C_EXP_LONG if r["Value"] >= 0 else C_EXP_SHORT)
                    for _, r in df_w.iterrows()
                ]
                w_hover = [
                    f"<b>{h_esc(r['Ticker'])}</b> · {h_esc(r['Market'])}{h_esc(r['Type'])}<br>"
                    f"市值 {fmt_money(r['Value'])} · 权重 <b>{r['Pct']:+.2f}%</b>"
                    for _, r in df_w.iterrows()
                ]
                fig_w = go.Figure(
                    go.Bar(
                        y=df_w["Label"],
                        x=df_w["Pct"],
                        orientation="h",
                        text=[f"{p:+.1f}%" for p in df_w["Pct"]],
                        textposition="outside",
                        cliponaxis=False,
                        textfont=dict(size=10.8, color=C_SUB),
                        marker=make_bar_marker(w_fills, w_lines),
                        hovertext=w_hover,
                        hoverinfo="text",
                    )
                )
                fig_w.add_vline(x=0, line_width=1, line_color=C_BORDER_STRONG)
                fig_w.update_xaxes(ticksuffix="%", range=calc_hbar_range(df_w["Pct"], min_span=10.0, pad_mult=1.34))
                apply_chart_style(fig_w, height=max(280, len(df_w) * 34 + 44), showlegend=False, orientation="h")
                st.plotly_chart(fig_w, use_container_width=True, config={"displayModeBar": False})

        with col_c:
            with st.container(border=True):
                st.markdown(
                    '<div class="sx-card-hdr"><span class="sx-card-title">持仓成本浮盈亏幅度</span>'
                    '<span class="sx-inline-stats"><span>原币现价相对建仓均价 (%)</span></span></div>',
                    unsafe_allow_html=True,
                )
                if cost_rows:
                    df_cost = pd.DataFrame(cost_rows).sort_values("浮盈亏%", ascending=True).reset_index(drop=True)
                    df_cost["标签"] = df_cost.apply(
                        lambda r: f"{r['代码']} ({'空' if r['方向'] == '空头' else '多'})",
                        axis=1,
                    )
                    c_fills = [C_POS_FILL if v >= 0 else C_NEG_FILL for v in df_cost["浮盈亏%"]]
                    c_lines = [C_POS if v >= 0 else C_NEG for v in df_cost["浮盈亏%"]]
                    hover_texts = [
                        f"<b>{h_esc(r['代码'])}</b> · {h_esc(r['市场'])}{h_esc(r['方向'])}<br>"
                        f"均价 {h_esc(r['币种符号'])}{r['建仓均价']:,.{3 if r['市场'] == '港股' else 2}f} → "
                        f"现价 {h_esc(r['币种符号'])}{r['现价']:,.{3 if r['市场'] == '港股' else 2}f}<br>"
                        f"浮盈亏 <b>{fmt_signed_money(r['浮盈亏$'])}</b> ({r['浮盈亏%']:+.1f}%)"
                        for _, r in df_cost.iterrows()
                    ]
                    fig_c = go.Figure(
                        go.Bar(
                            y=df_cost["标签"],
                            x=df_cost["浮盈亏%"],
                            orientation="h",
                            marker=make_bar_marker(c_fills, c_lines),
                            text=[f"{v:+.1f}%" for v in df_cost["浮盈亏%"]],
                            textposition="outside",
                            cliponaxis=False,
                            textfont=dict(size=10.8, color=C_SUB),
                            hovertext=hover_texts,
                            hoverinfo="text",
                        )
                    )
                    fig_c.add_vline(x=0, line_width=1, line_color=C_BORDER_STRONG)
                    fig_c.update_xaxes(
                        ticksuffix="%",
                        range=calc_hbar_range(df_cost["浮盈亏%"], min_span=8.0, pad_mult=1.35),
                    )
                    apply_chart_style(fig_c, height=max(280, len(df_cost) * 34 + 44), showlegend=False, orientation="h")
                    st.plotly_chart(fig_c, use_container_width=True, config={"displayModeBar": False})
                else:
                    st.info("暂无可计算成本的股票持仓。")


# ------------------------------------------
# TAB 3: 极简一体化区间盈亏归因
# ------------------------------------------
with tab3:
    if df_perf_period.empty:
        st.info("该区间内暂无股票归因数据。")
    else:
        long_pnl = float(df_perf_period.loc[df_perf_period["类型"] == "多头", "总盈亏"].sum())
        short_pnl = float(df_perf_period.loc[df_perf_period["类型"] == "空头", "总盈亏"].sum())
        closed_pnl = float(df_perf_period.loc[df_perf_period["类型"] == "已平仓", "总盈亏"].sum())

        winners = df_perf_period[df_perf_period["总盈亏"] > 1.0]
        losers = df_perf_period[df_perf_period["总盈亏"] < -1.0]
        active_cnt = len(winners) + len(losers)
        win_rate_html = (
            f'<span class="sx-sep">|</span><span>胜率 <b>{len(winners) / active_cnt * 100:.0f}%</b> ({len(winners)}/{active_cnt})</span>'
            if active_cnt > 0
            else ""
        )

        with st.container(border=True):
            st.markdown(
                f'<div class="sx-card-hdr">'
                f'<div class="sx-card-hdr-left">'
                f'<span class="sx-card-title">区间单票盈亏归因</span>'
                f'<span class="sx-inline-hero" style="color:{color_for_pnl(period_net_pnl)};">{fmt_signed_money(period_net_pnl)}</span>'
                f'<span class="sx-pill {pill_cls_for_pnl(period_twr_ret)}">TWR {period_twr_ret * 100:+.2f}%</span>'
                f'</div>'
                f'<div class="sx-inline-stats">'
                f'<span>在途多头 <b style="color:{color_for_pnl(long_pnl)};">{fmt_signed_money(long_pnl)}</b></span>'
                f'<span>在途空头 <b style="color:{color_for_pnl(short_pnl)};">{fmt_signed_money(short_pnl)}</b></span>'
                f'<span>已平仓 <b style="color:{color_for_pnl(closed_pnl)};">{fmt_signed_money(closed_pnl)}</b></span>'
                f'{win_rate_html}'
                f'</div></div>',
                unsafe_allow_html=True,
            )

            attr_scope = ui_pills(
                "归因筛选",
                ["全部标的", "仅在途持仓", "仅已平仓", "Top 10 贡献与拖累"],
                default="全部标的",
                key="_sx_attr_scope",
            )

            sub_attr = df_perf_period.copy()
            if attr_scope == "仅在途持仓":
                sub_attr = sub_attr[sub_attr["类型"] != "已平仓"]
            elif attr_scope == "仅已平仓":
                sub_attr = sub_attr[sub_attr["类型"] == "已平仓"]
            elif attr_scope.startswith("Top 10"):
                sub_attr = sub_attr.assign(_a=sub_attr["总盈亏"].abs()).sort_values("_a", ascending=False).head(10).drop(columns="_a")

            eps = 25.0
            quiet_df = sub_attr[sub_attr["总盈亏"].abs() < eps]
            plot_pnl = sub_attr[sub_attr["总盈亏"].abs() >= eps].copy()

            if plot_pnl.empty:
                st.info("当前筛选范围内各标的盈亏变动均小于 $25。")
            else:
                plot_pnl = plot_pnl.sort_values("总盈亏", ascending=True).reset_index(drop=True)
                tag_map = {"多头": "多", "空头": "空", "已平仓": "平"}
                plot_pnl["标签"] = plot_pnl.apply(
                    lambda r: f"{r['代码']} ({tag_map.get(r['类型'], r['类型'])})",
                    axis=1,
                )
                p_fills = [C_POS_FILL if x >= 0 else C_NEG_FILL for x in plot_pnl["总盈亏"]]
                p_lines = [C_POS if x >= 0 else C_NEG for x in plot_pnl["总盈亏"]]
                pnl_hover = [
                    f"<b>{h_esc(r['代码'])}</b> · {h_esc(r['市场'])}{h_esc(r['类型'])}<br>"
                    f"区间净贡献 <b>{fmt_signed_money(r['总盈亏'])}</b> ({r['贡献%']:+.2f}%)<br>"
                    f"单票资本回报 {r['资本收益率%']:+.1f}%"
                    for _, r in plot_pnl.iterrows()
                ]
                fig_pnl = go.Figure(
                    go.Bar(
                        y=plot_pnl["标签"],
                        x=plot_pnl["总盈亏"],
                        orientation="h",
                        marker=make_bar_marker(p_fills, p_lines),
                        text=[f"{fmt_signed_money(v)} ({c:+.1f}%)" for v, c in zip(plot_pnl["总盈亏"], plot_pnl["贡献%"])],
                        textposition="outside",
                        cliponaxis=False,
                        textfont=dict(size=10.8, color=C_SUB),
                        hovertext=pnl_hover,
                        hoverinfo="text",
                    )
                )
                fig_pnl.add_vline(x=0, line_width=1, line_color=C_BORDER_STRONG)
                fig_pnl.update_xaxes(
                    tickprefix="$",
                    range=calc_hbar_range(plot_pnl["总盈亏"], min_span=500.0, pad_mult=1.42),
                )
                apply_chart_style(fig_pnl, height=max(300, len(plot_pnl) * 34 + 48), showlegend=False, orientation="h")
                fig_pnl.update_layout(margin=dict(l=16, r=32, t=8, b=12))
                st.plotly_chart(fig_pnl, use_container_width=True, config={"displayModeBar": False})

                if not quiet_df.empty:
                    st.caption("微小波动已折叠 (< $25)：" + "、".join(quiet_df["代码"].tolist()))

        with st.container(border=True):
            ah_l, ah_r = st.columns([3.8, 1.0])
            us_pnl = float(df_perf_period.loc[df_perf_period["市场码"] == "US", "总盈亏"].sum())
            hk_pnl = float(df_perf_period.loc[df_perf_period["市场码"] == "HK", "总盈亏"].sum())
            cn_pnl = float(df_perf_period.loc[df_perf_period["市场码"] == "CN", "总盈亏"].sum())
            with ah_l:
                st.markdown(
                    f'<div class="sx-card-hdr" style="border-bottom:none;margin-bottom:4px;padding-bottom:0;">'
                    f'<span class="sx-card-title">归因明细账本</span>'
                    f'<span class="sx-inline-stats"><span>US {fmt_signed_money(us_pnl)} · HK {fmt_signed_money(hk_pnl)} · CN {fmt_signed_money(cn_pnl)}</span></span></div>',
                    unsafe_allow_html=True,
                )
            with ah_r:
                st.download_button(
                    "导出归因 CSV",
                    data=df_perf_period.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"songxi_attribution_{actual_end_ts.strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            st.markdown(render_attribution_html_table(df_perf_period), unsafe_allow_html=True)


# ------------------------------------------
# TAB 4: 高定可换行备注与前端直改交易流水台账
# ------------------------------------------
with tab4:
    with st.container(border=True):
        f1, f2, f3, f4, f5 = st.columns([1.65, 0.9, 1.05, 1.1, 0.95])
        with f1:
            kw_search = st.text_input(
                "搜索流水",
                value="",
                placeholder="搜索代码、动作（如平空）或投资逻辑...",
                label_visibility="collapsed",
            )
        with f2:
            mkt_filter = st.selectbox(
                "市场筛选",
                ["全部市场", "美股", "港股", "A股", "资金"],
                label_visibility="collapsed",
            )
        with f3:
            scope_choice = st.selectbox(
                "时间范围",
                ["全量历史流水", "仅当前观察区间"],
                label_visibility="collapsed",
            )
        with f4:
            sort_mode = st.selectbox(
                "排序方式",
                ["最新日期优先", "最早日期优先", "按代码 A→Z", "按成交金额"],
                label_visibility="collapsed",
            )

        target_tx = df_tx_enriched.copy() if scope_choice == "全量历史流水" else df_tx_window.copy()
        if mkt_filter != "全部市场" and not target_tx.empty:
            target_tx = target_tx[target_tx["Market"] == mkt_filter]
        if kw_search.strip() and not target_tx.empty:
            q = kw_search.strip().lower()
            mask_kw = (
                target_tx["Ticker"].astype(str).str.lower().str.contains(q, regex=False)
                | target_tx["Effect"].astype(str).str.lower().str.contains(q, regex=False)
                | target_tx["Reason"].fillna("").astype(str).str.lower().str.contains(q, regex=False)
            )
            target_tx = target_tx[mask_kw]

        is_editing_blotter = bool(st.session_state.get("_sx_edit_blotter_open", False)) and (not target_tx.empty)
        with f5:
            blotter_btn_lbl = "收起编辑" if is_editing_blotter else "✎ 编辑流水"
            if st.button(blotter_btn_lbl, use_container_width=True, key="_sx_btn_blotter_edit", disabled=target_tx.empty):
                if not desk_unlocked:
                    st.session_state["_sx_edit_blotter_open"] = False
                    queue_toast("请先在左侧交易台输入管理口令解锁编辑权限")
                else:
                    st.session_state["_sx_edit_blotter_open"] = not is_editing_blotter
                    st.session_state["_sx_blotter_ed_rev"] = st.session_state.get("_sx_blotter_ed_rev", 0) + 1
                st.rerun()

        if target_tx.empty:
            st.info("当前筛选条件下暂无流水记录。")
        else:
            if sort_mode == "最新日期优先":
                display_df = target_tx.sort_values(["Date_Norm", "_seq"], ascending=[False, False])
            elif sort_mode == "最早日期优先":
                display_df = target_tx.sort_values(["Date_Norm", "_seq"], ascending=[True, True])
            elif sort_mode.startswith("按代码"):
                display_df = target_tx.sort_values(["Ticker", "Date_Norm"], ascending=[True, False])
            else:
                display_df = target_tx.assign(_abs_u=target_tx["Notional_USD"].abs()).sort_values(
                    ["_abs_u", "Date_Norm"], ascending=[False, False]
                ).drop(columns="_abs_u")

            eq_sub = display_df[display_df["Ticker"] != "CASH"]
            buy_sum_u = float(eq_sub.loc[eq_sub["Action"] == "BUY", "Notional_USD"].abs().sum()) if not eq_sub.empty else 0.0
            sell_sum_u = float(eq_sub.loc[eq_sub["Action"] == "SELL", "Notional_USD"].abs().sum()) if not eq_sub.empty else 0.0

            st.markdown(
                f'<div class="sx-card-hdr" style="margin-top:4px;">'
                f'<span class="sx-card-title">交易与资金流水</span>'
                f'<div class="sx-inline-stats">'
                f'<span>共 <b>{len(display_df)}</b> 笔</span>'
                f'<span class="sx-sep">|</span>'
                f'<span>买入/平空 <b>{fmt_money(buy_sum_u)}</b></span>'
                f'<span class="sx-sep">|</span>'
                f'<span>卖出/做空 <b>{fmt_money(sell_sum_u)}</b></span>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

            if is_editing_blotter and desk_unlocked:
                st.markdown(
                    '<div class="sx-edit-banner">'
                    '<span class="sx-edit-banner-t">更正交易与资金流水</span>'
                    '<span class="sx-edit-banner-s">双击单元格可直接更正错误成交价、数量、日期、代码、方向或备注，勾选「删除」可移除误录流水；保存后自动重算全历史净值与建仓均价</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                init_b_rows = []
                has_hk_blotter = False
                for _, r_b in display_df.iterrows():
                    rid_b = int(r_b["_row_id"])
                    orig_b = orig_meta_by_rid.get(rid_b)
                    if orig_b is None:
                        continue
                    if str(orig_b["Ticker"]).endswith(".HK"):
                        has_hk_blotter = True
                    init_b_rows.append({
                        "_rid": rid_b,
                        "删除": False,
                        "日期": r_b["Date_Norm"].date(),
                        "代码": str(orig_b["Ticker"]),
                        "指令": str(orig_b["Action"]),
                        "币种": str(r_b["Currency"]),
                        "数量 / 本金": float(abs(float(orig_b["Shares"]))),
                        "成交价 (原币)": float(
                            1.0
                            if (orig_b["Ticker"] == "CASH" and float(orig_b["Price"]) <= 0)
                            else orig_b["Price"]
                        ),
                        "投资逻辑 / 备注": str(orig_b["Reason"]),
                    })

                all_whole_qty = all(
                    abs(float(x["数量 / 本金"]) - round(float(x["数量 / 本金"]))) < 1e-4 for x in init_b_rows
                )
                init_b_df = pd.DataFrame(init_b_rows).set_index("_rid")
                b_rev = st.session_state.get("_sx_blotter_ed_rev", 0)
                sig_rids = sum((i + 1) * (int(x) + 1) for i, x in enumerate(init_b_df.index))
                b_ed_key = f"_sx_blotter_de_{b_rev}_{len(init_b_df)}_{sig_rids}"
                ed_h = min(540, max(155, len(init_b_df) * 36 + 48))

                with st.form("_sx_blotter_edit_form", border=False):
                    edited_b_df = st.data_editor(
                        init_b_df,
                        hide_index=True,
                        use_container_width=True,
                        height=ed_h,
                        disabled=["币种"],
                        column_config={
                            "删除": st.column_config.CheckboxColumn("删除", width="small", default=False),
                            "日期": st.column_config.DateColumn("日期", format="YYYY-MM-DD", required=True),
                            "代码": st.column_config.TextColumn("证券代码", width="small", required=True),
                            "指令": st.column_config.SelectboxColumn(
                                "指令",
                                options=["BUY", "SELL", "DEPOSIT", "WITHDRAW"],
                                width="small",
                                required=True,
                            ),
                            "币种": st.column_config.TextColumn("原币", width="small"),
                            "数量 / 本金": st.column_config.NumberColumn(
                                "数量 / 本金",
                                min_value=0.0,
                                step=1.0,
                                format="%.0f" if all_whole_qty else "%.2f",
                                required=True,
                            ),
                            "成交价 (原币)": st.column_config.NumberColumn(
                                "成交价 (原币)",
                                min_value=0.0,
                                format="%.3f" if has_hk_blotter else "%.2f",
                                required=True,
                            ),
                            "投资逻辑 / 备注": st.column_config.TextColumn("投资逻辑 / 备注", width="large"),
                        },
                        key=b_ed_key,
                    )
                    bb1, bb2, _ = st.columns([1.15, 0.85, 3.2])
                    save_b_ok = bb1.form_submit_button("保存流水更正", type="primary", use_container_width=True)
                    cancel_b_ok = bb2.form_submit_button("取消", use_container_width=True)

                if cancel_b_ok:
                    st.session_state["_sx_edit_blotter_open"] = False
                    st.rerun()
                if save_b_ok:
                    b_patches, b_deletes, b_errs = plan_blotter_edits(edited_b_df, orig_meta_by_rid)
                    if b_errs:
                        st.error("请修正以下输入后再保存：\n- " + "\n- ".join(b_errs))
                    elif not b_patches and not b_deletes:
                        st.session_state["_sx_edit_blotter_open"] = False
                        queue_toast("未检测到流水变更")
                        st.rerun()
                    else:
                        ok_b, msg_b = apply_ledger_edits(b_patches, b_deletes, orig_meta_by_rid)
                        if ok_b:
                            st.session_state["_sx_edit_blotter_open"] = False
                            st.session_state["_sx_blotter_ed_rev"] = b_rev + 1
                            act_parts = []
                            if b_patches:
                                act_parts.append(f"更正 {len(b_patches)} 笔")
                            if b_deletes:
                                act_parts.append(f"删除 {len(b_deletes)} 笔")
                            queue_toast("流水已同步云端（" + "，".join(act_parts) + "），净值与均价已自动重算")
                            st.rerun()
                        else:
                            st.error(msg_b)
            else:
                st.markdown(render_blotter_html_table(display_df), unsafe_allow_html=True)

st.markdown(
    f'<div class="sx-footer">'
    f'<span>SONGXI CAPITAL &nbsp;·&nbsp; PORTFOLIO MANAGEMENT SYSTEM</span>'
    f'<span>TIME-WEIGHTED UNITIZED NAV (TWR) &nbsp;·&nbsp; USD BASE &nbsp;·&nbsp; {date_str}</span>'
    f'</div>',
    unsafe_allow_html=True,
)

# 60s 无感实时行情心跳：在用户未处于任何表单/输入编辑态时自动刷新最新市价
_is_user_editing = (
    bool(st.session_state.get("_sx_edit_hold_open", False))
    or bool(st.session_state.get("_sx_edit_blotter_open", False))
    or bool(st.session_state.get("show_preview", False))
    or bool(st.session_state.get("_close_sel_tkrs"))
    or bool(str(st.session_state.get("_raw_tkr_input", "")).strip())
)
if auto_refresh_on and (not _is_user_editing) and hasattr(st, "fragment"):
    @st.fragment(run_every=60)
    def _sx_live_quote_heartbeat():
        last_full = float(st.session_state.get("_sx_last_full_run_ts", datetime.now().timestamp()))
        if datetime.now().timestamp() - last_full >= 52.0:
            st.rerun()

    _sx_live_quote_heartbeat()
