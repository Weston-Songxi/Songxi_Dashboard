import html
import re
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
# 2. 商业级视觉设计系统 — Editorial Ivory & Institutional Ink
# ==========================================
C_INK = "#151513"
C_SUB = "#52504A"
C_MUTED = "#858178"
C_BORDER = "#E4DFD2"
C_BORDER_STRONG = "#D6D0C0"
C_CARD = "#FDFCF9"
C_BG = "#F5F3EC"
C_ACCENT = "#A64B2A"

# 敞口语义色（与盈亏红绿严格解耦）
C_EXP_LONG = "#1D3B63"
C_EXP_SHORT = "#5C6F84"
C_EXP_CASH = "#BFB9AA"

# 盈亏语义色（中资买方红涨绿跌调色，温润克制）
C_POS = "#B43E2F"
C_NEG = "#1F6E54"
C_FLAT = "#7A776E"

# 曲线语义色
C_NAV = "#151513"
C_SPY = "#9A958B"
C_DD = "#A64B2A"

CHART_FONT = dict(
    family="Inter, -apple-system, BlinkMacSystemFont, PingFang SC, Noto Sans SC, Microsoft YaHei, sans-serif",
    size=12,
    color=C_INK,
)

DEFAULT_FX_PER_USD = {"USD": 1.0, "HKD": 7.78, "CNY": 7.25}
FX_BOUNDS = {"HKD": (7.40, 8.20), "CNY": (5.80, 8.80)}

st.markdown(
    """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root, html, body { color-scheme: light; }
html, body, [class*="css"] { font-family: Inter, -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", "Microsoft YaHei", sans-serif; -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale; }
.stApp { background: #F5F3EC; color: #151513; }
header[data-testid="stHeader"] { background: rgba(245, 243, 236, 0.84) !important; backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px); border-bottom: 1px solid rgba(228, 223, 210, 0.55); }
.block-container { padding-top: 1.15rem; padding-bottom: 3.2rem; max-width: min(1320px, 100%); }
[data-testid="stSidebar"] { background: #ECE8DD; border-right: 1px solid #DDD7C8; }
[data-testid="stSidebar"] .block-container { padding-top: 0.95rem; padding-bottom: 2.2rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p, [data-testid="stSidebar"] label { color: #2A2926; }
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"], section.main [data-testid="stVerticalBlockBorderWrapper"] { background: #FDFCF9; border: 1px solid #E4DFD2 !important; border-radius: 14px !important; box-shadow: 0 1px 2px rgba(21, 21, 19, 0.025), 0 6px 20px rgba(21, 21, 19, 0.018); }
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] { background: #FAF8F2 !important; border: 1px solid #DAD4C5 !important; border-radius: 12px !important; box-shadow: 0 1px 3px rgba(21, 21, 19, 0.03) !important; }
.sx-desk-hdr { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 2px 0 10px 0; border-bottom: 1px solid #DAD4C5; margin-bottom: 10px; }
.sx-desk-brand { display: flex; align-items: center; gap: 9px; }
.sx-monogram { width: 30px; height: 30px; border-radius: 8px; background: #151513; color: #FDFCF9; font-family: "Newsreader", Georgia, serif; font-size: 0.88rem; font-weight: 600; letter-spacing: 0.03em; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; box-shadow: 0 1px 3px rgba(21, 21, 19, 0.16); }
.sx-desk-eyebrow { font-size: 0.64rem; font-weight: 700; letter-spacing: 0.09em; color: #858178; text-transform: uppercase; line-height: 1.1; }
.sx-desk-title { font-family: "Newsreader", "Songti SC", Georgia, serif; font-size: 1.12rem; font-weight: 600; color: #151513; line-height: 1.2; margin-top: 1px; }
.sx-desk-acct { background: #FAF8F2; border: 1px solid #DAD4C5; border-radius: 11px; padding: 10px 12px; margin: 0 0 10px 0; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px 12px; }
.sx-desk-acct-item { min-width: 0; }
.sx-desk-acct-k { font-size: 0.65rem; font-weight: 600; letter-spacing: 0.05em; color: #858178; text-transform: uppercase; }
.sx-desk-acct-v { font-family: "JetBrains Mono", Inter, monospace; font-size: 0.88rem; font-weight: 600; color: #151513; font-variant-numeric: tabular-nums lining-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-top: 1px; }
.sx-masthead { container-type: inline-size; background: #FDFCF9; border: 1px solid #E4DFD2; border-radius: 16px; padding: 20px 26px 0 26px; margin-bottom: 14px; box-shadow: 0 1px 3px rgba(21, 21, 19, 0.025), 0 8px 24px rgba(21, 21, 19, 0.02); overflow: hidden; }
.sx-eyebrow-row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px 16px; padding-bottom: 12px; border-bottom: 1px solid #EFECE2; font-size: 0.70rem; letter-spacing: 0.08em; text-transform: uppercase; color: #858178; font-weight: 600; }
.sx-brand-left { display: inline-flex; align-items: center; gap: 8px; }
.sx-live-dot { width: 7px; height: 7px; border-radius: 50%; background: #1F6E54; box-shadow: 0 0 0 3px rgba(31, 110, 84, 0.14); display: inline-block; }
.sx-fx-strip { font-family: "JetBrains Mono", Inter, monospace; font-size: 0.71rem; letter-spacing: 0.01em; text-transform: none; color: #52504A; font-weight: 500; background: #F5F3EC; border: 1px solid #E4DFD2; padding: 3px 10px; border-radius: 999px; }
.sx-hero-row { display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 16px 28px; padding: 16px 0 18px 0; }
.sx-title { font-family: "Newsreader", "Songti SC", "Noto Serif SC", Georgia, serif; font-size: 2.10rem; font-weight: 500; color: #151513; margin: 0; line-height: 1.15; letter-spacing: -0.015em; }
.sx-subtitle { font-size: 0.82rem; color: #6B6860; margin-top: 5px; letter-spacing: 0.01em; }
.sx-hero-metrics { display: flex; align-items: flex-end; gap: 24px; flex-wrap: wrap; }
.sx-hero-block { display: flex; flex-direction: column; align-items: flex-end; }
@media (max-width: 720px) { .sx-hero-block { align-items: flex-start; } }
.sx-hero-nav-lbl { font-size: 0.68rem; letter-spacing: 0.08em; text-transform: uppercase; color: #858178; font-weight: 600; margin-bottom: 4px; }
.sx-hero-val-row { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.sx-hero-nav-val { font-family: "Newsreader", Georgia, serif; font-size: 2.22rem; font-weight: 500; color: #151513; line-height: 1; font-variant-numeric: tabular-nums lining-nums; }
.sx-pill { display: inline-flex; align-items: center; padding: 3px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; font-variant-numeric: tabular-nums; letter-spacing: 0.01em; }
.sx-pill-pos { background: rgba(180, 62, 47, 0.10); color: #B43E2F; border: 1px solid rgba(180, 62, 47, 0.18); }
.sx-pill-neg { background: rgba(31, 110, 84, 0.10); color: #1F6E54; border: 1px solid rgba(31, 110, 84, 0.18); }
.sx-pill-flat { background: rgba(133, 129, 120, 0.11); color: #52504A; border: 1px solid rgba(133, 129, 120, 0.18); }
.sx-kpi-grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 1px; background: #EAE5D9; border-top: 1px solid #EAE5D9; border-bottom: 1px solid #EAE5D9; margin: 0 -26px; }
@container (max-width: 1020px) { .sx-kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@container (max-width: 560px) { .sx-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 1180px) { .sx-kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 640px) { .sx-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.sx-kpi-cell { background: #FDFCF9; padding: 13px 18px 14px 18px; min-width: 0; overflow: hidden; display: flex; flex-direction: column; justify-content: space-between; }
.sx-kpi-lbl { font-size: 0.68rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #858178; margin-bottom: 5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sx-kpi-val { font-size: 1.12rem; font-weight: 600; color: #151513; line-height: 1.22; font-variant-numeric: tabular-nums lining-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sx-kpi-sub { font-size: 0.73rem; color: #6B6860; margin-top: 4px; font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sx-exp-footer { margin: 0 -26px; padding: 8px 26px 10px 26px; background: #F9F7F1; display: flex; flex-direction: column; gap: 6px; }
.sx-exp-bar { display: flex; height: 5px; width: 100%; border-radius: 999px; overflow: hidden; background: #E8E3D6; gap: 1px; }
.sx-exp-legend { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px 16px; font-size: 0.71rem; color: #6B6860; font-variant-numeric: tabular-nums; }
.sx-exp-leg-items { display: inline-flex; align-items: center; gap: 14px; flex-wrap: wrap; }
.sx-leg-dot { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }
.sx-window-badge { display: flex; align-items: center; justify-content: flex-end; gap: 10px; flex-wrap: wrap; font-size: 0.76rem; color: #52504A; font-variant-numeric: tabular-nums; padding: 6px 12px; background: #FDFCF9; border: 1px solid #E4DFD2; border-radius: 10px; }
@media (max-width: 820px) { .sx-window-badge { justify-content: flex-start; } }
.sx-card-hdr { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 6px 14px; margin: 0 0 10px 0; padding-bottom: 9px; border-bottom: 1px solid #EFECE2; }
.sx-card-title { font-family: "Newsreader", "Songti SC", "Noto Serif SC", Georgia, serif; font-size: 1.08rem; font-weight: 500; color: #151513; letter-spacing: -0.005em; }
.sx-card-note { font-size: 0.74rem; color: #858178; font-variant-numeric: tabular-nums; }
.sx-stat-strip { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 10px 0 12px 0; }
@media (max-width: 900px) { .sx-stat-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 520px) { .sx-stat-strip { grid-template-columns: 1fr; } }
.sx-stat-card { background: #FDFCF9; border: 1px solid #E4DFD2; border-radius: 12px; padding: 12px 15px; min-width: 0; box-shadow: 0 1px 2px rgba(21, 21, 19, 0.02); }
.sx-stat-card .k { font-size: 0.69rem; color: #858178; font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sx-stat-card .v { font-size: 1.12rem; font-weight: 600; color: #151513; margin-top: 4px; font-variant-numeric: tabular-nums lining-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sx-stat-card .s { font-size: 0.73rem; color: #6B6860; margin-top: 3px; font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sx-mkt-badge { display: flex; flex-direction: column; gap: 5px; padding: 8px 10px; border-radius: 9px; font-size: 0.76rem; font-weight: 500; margin: 2px 0 9px 0; border: 1px solid #DFD9C9; background: #F4F1E8; color: #2A2926; font-variant-numeric: tabular-nums; width: 100%; box-sizing: border-box; }
.sx-mkt-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
.sx-mkt-pos { padding-top: 5px; border-top: 1px dashed #DAD4C5; font-size: 0.72rem; color: #52504A; }
.sx-tag { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 0.66rem; font-weight: 700; letter-spacing: 0.04em; }
.sx-tag-us { background: #E4ECF4; color: #1D3B63; }
.sx-tag-hk { background: #F5E7E1; color: #9A4226; }
.sx-tag-cn { background: #F3EBDA; color: #7C581E; }
.sx-close-box { background: #F4F1E8; border: 1px solid #DFD9C9; border-radius: 9px; padding: 8px 11px; margin: 6px 0 10px 0; font-size: 0.75rem; font-variant-numeric: tabular-nums; display: flex; flex-direction: column; gap: 3px; }
.sx-close-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid #E4DFD2; background: transparent; margin-bottom: 6px; }
.stTabs [data-baseweb="tab"] { padding: 10px 18px; font-size: 0.89rem; font-weight: 500; color: #6B6860; background: transparent; letter-spacing: 0.015em; border-radius: 8px 8px 0 0; }
.stTabs [data-baseweb="tab"]:hover { color: #151513; background: rgba(228, 223, 210, 0.30); }
.stTabs [aria-selected="true"] { color: #151513 !important; font-weight: 600 !important; border-bottom: 2px solid #A64B2A !important; }
div[data-testid="stExpander"] { background: #FDFCF9; border: 1px solid #E4DFD2; border-radius: 12px; }
[data-testid="stSidebar"] div[data-testid="stExpander"] { background: #FAF8F2; border: 1px solid #DAD4C5; }
.stButton > button[kind="primary"], .stButton > button[data-testid="baseButton-primary"] { background: #151513 !important; border-color: #151513 !important; color: #FDFCF9 !important; border-radius: 9px; font-weight: 500; letter-spacing: 0.02em; box-shadow: 0 1px 2px rgba(21, 21, 19, 0.12); transition: all 0.15s ease; }
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="baseButton-primary"]:hover { background: #A64B2A !important; border-color: #A64B2A !important; }
.stButton > button, .stDownloadButton > button { border-radius: 9px; border-color: #D8D2C3; background: #FDFCF9; color: #151513; font-weight: 500; font-size: 0.84rem; transition: all 0.14s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: #A64B2A; color: #A64B2A; background: #FFFFFF; }
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div { border-radius: 8px !important; background: #FFFFFF !important; border-color: #D8D2C3 !important; }
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; border: 1px solid #EAE5D9; }
.sx-footer { margin-top: 28px; padding-top: 14px; border-top: 1px solid #E4DFD2; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px 16px; font-size: 0.70rem; letter-spacing: 0.06em; color: #858178; text-transform: uppercase; }
footer { visibility: hidden; }
.plotly-notifier, .modebar { display: none !important; }
</style>""",
    unsafe_allow_html=True,
)


# ==========================================
# 3. 通用安全格式化、控件记忆与多市场代码工具
# ==========================================
def h_esc(val) -> str:
    return html.escape(str(val if val is not None else ""), quote=True)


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
        return {"market": "CASH", "market_cn": "现金", "ccy": "USD", "sym": "$", "tag_cls": "sx-tag-us"}
    if t.endswith(".HK"):
        return {"market": "HK", "market_cn": "港股", "ccy": "HKD", "sym": "HK$", "tag_cls": "sx-tag-hk"}
    if t.endswith((".SS", ".SZ", ".BJ")):
        return {"market": "CN", "market_cn": "A股", "ccy": "CNY", "sym": "¥", "tag_cls": "sx-tag-cn"}
    return {"market": "US", "market_cn": "美股", "ccy": "USD", "sym": "$", "tag_cls": "sx-tag-us"}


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


def style_pnl_col(col):
    out = []
    for v in col:
        try:
            x = float(v)
        except (TypeError, ValueError):
            out.append(f"color: {C_MUTED}")
            continue
        if pd.isna(x) or abs(x) < 1e-6:
            out.append(f"color: {C_MUTED}")
        elif x > 0:
            out.append(f"color: {C_POS}; font-weight: 600")
        else:
            out.append(f"color: {C_NEG}; font-weight: 600")
    return out


def style_exposure_dir(col):
    out = []
    for v in col:
        s = str(v)
        if "多" in s or s == "买入":
            out.append(f"color: {C_EXP_LONG}; font-weight: 600")
        elif "空" in s or s == "卖出":
            out.append(f"color: {C_EXP_SHORT}; font-weight: 600")
        elif "转入" in s or "入金" in s:
            out.append(f"color: {C_POS}; font-weight: 600")
        else:
            out.append(f"color: {C_MUTED}; font-weight: 500")
    return out


def calc_hbar_range(series, min_span=8.0, pad_mult=1.38):
    clean = pd.to_numeric(pd.Series(series), errors="coerce").dropna()
    if clean.empty:
        return [-min_span, min_span]
    lo = float(clean.min())
    hi = float(clean.max())
    span = max(abs(lo), abs(hi), min_span / pad_mult)
    if lo >= 0:
        left = -max(span * 0.07, min_span * 0.08)
        right = max(hi * pad_mult, min_span)
    elif hi <= 0:
        left = -max(abs(lo) * pad_mult, min_span)
        right = max(span * 0.07, min_span * 0.08)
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
        plot_bgcolor="#FDFCF9",
        margin=dict(l=14, r=22, t=28 if showlegend else 14, b=14),
        showlegend=showlegend,
        legend=dict(
            orientation="h",
            y=1.07,
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12, color=C_SUB),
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
            gridcolor="#EFECE2",
            zeroline=False,
            linecolor=C_BORDER,
            tickfont=dict(size=11, color=C_MUTED),
        )
        fig.update_yaxes(
            showgrid=False,
            zeroline=False,
            linecolor=C_BORDER,
            tickfont=dict(size=11.5, color=C_INK),
        )
    else:
        fig.update_xaxes(
            showgrid=False,
            zeroline=False,
            linecolor=C_BORDER,
            tickfont=dict(size=11, color=C_MUTED),
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="#EFECE2",
            zeroline=False,
            linecolor=C_BORDER,
            tickfont=dict(size=11, color=C_MUTED),
        )
    return fig


flush_toast()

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


@st.cache_data(ttl=600, show_spinner=False)
def load_data():
    cols = ["Date", "Ticker", "Action", "Shares", "Price", "Reason"]
    try:
        df = conn.read(ttl=600)
        if df is None or len(df) == 0:
            return pd.DataFrame(columns=cols)
        for c in cols:
            if c not in df.columns:
                df[c] = "" if c in ("Ticker", "Action", "Reason") else 0.0
        df = df[cols].copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"])
        df["Shares"] = pd.to_numeric(df["Shares"], errors="coerce").fillna(0.0)
        df["Price"] = pd.to_numeric(df["Price"], errors="coerce").fillna(0.0)
        df["Action"] = df["Action"].astype(str).str.upper().str.strip()
        df["Ticker"] = df["Ticker"].apply(lambda x: normalize_ticker(x, "AUTO"))
        df["Reason"] = df["Reason"].fillna("").astype(str)
        df = df[df["Ticker"] != ""].reset_index(drop=True)
        return df
    except Exception as e:
        if "429" in str(e):
            st.warning("行情或表格接口触发限流，已回退至最近缓存。")
        else:
            st.error(f"数据读取异常: {e}")
        return pd.DataFrame(columns=cols)


def _clean_sheet_df(raw_df, cols):
    if raw_df is None or not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        return pd.DataFrame(columns=cols)
    df = raw_df.copy()
    for c in cols:
        if c not in df.columns:
            df[c] = "" if c in ("Ticker", "Action", "Reason") else 0.0
    df = df[cols]
    valid_mask = (
        df["Ticker"].notna()
        & (df["Ticker"].astype(str).str.strip() != "")
        & (df["Ticker"].astype(str).str.lower() != "nan")
    )
    return df[valid_mask].reset_index(drop=True)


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
# 5. 时区安全多市场行情与汇率引擎
# ==========================================
def _positive(x):
    try:
        v = float(x)
        return v if (not pd.isna(v) and v > 0) else None
    except (TypeError, ValueError):
        return None


def _to_local_date_index(idx) -> pd.DatetimeIndex:
    dates = []
    for ts in idx:
        t = pd.Timestamp(ts)
        dates.append(pd.Timestamp(year=t.year, month=t.month, day=t.day))
    return pd.DatetimeIndex(dates)


def _extract_yf_field(raw: pd.DataFrame, field: str, tickers_list: list) -> pd.DataFrame:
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
    out.index = _to_local_date_index(out.index)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


@st.cache_data(ttl=600, show_spinner=False)
def _download_group_history(tickers_tuple: tuple, start_date_str: str):
    if not tickers_tuple:
        return pd.DataFrame()
    start_ts = pd.to_datetime(start_date_str)
    buffer_date = (start_ts - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    t_list = list(tickers_tuple)
    try:
        raw = yf.download(t_list, start=buffer_date, auto_adjust=True, progress=False)
    except Exception:
        return pd.DataFrame()
    return _extract_yf_field(raw, "Close", t_list)


@st.cache_data(ttl=600, show_spinner=False)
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


def get_market_bundle(tickers: list, start_date):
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
    with st.spinner("正在同步美股 · 港股 · A股行情与汇率..."):
        for grp in (us_list, hk_list, cn_list):
            if grp:
                c_df = _download_group_history(tuple(grp), start_str)
                if not c_df.empty:
                    close_parts.append(c_df)

        fx_df = pd.DataFrame()
        fx_needed = []
        if hk_list:
            fx_needed.append("USDHKD=X")
        if cn_list:
            fx_needed.append("USDCNY=X")
        if fx_needed:
            fx_raw = _download_group_history(tuple(fx_needed), start_str)
            if not fx_raw.empty:
                fx_df = fx_raw.copy()

    if close_parts:
        merged_close = pd.concat(close_parts, axis=1).sort_index()
        merged_close = merged_close[~merged_close.index.duplicated(keep="last")]
        non_empty = merged_close.dropna(how="all")
        if not non_empty.empty:
            last_real_date = non_empty.index.max()
            daily_idx = pd.date_range(start=non_empty.index.min(), end=last_real_date, freq="D")
            price_data = merged_close.reindex(daily_idx).ffill()
            st.session_state["_last_price_data"] = price_data
        else:
            price_data = st.session_state.get("_last_price_data", pd.DataFrame())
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
        elif not fx_clean.index.empty:
            fx_clean[ccy] = spot_fx[ccy]

    return price_data, fx_clean, spot_fx


@st.cache_data(ttl=25, show_spinner=False)
def get_anytime_price(ticker: str):
    t = normalize_ticker(ticker)
    if not t or t == "CASH":
        return 1.0, "美元本金"
    meta = get_market_meta(t)
    mkt = meta["market"]
    tk = yf.Ticker(t)

    if mkt == "US":
        try:
            h = tk.history(period="2d", interval="1m", prepost=True, auto_adjust=True)
            if h is not None and not h.empty:
                s = h["Close"].dropna()
                if not s.empty:
                    px = _positive(s.iloc[-1])
                    if px:
                        ts = s.index[-1]
                        try:
                            et = ts.tz_convert("America/New_York")
                            mins = et.hour * 60 + et.minute
                            in_reg = (et.weekday() < 5) and (570 <= mins < 960)
                            return px, ("美股盘中" if in_reg else "盘前/盘后")
                        except Exception:
                            return px, "最新成交"
        except Exception:
            pass

    last = prev = None
    try:
        fi = tk.fast_info
        last = _positive(getattr(fi, "last_price", None))
        prev = _positive(getattr(fi, "previous_close", None))
    except Exception:
        pass

    if mkt in ("HK", "CN"):
        try:
            h_intra = tk.history(period="2d", interval="5m", prepost=False, auto_adjust=True)
            if h_intra is not None and not h_intra.empty:
                s = h_intra["Close"].dropna()
                if not s.empty:
                    px = _positive(s.iloc[-1])
                    if px:
                        return px, f"{meta['market_cn']}最新"
        except Exception:
            pass

    if last:
        return last, f"{meta['market_cn']}最新"

    try:
        h5 = tk.history(period="10d", interval="1d", auto_adjust=True, prepost=False)
        if h5 is not None and not h5.empty:
            s = h5["Close"].dropna()
            if not s.empty:
                px = _positive(s.iloc[-1])
                if px:
                    return px, "最近收盘"
    except Exception:
        pass

    if prev:
        return prev, "昨收"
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
        else:
            prior = fx_data.index[fx_data.index <= d_norm]
            if not prior.empty:
                v = fx_data.loc[prior[-1], ccy]
                if pd.notna(v) and float(v) > 0:
                    per_usd = float(v)
    return 1.0 / per_usd if per_usd > 0 else 1.0


def _order_priority(row) -> int:
    t = row["Ticker"]
    s = float(row["Shares"])
    a = str(row["Action"]).upper()
    if t == "CASH":
        return 0 if (s > 0 and a != "WITHDRAW") else 2
    return 1


def _classify_trade_effect(prev_sh: float, new_sh: float) -> str:
    if abs(prev_sh) < 0.5:
        return "建仓做多" if new_sh > 0 else "建仓做空"
    if prev_sh >= 0.5:
        if new_sh > prev_sh:
            return "加仓多头"
        if new_sh >= 0.5:
            return "减仓多头"
        if abs(new_sh) < 0.5:
            return "平多清仓"
        return "反手做空"
    if new_sh < prev_sh:
        return "加仓空头"
    if new_sh <= -0.5:
        return "减仓空头"
    if abs(new_sh) < 0.5:
        return "平空清仓"
    return "反手做多"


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

    def exec_row(row, d_ref):
        nonlocal cash_usd, paid_in_usd, units, prev_unit_nav
        t = row["Ticker"]
        s = float(row["Shares"])
        p_local = float(row["Price"])
        a = str(row["Action"]).upper()
        meta = get_market_meta(t)
        fx_mult = _fx_mult_on_day(meta["ccy"], d_ref, fx_data, spot_fx)

        if t == "CASH" or a in ("DEPOSIT", "WITHDRAW"):
            signed_cf = -abs(s) if a == "WITHDRAW" else s
            nav_ref = prev_unit_nav if (units > 1e-9 and prev_unit_nav > 0) else 1.0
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
        is_sell = (a == "SELL") or (a not in ("BUY",) and s < 0)
        prev_sh = holdings.get(t, 0.0)
        if is_sell:
            cash_usd += notional_usd
            new_sh = prev_sh - qty
            holdings[t] = new_sh
            signed_sh = -qty
            signed_usd = notional_usd
        else:
            cash_usd -= notional_usd
            new_sh = prev_sh + qty
            holdings[t] = new_sh
            signed_sh = qty
            signed_usd = -notional_usd

        effect_lbl = _classify_trade_effect(prev_sh, new_sh)
        enriched_tx_rows.append({
            **row.to_dict(),
            "Shares": signed_sh,
            "Action": "SELL" if is_sell else "BUY",
            "Effect": effect_lbl,
            "PostShares": 0.0 if abs(new_sh) < 1e-6 else new_sh,
            "Currency": meta["ccy"],
            "CurrSym": meta["sym"],
            "Market": meta["market_cn"],
            "FX_To_USD": fx_mult,
            "Notional_Local": signed_sh * p_local,
            "Notional_USD": -signed_usd,
        })

    for _, r in past_trans.iterrows():
        exec_row(r, r["Date_Norm"])

    nav_rows = []
    daily_snapshots = {}

    for d in full_dates:
        d_norm = d.normalize()

        if d_norm in trans_grouped.groups:
            for _, r in trans_grouped.get_group(d_norm).iterrows():
                exec_row(r, d_norm)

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
            if (
                price_data.empty
                or (t_h not in price_data.columns)
                or pd.isna(price_data.loc[d_norm, t_h] if d_norm in price_data.index else np.nan)
            ):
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

        total_assets = cash_usd + mkt_val_usd
        if units > 1e-9:
            unit_nav = total_assets / units
            if unit_nav > 0:
                prev_unit_nav = unit_nav
        else:
            unit_nav = prev_unit_nav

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
            new_net = prev_net + s

            if abs(prev_net) < 1e-6:
                net_shares = new_net
                open_cost_local = abs(s) * p_loc
                open_cost_usd = abs(s) * p_usd
            elif abs(new_net) < 1e-6:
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
        if not stock_tx.empty:
            t_sub = stock_tx[stock_tx["Ticker"] == t]
            if not t_sub.empty:
                buys = t_sub[t_sub["Action"] == "BUY"]
                sells = t_sub[t_sub["Action"] == "SELL"]
                cost_buy_usd = float(buys["Notional_USD"].abs().sum())
                proceeds_sell_usd = float(sells["Notional_USD"].abs().sum())

        net_invest_usd = cost_buy_usd - proceeds_sell_usd
        pnl_usd = (val_e - val_s) - net_invest_usd
        capital_used = abs(val_s) + cost_buy_usd
        if capital_used < 1e-6 and proceeds_sell_usd > 0:
            capital_used = proceeds_sell_usd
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
# 7. 初始化数据与净值序列
# ==========================================
df_trans = load_data()
if not df_trans.empty:
    min_db_date = df_trans["Date"].min().date()
    st.session_state["sys_start_date"] = min_db_date
else:
    st.session_state["sys_start_date"] = date.today()

if not df_trans.empty:
    stock_tickers = df_trans[df_trans["Ticker"] != "CASH"]["Ticker"].unique().tolist()
    price_data, fx_data, spot_fx = get_market_bundle(stock_tickers, st.session_state["sys_start_date"])
    df_nav_full, daily_snapshots, df_tx_enriched = calculate_full_history(
        df_trans, price_data, fx_data, spot_fx, st.session_state["sys_start_date"]
    )
    vwap_live_map = calculate_vwap_cost_basis(df_tx_enriched)
else:
    price_data = pd.DataFrame()
    fx_data = pd.DataFrame()
    spot_fx = get_spot_fx_per_usd()
    df_nav_full = pd.DataFrame()
    daily_snapshots = {}
    df_tx_enriched = pd.DataFrame()
    vwap_live_map = {}


# ==========================================
# 8. 侧边栏：商业级多市场交易与风控控制台
# ==========================================
with st.sidebar:
    st.markdown(
        '<div class="sx-desk-hdr">'
        '<div class="sx-desk-brand">'
        '<span class="sx-monogram">SX</span>'
        '<div><div class="sx-desk-eyebrow">SONGXI TRADING CONSOLE</div>'
        '<div class="sx-desk-title">松熙 · 交易工作台</div></div>'
        '</div></div>',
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
        snap_rows = []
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
            snap_rows.append({
                "代码": tkr,
                "方向": "多头" if sh > 0 else "空头",
                "市场": m_info["market"],
                "数量": float(sh),
                "权重": float(w),
            })
        open_book.sort(key=lambda x: abs(x["Weight"]), reverse=True)
    else:
        snap_rows = []

    if current_nav > 0 or open_book:
        desk_cash_pct = (current_cash_balance / current_nav * 100.0) if abs(current_nav) > 1e-6 else 0.0
        desk_net_pct = ((long_mv_desk - short_mv_desk) / current_nav * 100.0) if abs(current_nav) > 1e-6 else 0.0
        desk_gross_pct = ((long_mv_desk + short_mv_desk) / current_nav * 100.0) if abs(current_nav) > 1e-6 else 0.0
        cash_tag_lbl = "融资负债" if current_cash_balance < -0.5 else "可用现金"
        st.markdown(
            f'<div class="sx-desk-acct">'
            f'<div class="sx-desk-acct-item"><div class="sx-desk-acct-k">组合净资产</div>'
            f'<div class="sx-desk-acct-v">{fmt_money(current_nav)}</div></div>'
            f'<div class="sx-desk-acct-item"><div class="sx-desk-acct-k">{cash_tag_lbl} ({desk_cash_pct:+.1f}%)</div>'
            f'<div class="sx-desk-acct-v">{fmt_money(current_cash_balance)}</div></div>'
            f'<div class="sx-desk-acct-item"><div class="sx-desk-acct-k">在途仓位</div>'
            f'<div class="sx-desk-acct-v">{n_open_long} 多 · {n_open_short} 空</div></div>'
            f'<div class="sx-desk-acct-item"><div class="sx-desk-acct-k">净 / 毛敞口</div>'
            f'<div class="sx-desk-acct-v">{desk_net_pct:+.0f}% / {desk_gross_pct:.0f}%</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    if st.button("↻ 同步最新行情与云端流水", use_container_width=True):
        load_data.clear()
        _download_group_history.clear()
        get_spot_fx_per_usd.clear()
        get_anytime_price.clear()
        st.session_state.pop("_last_price_data", None)
        queue_toast("已刷新实时行情与云端流水")
        st.rerun()

    if snap_rows:
        snap_df = pd.DataFrame(snap_rows)
        snap_df = snap_df.assign(_a=snap_df["权重"].abs()).sort_values("_a", ascending=False).drop(columns="_a")
        styled_snap = snap_df.style.apply(style_exposure_dir, subset=["方向"]).format({
            "数量": fmt_shares,
            "权重": lambda v: fmt_pct(v, 1, signed=True),
        })
        with st.expander(f"当前在途持仓速览 ({len(snap_df)} 只)", expanded=False):
            st.dataframe(
                styled_snap,
                hide_index=True,
                use_container_width=True,
                height=min(250, 38 + len(snap_df) * 33),
            )

    configured_pin = _get_configured_pin()
    desk_unlocked = True
    if configured_pin and not st.session_state.get("_desk_pin_ok", False):
        desk_unlocked = False
        with st.container(border=True):
            st.markdown("**交易工作台已加锁**")
            pin_in = st.text_input("输入管理口令解锁录入", type="password", key="_pin_entry")
            if st.button("解锁工作台", use_container_width=True):
                if pin_in == configured_pin:
                    st.session_state["_desk_pin_ok"] = True
                    st.rerun()
                else:
                    st.error("口令不正确")

    if desk_unlocked:
        st.markdown(
            '<div style="font-size:0.70rem;font-weight:700;letter-spacing:0.07em;color:#6B6860;margin:8px 0 5px 0;text-transform:uppercase;">执行模式 (Execution Mode)</div>',
            unsafe_allow_html=True,
        )
        desk_mode = ui_segmented(
            "交易台模式",
            ["常规下单", "一键清仓 (平多/平空)"],
            default="常规下单",
            key="_sx_desk_mode",
        )

        if desk_mode == "一键清仓 (平多/平空)":
            with st.container(border=True):
                if not open_book:
                    st.info("当前暂无在途多头或空头持仓。")
                else:
                    close_date = st.date_input("清仓日期", date.today(), key="_close_date_in")
                    valid_close_tkrs = [p["Ticker"] for p in open_book]
                    book_map = {p["Ticker"]: p for p in open_book}

                    if st.session_state.pop("_reset_close_sel", False) or ("_close_sel_tkrs" not in st.session_state):
                        st.session_state["_close_sel_tkrs"] = []
                    else:
                        st.session_state["_close_sel_tkrs"] = [
                            x for x in st.session_state["_close_sel_tkrs"] if x in valid_close_tkrs
                        ]

                    st.caption("快捷批量选择（亦可下方单独点选 1 只或多只）：")
                    qb1, qb2, qb3, qb4 = st.columns(4)
                    if qb1.button("全选", use_container_width=True, key="_qb_all"):
                        st.session_state["_close_sel_tkrs"] = list(valid_close_tkrs)
                    if qb2.button("全平多", use_container_width=True, key="_qb_long"):
                        st.session_state["_close_sel_tkrs"] = [p["Ticker"] for p in open_book if p["Shares"] > 0]
                    if qb3.button("全平空", use_container_width=True, key="_qb_short"):
                        st.session_state["_close_sel_tkrs"] = [p["Ticker"] for p in open_book if p["Shares"] < 0]
                    if qb4.button("清空", use_container_width=True, key="_qb_none"):
                        st.session_state["_close_sel_tkrs"] = []

                    def _fmt_close_opt(tkr_opt: str) -> str:
                        item = book_map[tkr_opt]
                        sh_v = item["Shares"]
                        act_tag = "平多" if sh_v > 0 else "平空"
                        return f"{tkr_opt} · {act_tag} ({fmt_shares(abs(sh_v))}股 | {item['Weight']:+.1f}%)"

                    sel_close_tkrs = st.multiselect(
                        "选择待清仓标的",
                        options=valid_close_tkrs,
                        format_func=_fmt_close_opt,
                        placeholder="点击选择一只或多只持仓股票...",
                        key="_close_sel_tkrs",
                    )

                    if sel_close_tkrs:
                        init_rows = []
                        exact_sh_lookup = {}
                        has_hk_sel = any(book_map[t]["Meta"]["market"] == "HK" for t in sel_close_tkrs)
                        for tkr_c in sel_close_tkrs:
                            b_item = book_map[tkr_c]
                            sh_held = b_item["Shares"]
                            m_c = b_item["Meta"]
                            live_p, _ = get_anytime_price(tkr_c)
                            ref_p = live_p if live_p > 0 else b_item["LastLocalPx"]
                            close_sh = -sh_held
                            exact_sh_lookup[tkr_c] = close_sh
                            init_rows.append({
                                "代码": tkr_c,
                                "操作": "平多 SELL" if sh_held > 0 else "平空 BUY",
                                "清仓股数": round(close_sh, 2),
                                "成交价": float(round(ref_p, 3 if m_c["market"] == "HK" else 2)),
                                "币种": m_c["ccy"],
                            })

                        ed_key = "_close_ed_" + "_".join(sorted(sel_close_tkrs))
                        st.caption("双击表内「成交价」可按实际成交修改（股数已按账面精确持仓锁定）：")
                        edited_close_df = st.data_editor(
                            pd.DataFrame(init_rows),
                            hide_index=True,
                            use_container_width=True,
                            disabled=["代码", "操作", "清仓股数", "币种"],
                            column_config={
                                "代码": st.column_config.TextColumn("代码", width="small"),
                                "操作": st.column_config.TextColumn("方向", width="small"),
                                "清仓股数": st.column_config.NumberColumn("清仓股数", format="%+.2f"),
                                "成交价": st.column_config.NumberColumn(
                                    "成交价(原币)",
                                    min_value=0.0,
                                    step=0.001 if has_hk_sel else 0.01,
                                    format="%.3f" if has_hk_sel else "%.2f",
                                ),
                                "币种": st.column_config.TextColumn("币种", width="small"),
                            },
                            key=ed_key,
                        )

                        net_cash_delta = 0.0
                        est_realized_pnl_usd = 0.0
                        has_vwap_ref = False
                        invalid_px_tkrs = []
                        batch_payload = []
                        close_note = st.text_input(
                            "清仓备注 (可选)",
                            value="",
                            placeholder="如：止盈平多 / 止损平空 / 组合换仓...",
                            key="_close_reason_in",
                        )

                        for _, erow in edited_close_df.iterrows():
                            t_c = str(erow["代码"])
                            px_c = float(erow["成交价"]) if pd.notna(erow["成交价"]) else 0.0
                            if px_c <= 0:
                                invalid_px_tkrs.append(t_c)
                            sh_close_exact = exact_sh_lookup[t_c]
                            sh_held_exact = -sh_close_exact
                            ccy_c = book_map[t_c]["Meta"]["ccy"]
                            fx_per_u = float(spot_fx.get(ccy_c, 1.0))
                            fx_m_c = 1.0 / fx_per_u if fx_per_u > 0 else 1.0
                            px_usd_c = px_c * fx_m_c
                            cash_chg = sh_held_exact * px_usd_c
                            net_cash_delta += cash_chg

                            vw_info = vwap_live_map.get(t_c)
                            if vw_info and px_c > 0:
                                has_vwap_ref = True
                                vw_u = float(vw_info["vwap_usd"])
                                if sh_held_exact > 0:
                                    est_realized_pnl_usd += (px_usd_c - vw_u) * abs(sh_held_exact)
                                else:
                                    est_realized_pnl_usd += (vw_u - px_usd_c) * abs(sh_held_exact)

                            is_closing_long = sh_close_exact < 0
                            default_tag = "平多清仓" if is_closing_long else "平空清仓"
                            batch_payload.append({
                                "Date": close_date.strftime("%Y-%m-%d"),
                                "Ticker": t_c,
                                "Action": "SELL" if is_closing_long else "BUY",
                                "Shares": float(sh_close_exact),
                                "Price": float(px_c),
                                "Reason": close_note.strip() if close_note.strip() else default_tag,
                            })

                        new_cash_after = current_cash_balance + net_cash_delta
                        new_cash_w = (new_cash_after / current_nav * 100.0) if abs(current_nav) > 1e-6 else 0.0
                        pnl_row_html = (
                            f'<div class="sx-close-row"><span style="color:#6B6860;">预计兑现盈亏 (vs 均价)</span>'
                            f'<span style="font-weight:600;color:{color_for_pnl(est_realized_pnl_usd)};">{fmt_signed_money(est_realized_pnl_usd)}</span></div>'
                            if has_vwap_ref
                            else ""
                        )
                        st.markdown(
                            f'<div class="sx-close-box">'
                            f'<div class="sx-close-row"><span style="color:#6B6860;">预计净现金变动</span>'
                            f'<span style="font-weight:600;color:#151513;">{fmt_signed_money(net_cash_delta)}</span></div>'
                            f'<div class="sx-close-row"><span style="color:#6B6860;">清仓后美元现金</span>'
                            f'<span style="font-weight:600;color:#151513;">{fmt_money(new_cash_after)} ({new_cash_w:+.1f}%)</span></div>'
                            f'{pnl_row_html}</div>',
                            unsafe_allow_html=True,
                        )

                        if st.button(f"确认一键清仓 ({len(sel_close_tkrs)} 只标的)", use_container_width=True, type="primary"):
                            if invalid_px_tkrs:
                                st.error("请为以下标的填写大于 0 的成交价：" + "、".join(invalid_px_tkrs))
                            else:
                                if save_transactions_batch(batch_payload):
                                    st.session_state["_reset_close_sel"] = True
                                    queue_toast(f"已完成 {len(batch_payload)} 只标的清仓写入")
                                    st.rerun()

        else:
            with st.container(border=True):
                tx_action_label = st.selectbox(
                    "指令类型",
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

                c_d, c_t = st.columns([1.05, 1.15])
                with c_d:
                    tx_date = st.date_input("交易日期", date.today())
                with c_t:
                    raw_ticker = st.text_input(
                        "证券代码",
                        value="",
                        placeholder="NVDA / 0700 / 300308",
                        disabled=is_cash_op,
                    )

                tx_ticker = "CASH" if is_cash_op else normalize_ticker(raw_ticker, mkt_hint)
                meta = get_market_meta(tx_ticker)
                ccy = meta["ccy"]
                sym = meta["sym"]
                fx_per_usd = float(spot_fx.get(ccy, 1.0))
                fx_to_usd_now = 1.0 / fx_per_usd if fx_per_usd > 0 else 1.0

                fetched_px = 0.0
                px_src = ""
                if tx_ticker and tx_ticker != "CASH":
                    fetched_px, px_src = get_anytime_price(tx_ticker)
                    fx_txt = "" if ccy == "USD" else f" · 汇率 {fx_per_usd:.2f}"
                    px_txt = f"{sym}{fetched_px:,.2f} ({h_esc(px_src)})" if fetched_px > 0 else "未取到自动行情，可直接手填"
                    held_now = float(current_holdings.get(tx_ticker, 0.0))
                    held_mv_u = float(current_pos_usd.get(tx_ticker, 0.0))
                    if abs(held_now) >= 0.5:
                        held_dir = "多头" if held_now > 0 else "空头"
                        held_w = (held_mv_u / current_nav * 100.0) if abs(current_nav) > 1e-6 else 0.0
                        vw_cur = vwap_live_map.get(tx_ticker)
                        vw_str = f" · 均价 {sym}{vw_cur['vwap_local']:,.2f}" if vw_cur else ""
                        pos_ctx_html = (
                            f'<div class="sx-mkt-pos">当前在途: <b>{held_dir} {fmt_shares(held_now)} 股</b>'
                            f' ({held_w:+.1f}%){vw_str}</div>'
                        )
                    else:
                        pos_ctx_html = '<div class="sx-mkt-pos">当前无在途持仓 · 新建标的</div>'

                    st.markdown(
                        f'<div class="sx-mkt-badge">'
                        f'<div class="sx-mkt-top">'
                        f'<span><span class="sx-tag {meta["tag_cls"]}">{meta["market"]}</span> &nbsp;<b>{h_esc(tx_ticker)}</b> · {ccy}{fx_txt}</span>'
                        f'</div>'
                        f'<div style="color:#52504A;font-size:0.73rem;">参考价: {px_txt}</div>'
                        f'{pos_ctx_html}</div>',
                        unsafe_allow_html=True,
                    )

                order_sig = f"{tx_action_code}|{tx_ticker}"
                if st.session_state.get("_last_order_sig") != order_sig:
                    st.session_state["_last_order_sig"] = order_sig
                    st.session_state["order_tx_price"] = (
                        1.0 if is_cash_op else float(round(fetched_px, 4) if fetched_px > 0 else 0.0)
                    )

                if is_cash_op:
                    tx_price = 1.0
                    cash_amt = st.number_input("资金金额 (USD $)", min_value=0.0, value=100000.0, step=10000.0)
                    final_shares = -abs(cash_amt) if tx_action_code == "WITHDRAW" else abs(cash_amt)
                else:
                    tx_price = st.number_input(
                        f"成交价格 ({ccy} {sym})",
                        min_value=0.0,
                        step=0.1,
                        format="%.3f" if mkt_hint == "HK" or meta["market"] == "HK" else "%.2f",
                        key="order_tx_price",
                        help="使用标的原生交易币种录入（美股 USD / 港股 HKD / A股 CNY），系统自动按汇率折算美元净值与现金",
                    )
                    input_mode = ui_segmented(
                        "下单方式",
                        ["按股数", "按净值权重 %"],
                        default="按股数",
                        key="_sx_qty_mode",
                    )
                    if input_mode == "按股数":
                        default_lot = 100.0
                        tx_shares_in = st.number_input(
                            "成交股数",
                            min_value=0.0,
                            value=default_lot,
                            step=100.0 if meta["market"] in ("HK", "CN") else 10.0,
                        )
                        est_usd = tx_shares_in * tx_price * fx_to_usd_now
                        est_w = (est_usd / current_nav * 100.0) if current_nav > 0 else 0.0
                        if tx_price > 0 and tx_shares_in > 0:
                            st.caption(f"折合美元约 {fmt_money(est_usd)} · 占当前净值 {est_w:.2f}%")
                    else:
                        tx_pct = st.number_input("目标调仓净值权重 (%)", min_value=0.0, max_value=200.0, value=5.0, step=0.5)
                        round_lot = False
                        if meta["market"] in ("HK", "CN"):
                            round_lot = st.checkbox("按 100 股整手取整", value=False)
                        if tx_price > 0 and current_nav > 0:
                            target_usd = current_nav * (tx_pct / 100.0)
                            target_local = target_usd * fx_per_usd
                            raw_sh = target_local / tx_price
                            tx_shares_in = float(round(raw_sh / 100.0) * 100.0) if round_lot else float(round(raw_sh, 2))
                            if round_lot and tx_shares_in == 0 and raw_sh > 0:
                                tx_shares_in = 100.0
                            actual_usd = tx_shares_in * tx_price * fx_to_usd_now
                            st.caption(
                                f"折算数量: {fmt_shares(tx_shares_in)} 股 · 约 {sym}{tx_shares_in * tx_price:,.0f} ({fmt_money(actual_usd)})"
                            )
                        else:
                            tx_shares_in = 0.0
                            if current_nav <= 0:
                                st.caption("请先录入初始本金 (DEPOSIT) 后再使用权重下单")
                            elif tx_price <= 0:
                                st.caption("请输入大于 0 的成交价格以计算股数")

                    final_shares = -abs(tx_shares_in) if tx_action_code == "SELL" else abs(tx_shares_in)

                tx_reason = st.text_area(
                    "交易逻辑 / 备注",
                    height=64,
                    placeholder="核心催化剂、估值位置、预期差或风控止损依据...",
                )

                if st.button("生成交易预检", use_container_width=True, type="primary"):
                    if not is_cash_op and not tx_ticker:
                        st.error("请输入有效的证券代码（如 NVDA、0700、300308）")
                    elif abs(final_shares) <= 0:
                        st.error("交易数量或金额必须大于 0")
                    elif not is_cash_op and tx_price <= 0:
                        st.error("请输入大于 0 的成交价格")
                    else:
                        st.session_state["show_preview"] = True
                        st.session_state["temp_trade"] = {
                            "Date": tx_date.strftime("%Y-%m-%d"),
                            "Ticker": tx_ticker,
                            "Action": tx_action_code,
                            "Shares": float(final_shares),
                            "Price": float(1.0 if is_cash_op else tx_price),
                            "Reason": tx_reason.strip(),
                            "_meta": meta,
                            "_fx_to_usd": fx_to_usd_now,
                        }

            if st.session_state.get("show_preview") and st.session_state.get("temp_trade"):
                t = st.session_state["temp_trade"]
                t_meta = t["_meta"]
                t_fx = t["_fx_to_usd"]
                with st.container(border=True):
                    st.markdown("**交易指令预检 (Pre-Trade Check)**")
                    if t["Ticker"] == "CASH":
                        op_txt = "资金转入" if t["Action"] == "DEPOSIT" else "资金转出"
                        st.caption(f"{t['Date']}  ·  USD 现金账户  ·  {op_txt}")
                        old_cash = current_cash_balance
                        new_cash = old_cash + t["Shares"]
                        new_nav = current_nav + t["Shares"]
                        old_w = (old_cash / current_nav * 100.0) if current_nav > 0 else 0.0
                        new_w = (new_cash / new_nav * 100.0) if new_nav > 0 else 0.0
                        preview_df = pd.DataFrame({
                            "指标": ["美元现金", "组合净资产", "现金占比"],
                            "交易前": [fmt_money(old_cash), fmt_money(current_nav), f"{old_w:.1f}%"],
                            "交易后": [fmt_money(new_cash), fmt_money(new_nav), f"{new_w:.1f}%"],
                        })
                    else:
                        old_sh = float(current_holdings.get(t["Ticker"], 0.0))
                        new_sh = old_sh + t["Shares"]
                        eff_preview = _classify_trade_effect(old_sh, new_sh)
                        st.caption(f"{t['Date']}  ·  {t['Ticker']} ({t_meta['market_cn']})  ·  {eff_preview}")
                        trade_usd = t["Shares"] * t["Price"] * t_fx
                        old_mv_usd = float(current_pos_usd.get(t["Ticker"], old_sh * t["Price"] * t_fx))
                        new_mv_usd = new_sh * t["Price"] * t_fx
                        new_cash = current_cash_balance - trade_usd
                        denom = current_nav if abs(current_nav) > 1e-6 else abs(new_mv_usd)
                        old_w = (old_mv_usd / denom * 100.0) if denom > 0 else 0.0
                        new_w = (new_mv_usd / denom * 100.0) if denom > 0 else 0.0
                        preview_df = pd.DataFrame({
                            "指标": ["持仓股数", f"原币市值 ({t_meta['ccy']})", "折合美元", "占净值权重", "交易后现金"],
                            "交易前": [
                                fmt_shares(old_sh),
                                fmt_money(old_sh * t["Price"], 0, t_meta["sym"]),
                                fmt_money(old_mv_usd),
                                f"{old_w:+.1f}%",
                                fmt_money(current_cash_balance),
                            ],
                            "交易后": [
                                fmt_shares(0.0 if abs(new_sh) < 0.5 else new_sh),
                                fmt_money(new_sh * t["Price"], 0, t_meta["sym"]),
                                fmt_money(0.0 if abs(new_sh) < 0.5 else new_mv_usd),
                                f"{(0.0 if abs(new_sh) < 0.5 else new_w):+.1f}%",
                                fmt_money(new_cash),
                            ],
                        })

                    st.dataframe(preview_df, hide_index=True, use_container_width=True)
                    b1, b2 = st.columns(2)
                    if b1.button("确认提交", use_container_width=True, type="primary"):
                        row_to_save = {k: t[k] for k in ["Date", "Ticker", "Action", "Shares", "Price", "Reason"]}
                        if save_transaction(row_to_save):
                            st.session_state["show_preview"] = False
                            st.session_state.pop("temp_trade", None)
                            queue_toast(f"交易已写入：{t['Ticker']} ({t['Action']})")
                            st.rerun()
                    if b2.button("取消", use_container_width=True):
                        st.session_state["show_preview"] = False
                        st.session_state.pop("temp_trade", None)
                        st.rerun()

    st.divider()
    with st.expander("数据备份与账本维护", expanded=False):
        if not df_trans.empty:
            csv_bytes = df_trans.assign(Date=df_trans["Date"].dt.strftime("%Y-%m-%d")).to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "导出全部云端流水 (CSV)",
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
                    f"最近一笔: {last_r['Date'].strftime('%Y-%m-%d')} · {last_r['Ticker']} · {last_r['Action']} · {fmt_shares(last_r['Shares'])}"
                )
                undo_ok = st.checkbox("确认撤销最近一笔流水", key="_confirm_undo_last")
                if st.button("撤销最近一笔", disabled=not undo_ok, use_container_width=True):
                    if delete_last_transaction():
                        st.session_state["_reset_undo_chk"] = True
                        queue_toast("已撤销最近一笔流水记录")
                        st.rerun()

        st.markdown("---")
        st.caption("危险操作需双重校验（输入 CLEAR SONGXI）以防误触。")
        confirm_wipe_chk = st.checkbox("我已知晓清空云端流水不可恢复", key="_wipe_chk")
        confirm_wipe_txt = st.text_input("输入确认码 CLEAR SONGXI", value="", key="_wipe_txt")
        can_wipe = desk_unlocked and confirm_wipe_chk and (confirm_wipe_txt.strip() == "CLEAR SONGXI")
        if st.button("永久清空所有数据", disabled=not can_wipe, use_container_width=True):
            if clear_all_data():
                st.session_state.clear()
                st.rerun()


# ==========================================
# 9. 主界面渲染 — 空库引导与商业级刊头总览矩阵
# ==========================================
if df_trans.empty or df_nav_full.empty:
    st.markdown(
        '<div class="sx-masthead" style="padding-bottom:24px;">'
        '<div class="sx-eyebrow-row"><span class="sx-brand-left"><span class="sx-live-dot"></span>SONGXI CAPITAL · PORTFOLIO MANAGEMENT SYSTEM</span>'
        '<span class="sx-fx-strip">USD BASE · US / HK / CN</span></div>'
        '<div style="padding:20px 0 6px 0;">'
        '<h1 class="sx-title">松熙 TMT 模拟仓</h1>'
        '<p class="sx-subtitle">支持美股、港股与 A 股多空仓位统一美元净值核算（基金份额法 TWR）。请先在左侧工作台选择「DEPOSIT · 资金转入」录入初始本金。</p>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    st.stop()

latest_row = df_nav_full.iloc[-1]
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
curr_dd_now = float(full_dd.iloc[-1]) if full_dd.notna().any() else 0.0

daily_rets = bday_unit.pct_change().dropna()
if len(daily_rets) >= 5 and float(daily_rets.std()) > 1e-9:
    ann_vol = float(daily_rets.std() * np.sqrt(252) * 100.0)
    sharpe_est = float((daily_rets.mean() / daily_rets.std()) * np.sqrt(252))
    sharpe_str = f"Sharpe {sharpe_est:.2f} · 年化波动 {ann_vol:.1f}%"
else:
    sharpe_str = f"当前回撤 {curr_dd_now:.1f}%"

si_cls = pill_cls_for_pnl(since_incept_twr)
si_txt = f"成立以来 {since_incept_twr * 100:+.2f}%"
d1_txt = f"最新日 {ret_1d * 100:+.2f}%" if ret_1d is not None else "首日建账"
d1_cls = pill_cls_for_pnl(ret_1d) if ret_1d is not None else "sx-pill-flat"

c_pnl_col = color_for_pnl(cum_pnl_usd)
c_xs_col = color_for_pnl(spy_excess) if spy_excess is not None else C_FLAT
xs_val_txt = f"{spy_excess * 100:+.1f}pp" if spy_excess is not None else "—"
xs_sub_txt = f"同期 SPY {spy_total_ret * 100:+.1f}%" if spy_total_ret is not None else "基准同步中"

r1w_txt = f"{ret_1w * 100:+.1f}%" if ret_1w is not None else "—"
r1m_txt = f"{ret_1m * 100:+.1f}%" if ret_1m is not None else "—"
r1w_col = color_for_pnl(ret_1w)
r1m_col = color_for_pnl(ret_1m)
cash_lbl = "净融资余额" if cash_now < -0.5 else "美元现金储备"

tot_bar = max(long_mv_now + short_mv_now + max(cash_now, 0.0), 1.0)
w_long_bar = long_mv_now / tot_bar * 100.0
w_short_bar = short_mv_now / tot_bar * 100.0
w_cash_bar = max(cash_now, 0.0) / tot_bar * 100.0

masthead_html = (
    f'<div class="sx-masthead">'
    f'<div class="sx-eyebrow-row">'
    f'<span class="sx-brand-left"><span class="sx-live-dot"></span>SONGXI CAPITAL &nbsp;·&nbsp; GLOBAL TMT LONG / SHORT PORTFOLIO</span>'
    f'<span class="sx-fx-strip">估值日 {date_str} &nbsp;·&nbsp; 在途 {n_open_long}多/{n_open_short}空 &nbsp;·&nbsp; USD/HKD {spot_fx["HKD"]:.2f} &nbsp;·&nbsp; USD/CNY {spot_fx["CNY"]:.2f}</span>'
    f'</div>'
    f'<div class="sx-hero-row">'
    f'<div>'
    f'<h1 class="sx-title">松熙 TMT 模拟仓</h1>'
    f'<div class="sx-subtitle">美股 · 港股 · A股多市场统一美元净值与多空风险归因系统（基金份额法 TWR）</div>'
    f'</div>'
    f'<div class="sx-hero-metrics">'
    f'<div class="sx-hero-block">'
    f'<span class="sx-hero-nav-lbl">单位净值 (Unit NAV)</span>'
    f'<div class="sx-hero-val-row">'
    f'<span class="sx-hero-nav-val">{unit_nav_now:.4f}</span>'
    f'<span class="sx-pill {si_cls}">{si_txt}</span>'
    f'<span class="sx-pill {d1_cls}">{d1_txt}</span>'
    f'</div></div>'
    f'</div>'
    f'</div>'
    f'<div class="sx-kpi-grid">'
    f'<div class="sx-kpi-cell">'
    f'<div class="sx-kpi-lbl">组合净资产 (AUM)</div>'
    f'<div class="sx-kpi-val">{fmt_money(nav_usd)}</div>'
    f'<div class="sx-kpi-sub">累计本金 {fmt_money(paid_in_now)}</div>'
    f'</div>'
    f'<div class="sx-kpi-cell">'
    f'<div class="sx-kpi-lbl">累计投资净盈亏</div>'
    f'<div class="sx-kpi-val" style="color:{c_pnl_col};">{fmt_signed_money(cum_pnl_usd)}</div>'
    f'<div class="sx-kpi-sub">已剔除入出金本金变动</div>'
    f'</div>'
    f'<div class="sx-kpi-cell">'
    f'<div class="sx-kpi-lbl">相对基准超额 (vs SPY)</div>'
    f'<div class="sx-kpi-val" style="color:{c_xs_col};">{xs_val_txt}</div>'
    f'<div class="sx-kpi-sub">{xs_sub_txt}</div>'
    f'</div>'
    f'<div class="sx-kpi-cell">'
    f'<div class="sx-kpi-lbl">近 1 周 / 近 1 月</div>'
    f'<div class="sx-kpi-val"><span style="color:{r1w_col};">{r1w_txt}</span> <span style="color:#C9C5B8;font-weight:400;">/</span> <span style="color:{r1m_col};">{r1m_txt}</span></div>'
    f'<div class="sx-kpi-sub">时间加权净值收益率</div>'
    f'</div>'
    f'<div class="sx-kpi-cell">'
    f'<div class="sx-kpi-lbl">{cash_lbl}</div>'
    f'<div class="sx-kpi-val">{fmt_money(cash_now)}</div>'
    f'<div class="sx-kpi-sub">占净资产 {cash_pct:+.1f}%</div>'
    f'</div>'
    f'<div class="sx-kpi-cell">'
    f'<div class="sx-kpi-lbl">历史最大回撤</div>'
    f'<div class="sx-kpi-val">{max_dd_full:.1f}%</div>'
    f'<div class="sx-kpi-sub">{sharpe_str}</div>'
    f'</div>'
    f'</div>'
    f'<div class="sx-exp-footer">'
    f'<div class="sx-exp-bar" title="多头 / 空头 / 现金资产结构">'
    f'<div style="width:{w_long_bar:.2f}%;background:{C_EXP_LONG};"></div>'
    f'<div style="width:{w_short_bar:.2f}%;background:{C_EXP_SHORT};"></div>'
    f'<div style="width:{w_cash_bar:.2f}%;background:{C_EXP_CASH};"></div>'
    f'</div>'
    f'<div class="sx-exp-legend">'
    f'<span class="sx-exp-leg-items">'
    f'<span><span class="sx-leg-dot" style="background:{C_EXP_LONG};"></span>多头 {long_exp_pct:.1f}% ({fmt_money(long_mv_now)})</span>'
    f'<span><span class="sx-leg-dot" style="background:{C_EXP_SHORT};"></span>空头 -{short_exp_pct:.1f}% ({fmt_money(short_mv_now)})</span>'
    f'<span><span class="sx-leg-dot" style="background:{C_EXP_CASH};"></span>现金 {cash_pct:+.1f}%</span>'
    f'</span>'
    f'<span style="font-weight:600;color:#151513;">净敞口 {net_exp_pct:+.1f}% &nbsp;·&nbsp; 毛敞口 {gross_exp_pct:.1f}%</span>'
    f'</div>'
    f'</div>'
    f'</div>'
)
st.markdown(masthead_html, unsafe_allow_html=True)


# ==========================================
# 10. 观察区间统一控制栏与精确切片
# ==========================================
_PERIODS = ["1周", "1月", "3月", "YTD", "1年", "ALL", "自定义"]
c_p_left, c_p_right = st.columns([3.3, 2.4])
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
        start_filter = max(date(ref_end_date.year, 1, 1), start_filter)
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

mask_tx_window = (df_tx_enriched["Date_Norm"] >= filter_start_ts) & (df_tx_enriched["Date_Norm"] <= filter_end_ts)
df_tx_window = df_tx_enriched.loc[mask_tx_window].copy()
n_trades_window = int((df_tx_window["Ticker"] != "CASH").sum()) if not df_tx_window.empty else 0

if time_range != "自定义":
    with c_p_right:
        win_start_lbl = df_nav_filtered.index.min().strftime("%Y-%m-%d") if not df_nav_filtered.empty else filter_start_ts.strftime("%Y-%m-%d")
        win_end_lbl = actual_end_ts.strftime("%Y-%m-%d") if actual_end_ts is not None else filter_end_ts.strftime("%Y-%m-%d")
        st.markdown(
            f'<div class="sx-window-badge">'
            f'<span style="color:#858178;">观察窗口</span>'
            f'<b>{win_start_lbl} → {win_end_lbl}</b>'
            f'<span style="color:#D6D0C0;">|</span>'
            f'<span>区间 <b style="color:{color_for_pnl(period_twr_ret)};">{period_twr_ret * 100:+.2f}%</b></span>'
            f'<span style="color:#D6D0C0;">|</span>'
            f'<span>调仓 <b>{n_trades_window}</b> 笔</span>'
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
# 11. 四大核心商业分析工作区 Tabs
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs([
    "净值走势与风险",
    "持仓结构与多市场敞口",
    "区间盈亏归因",
    "交易流水台账",
])

# ------------------------------------------
# TAB 1: 净值走势、超额、历史多空敞口与动态回撤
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
            if not is_from_inception:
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
                plot_df["Idx_SPY"] = plot_df["SPY"].ffill().bfill() / spy_b * 100.0
                spy_p_pct = float(plot_df["Idx_SPY"].iloc[-1]) - 100.0

        dd_peak = plot_df["Unit NAV"].cummax()
        dd_series = (plot_df["Unit NAV"] / dd_peak.replace(0, np.nan) - 1.0) * 100.0

        p_ret_pct = period_twr_ret * 100.0
        alpha_p_pct = (p_ret_pct - spy_p_pct) if spy_p_pct is not None else None
        dd_min_p = float(dd_series.min()) if dd_series.notna().any() else 0.0
        hi_u = float(plot_df["Unit NAV"].max())
        lo_u = float(plot_df["Unit NAV"].min())

        p_daily_rets = plot_df["Unit NAV"].pct_change().dropna()
        if len(p_daily_rets) >= 3:
            win_days = int((p_daily_rets > 0).sum())
            act_days = int((p_daily_rets.abs() > 1e-9).sum())
            win_day_txt = f"日胜率 {win_days}/{act_days} ({win_days / act_days * 100:.0f}%)" if act_days > 0 else "净值平稳"
        else:
            win_day_txt = "基于份额净值峰值计算"

        st.markdown(
            f'<div class="sx-stat-strip">'
            f'<div class="sx-stat-card"><div class="k">区间时间加权收益 (TWR)</div>'
            f'<div class="v" style="color:{color_for_pnl(period_twr_ret)};">{p_ret_pct:+.2f}%</div>'
            f'<div class="s">区间净盈亏 {fmt_signed_money(period_net_pnl)}</div></div>'
            f'<div class="sx-stat-card"><div class="k">区间相对 SPY 超额</div>'
            f'<div class="v" style="color:{color_for_pnl(alpha_p_pct)};">{(f"{alpha_p_pct:+.2f}pp" if alpha_p_pct is not None else "—")}</div>'
            f'<div class="s">{(f"同期 SPY {spy_p_pct:+.2f}%" if spy_p_pct is not None else "无基准对比")}</div></div>'
            f'<div class="sx-stat-card"><div class="k">区间最大回撤</div>'
            f'<div class="v">{dd_min_p:.2f}%</div>'
            f'<div class="s">{win_day_txt}</div></div>'
            f'<div class="sx-stat-card"><div class="k">区间单位净值区间</div>'
            f'<div class="v">{hi_u:.4f} / {lo_u:.4f}</div>'
            f'<div class="s">截至 {actual_end_ts.strftime("%Y-%m-%d")} 收盘</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown(
                '<div class="sx-card-hdr">'
                '<span class="sx-card-title">组合收益曲线、基准对比与动态回撤</span>'
                '<span class="sx-card-note">交易日时间序列 · 下方子图为同期动态回撤 (%)</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            ctrl1, ctrl2 = st.columns([3.8, 1.2])
            with ctrl1:
                _scales = [
                    "单位净值 (起点=100)",
                    "组合总资产 ($)",
                    "累计超额 (vs SPY)",
                    "历史多空敞口 (%)",
                ]
                nav_scale = ui_pills("图表维度", _scales, default="单位净值 (起点=100)", key="sx_nav_scale")
            with ctrl2:
                show_trades = st.checkbox(
                    "标注调仓时点",
                    value=False,
                    key="sx_trade_marks",
                    disabled=nav_scale.startswith("历史多空敞口"),
                )

            line_mode = "lines+markers" if len(plot_df) <= 2 else "lines"
            fig_nav = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                row_heights=[0.75, 0.25],
                vertical_spacing=0.05,
            )

            if nav_scale.startswith("历史多空敞口"):
                denom_s = plot_df["Total Assets"].replace(0, np.nan)
                long_exp_s = (plot_df["Long MV"] / denom_s * 100.0).fillna(0.0)
                short_exp_s = (-plot_df["Short MV"] / denom_s * 100.0).fillna(0.0)
                net_exp_s = (plot_df["Market Value"] / denom_s * 100.0).fillna(0.0)

                fig_nav.add_trace(
                    go.Scatter(
                        x=plot_df.index,
                        y=long_exp_s,
                        name="多头敞口 %",
                        mode=line_mode,
                        line=dict(color=C_EXP_LONG, width=1.6),
                        fill="tozeroy",
                        fillcolor="rgba(29, 59, 99, 0.13)",
                        hovertemplate="多头敞口: <b>+%{y:.1f}%</b><extra></extra>",
                    ),
                    row=1,
                    col=1,
                )
                fig_nav.add_trace(
                    go.Scatter(
                        x=plot_df.index,
                        y=short_exp_s,
                        name="空头敞口 %",
                        mode=line_mode,
                        line=dict(color=C_EXP_SHORT, width=1.6),
                        fill="tozeroy",
                        fillcolor="rgba(92, 111, 132, 0.16)",
                        hovertemplate="空头敞口: <b>%{y:.1f}%</b><extra></extra>",
                    ),
                    row=1,
                    col=1,
                )
                fig_nav.add_trace(
                    go.Scatter(
                        x=plot_df.index,
                        y=net_exp_s,
                        name="净敞口 %",
                        mode=line_mode,
                        line=dict(color=C_INK, width=2.2),
                        hovertemplate="净敞口: <b>%{y:+.1f}%</b><extra></extra>",
                    ),
                    row=1,
                    col=1,
                )
                fig_nav.add_hline(y=0.0, line_dash="dot", line_color="#CFCAB9", line_width=1, row=1, col=1)
                fig_nav.update_yaxes(title_text="占净资产敞口 (%)", row=1, col=1)
            else:
                if nav_scale.startswith("单位净值"):
                    y_main = plot_df["Idx_Fund"]
                    y_bench = plot_df["Idx_SPY"] if has_spy else None
                    y_axis_title = "净值指数 (起点=100)"
                    ref_hline = 100.0
                    main_ht = "松熙组合: <b>%{y:.2f}</b><extra></extra>"
                    bench_ht = "标普 500 (SPY): %{y:.2f}<extra></extra>"
                elif nav_scale.startswith("组合总资产"):
                    y_main = plot_df["Total Assets"]
                    y_bench = (plot_df["Idx_SPY"] / 100.0 * assets_base) if has_spy else None
                    y_axis_title = "总资产 (USD $)"
                    ref_hline = assets_base
                    main_ht = "组合总资产: <b>$%{y:,.0f}</b><extra></extra>"
                    bench_ht = "SPY 等额基准: $%{y:,.0f}<extra></extra>"
                else:
                    y_main = (plot_df["Idx_Fund"] - plot_df["Idx_SPY"]) if has_spy else (plot_df["Idx_Fund"] - 100.0)
                    y_bench = None
                    y_axis_title = "相对 SPY 累计超额 (pp)"
                    ref_hline = 0.0
                    main_ht = "累计超额: <b>%{y:+.2f}pp</b><extra></extra>"
                    bench_ht = ""

                fig_nav.add_trace(
                    go.Scatter(
                        x=plot_df.index,
                        y=y_main,
                        name="松熙组合" if not nav_scale.startswith("累计超额") else "累计超额 (pp)",
                        mode=line_mode,
                        line=dict(color=C_NAV, width=2.35),
                        fill="tozeroy" if nav_scale.startswith("累计超额") else None,
                        fillcolor="rgba(166, 75, 42, 0.09)" if nav_scale.startswith("累计超额") else None,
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
                            line=dict(color=C_SPY, width=1.55, dash="dot"),
                            hovertemplate=bench_ht,
                        ),
                        row=1,
                        col=1,
                    )

                fig_nav.add_hline(y=ref_hline, line_dash="dot", line_color="#D5D0C3", line_width=1, row=1, col=1)

                vis_trades = df_tx_window[df_tx_window["Ticker"] != "CASH"].copy()
                if show_trades and not vis_trades.empty:
                    n_days = vis_trades["Date_Norm"].nunique()
                    annotate = n_days <= 6
                    ay_offsets = [-34, 38, -56, 56]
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
                        mk_col = "#B8860B" if (has_b and has_s) else (C_EXP_LONG if has_b else C_EXP_SHORT)
                        mk_sym = "diamond" if (has_b and has_s) else "circle"

                        hover_lines = [f"<b>{d_tx.strftime('%Y-%m-%d')}</b>"]
                        card_lines = []
                        for _, r_tx in grp.iterrows():
                            tag_c = C_EXP_LONG if r_tx["Action"] == "BUY" else C_EXP_SHORT
                            eff_txt = h_esc(r_tx.get("Effect") or ("买入" if r_tx["Action"] == "BUY" else "卖出"))
                            tkr_esc = h_esc(r_tx["Ticker"])
                            rsn_esc = h_esc(r_tx.get("Reason", ""))
                            card_lines.append(f"<span style='color:{tag_c}'><b>{eff_txt} {tkr_esc}</b></span>")
                            hover_lines.append(
                                f"<span style='color:{tag_c}'><b>{eff_txt} {tkr_esc}</b></span> · "
                                f"{h_esc(r_tx['CurrSym'])}{abs(r_tx['Notional_Local']):,.0f} ({fmt_money(abs(r_tx['Notional_USD']))})"
                                + (f"<br><span style='color:#6B6860'>{rsn_esc}</span>" if rsn_esc else "")
                            )
                        fig_nav.add_trace(
                            go.Scatter(
                                x=[d_plot],
                                y=[y_pt],
                                mode="markers",
                                marker=dict(symbol=mk_sym, size=9, color=mk_col, line=dict(width=1.4, color="#FDFCF9")),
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
                                bgcolor="#FDFCF9",
                                bordercolor=C_BORDER_STRONG,
                                borderwidth=1,
                                borderpad=4,
                                font=dict(size=10.5, color=C_INK),
                                row=1,
                                col=1,
                            )
                fig_nav.update_yaxes(title_text=y_axis_title, row=1, col=1)

            fig_nav.add_trace(
                go.Scatter(
                    x=dd_series.index,
                    y=dd_series,
                    name="动态回撤",
                    mode=line_mode,
                    fill="tozeroy",
                    line=dict(color=C_DD, width=1.15),
                    fillcolor="rgba(166, 75, 42, 0.14)",
                    showlegend=False,
                    hovertemplate="动态回撤: <b>%{y:.2f}%</b><extra></extra>",
                ),
                row=2,
                col=1,
            )
            fig_nav.update_yaxes(title_text="回撤 %", row=2, col=1)
            apply_chart_style(fig_nav, height=495, showlegend=True, orientation="v")
            st.plotly_chart(fig_nav, use_container_width=True, config={"displayModeBar": False})


# ------------------------------------------
# TAB 2: 持仓结构、多市场敞口与建仓成本对比
# ------------------------------------------
with tab2:
    if not pos_data:
        st.info("该区间期末无在途持仓。")
    else:
        if stale_names:
            st.caption("估值提示：部分标的当日无新行情，沿用最近收盘或成交价估值 — " + " · ".join(stale_names))

        df_pos = pd.DataFrame(pos_data)
        eq_pos = df_pos[df_pos["Ticker"] != "CASH"]

        long_p = float(eq_pos.loc[eq_pos["Type"] == "多头", "Pct"].sum())
        short_p = float(eq_pos.loc[eq_pos["Type"] == "空头", "Pct"].sum())
        cash_p = float(df_pos.loc[df_pos["Ticker"] == "CASH", "Pct"].sum())
        long_v = float(eq_pos.loc[eq_pos["Type"] == "多头", "Value"].sum())
        short_v = float(eq_pos.loc[eq_pos["Type"] == "空头", "Value"].sum())

        def _mkt_summary(m_code):
            sub_m = eq_pos[eq_pos["MarketCode"] == m_code]
            net_m = float(sub_m["Pct"].sum())
            gross_m = float(sub_m["Pct"].abs().sum())
            cnt_m = len(sub_m)
            return net_m, gross_m, cnt_m

        us_net_p, us_gross_p, us_cnt = _mkt_summary("US")
        hk_net_p, hk_gross_p, hk_cnt = _mkt_summary("HK")
        cn_net_p, cn_gross_p, cn_cnt = _mkt_summary("CN")

        st.markdown(
            f'<div class="sx-stat-strip">'
            f'<div class="sx-stat-card"><div class="k">多头 / 空头敞口</div>'
            f'<div class="v"><span style="color:{C_EXP_LONG};">+{long_p:.1f}%</span> <span style="color:#C9C5B8;">/</span> <span style="color:{C_EXP_SHORT};">{short_p:.1f}%</span></div>'
            f'<div class="s">多 {fmt_money(long_v)} · 空 {fmt_money(short_v)} · 现金 {cash_p:.1f}%</div></div>'
            f'<div class="sx-stat-card"><div class="k">美股敞口 (US · {us_cnt}只)</div>'
            f'<div class="v">{us_net_p:+.1f}%</div>'
            f'<div class="s">毛敞口 {us_gross_p:.1f}%</div></div>'
            f'<div class="sx-stat-card"><div class="k">港股敞口 (HK · {hk_cnt}只)</div>'
            f'<div class="v">{hk_net_p:+.1f}%</div>'
            f'<div class="s">毛敞口 {hk_gross_p:.1f}%</div></div>'
            f'<div class="sx-stat-card"><div class="k">A股敞口 (CN · {cn_cnt}只)</div>'
            f'<div class="v">{cn_net_p:+.1f}%</div>'
            f'<div class="s">毛敞口 {cn_gross_p:.1f}%</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        vwap_map = calculate_vwap_cost_basis(df_tx_enriched, as_of_date=actual_end_ts)
        col_w, col_c = st.columns(2)

        with col_w:
            with st.container(border=True):
                st.markdown(
                    '<div class="sx-card-hdr"><span class="sx-card-title">组合仓位权重结构</span>'
                    '<span class="sx-card-note">深蓝=多头 · 灰蓝=空头 · 暖灰=现金</span></div>',
                    unsafe_allow_html=True,
                )
                df_w = df_pos.assign(_abs=df_pos["Pct"].abs()).sort_values("_abs", ascending=True).copy()
                df_w["Label"] = df_w.apply(
                    lambda r: "CASH [USD]" if r["Ticker"] == "CASH" else f"{r['Ticker']} [{r['MarketCode']}]",
                    axis=1,
                )
                w_colors = [
                    C_EXP_CASH if r["Ticker"] == "CASH" else (C_EXP_LONG if r["Value"] >= 0 else C_EXP_SHORT)
                    for _, r in df_w.iterrows()
                ]
                w_hover = [
                    f"<b>{h_esc(r['Label'])}</b> · {h_esc(r['Market'])}{h_esc(r['Type'])}<br>"
                    f"折合市值 {fmt_money(r['Value'])}<br>占净值权重 <b>{r['Pct']:+.2f}%</b>"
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
                        textfont=dict(size=11, color=C_INK),
                        marker_color=w_colors,
                        marker_line_width=0,
                        hovertext=w_hover,
                        hoverinfo="text",
                    )
                )
                fig_w.add_vline(x=0, line_width=1, line_color=C_INK)
                fig_w.update_xaxes(title="占净资产权重 (%)", range=calc_hbar_range(df_w["Pct"], min_span=10.0, pad_mult=1.35))
                apply_chart_style(fig_w, height=max(310, len(df_w) * 36 + 56), showlegend=False, orientation="h")
                st.plotly_chart(fig_w, use_container_width=True, config={"displayModeBar": False})

        cost_rows = []
        for r_pos in pos_data:
            tkr = r_pos["Ticker"]
            if tkr == "CASH":
                continue
            c_info = vwap_map.get(tkr)
            cur_loc = float(r_pos["LocalPx"])
            if not c_info or cur_loc <= 0:
                continue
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

            cost_rows.append({
                "代码": tkr,
                "市场": r_pos["Market"],
                "币种": r_pos["Currency"],
                "币种符号": r_pos["CurrSym"],
                "方向": direction,
                "建仓均价": vwap_loc,
                "现价": cur_loc,
                "浮盈亏%": pnl_loc_pct,
                "浮盈亏$": pnl_usd_abs,
                "权重%": r_pos["Pct"],
            })

        with col_c:
            with st.container(border=True):
                st.markdown(
                    '<div class="sx-card-hdr"><span class="sx-card-title">持仓建仓均价与浮盈亏</span>'
                    '<span class="sx-card-note">红=浮盈 · 绿=浮亏（按原币加权成本对比）</span></div>',
                    unsafe_allow_html=True,
                )
                if cost_rows:
                    df_cost = pd.DataFrame(cost_rows).sort_values("浮盈亏%", ascending=True).reset_index(drop=True)
                    df_cost["标签"] = df_cost.apply(
                        lambda r: f"{r['代码']} [{'空' if r['方向'] == '空头' else '多'}]",
                        axis=1,
                    )
                    c_bars = [C_POS if v >= 0 else C_NEG for v in df_cost["浮盈亏%"]]
                    hover_texts = [
                        f"<b>{h_esc(r['代码'])}</b> · {h_esc(r['市场'])}{h_esc(r['方向'])}<br>"
                        f"均价 {h_esc(r['币种符号'])}{r['建仓均价']:,.2f} → 现价 {h_esc(r['币种符号'])}{r['现价']:,.2f}<br>"
                        f"权重 {r['权重%']:+.1f}% · 折合浮盈亏 <b>{fmt_signed_money(r['浮盈亏$'])}</b>"
                        for _, r in df_cost.iterrows()
                    ]
                    fig_c = go.Figure(
                        go.Bar(
                            y=df_cost["标签"],
                            x=df_cost["浮盈亏%"],
                            orientation="h",
                            marker_color=c_bars,
                            marker_line_width=0,
                            text=[f"{v:+.1f}%" for v in df_cost["浮盈亏%"]],
                            textposition="outside",
                            cliponaxis=False,
                            textfont=dict(size=11, color=C_INK),
                            hovertext=hover_texts,
                            hoverinfo="text",
                        )
                    )
                    fig_c.add_vline(x=0, line_width=1, line_color=C_INK)
                    fig_c.update_xaxes(
                        title="原币持仓浮盈亏 (%)",
                        range=calc_hbar_range(df_cost["浮盈亏%"], min_span=8.0, pad_mult=1.36),
                    )
                    apply_chart_style(fig_c, height=max(310, len(df_cost) * 36 + 56), showlegend=False, orientation="h")
                    st.plotly_chart(fig_c, use_container_width=True, config={"displayModeBar": False})
                else:
                    st.info("暂无可计算成本的股票持仓。")

        with st.container(border=True):
            th_l, th_r = st.columns([3.8, 1.0])
            with th_l:
                st.markdown(
                    f'<div class="sx-card-hdr" style="border-bottom:none;margin-bottom:2px;padding-bottom:0;">'
                    f'<span class="sx-card-title">持仓明细台账</span>'
                    f'<span class="sx-card-note">估值基准日: {actual_end_ts.strftime("%Y-%m-%d")} · 支持点击表头按任意数值列排序</span></div>',
                    unsafe_allow_html=True,
                )
            cost_lookup = {r["代码"]: r for r in cost_rows} if cost_rows else {}
            tbl_rows = []
            for r_pos in sorted(pos_data, key=lambda x: abs(x["Pct"]), reverse=True):
                tkr = r_pos["Ticker"]
                sym_p = r_pos["CurrSym"]
                ci = cost_lookup.get(tkr)
                px_dec = 3 if r_pos["MarketCode"] == "HK" else 2
                tbl_rows.append({
                    "代码": tkr,
                    "市场": r_pos["Market"],
                    "方向": r_pos["Type"],
                    "币种": r_pos["Currency"],
                    "数量": float(r_pos["Shares"]),
                    "建仓均价 (原币)": f"{sym_p}{ci['建仓均价']:,.{px_dec}f}" if ci else "—",
                    "现价 (原币)": f"{sym_p}{r_pos['LocalPx']:,.{px_dec}f}" if tkr != "CASH" else "—",
                    "市值 (USD)": float(r_pos["Value"]),
                    "权重 %": float(r_pos["Pct"]),
                    "浮盈亏 %": float(ci["浮盈亏%"]) if ci else np.nan,
                    "浮盈亏 (USD)": float(ci["浮盈亏$"]) if ci else np.nan,
                })
            df_tbl_show = pd.DataFrame(tbl_rows)
            with th_r:
                pos_csv = df_tbl_show.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "导出持仓快照 CSV",
                    data=pos_csv,
                    file_name=f"songxi_holdings_{actual_end_ts.strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            styled_holdings = (
                df_tbl_show.style.apply(style_exposure_dir, subset=["方向"])
                .apply(style_pnl_col, subset=["浮盈亏 %", "浮盈亏 (USD)"])
                .format({
                    "数量": fmt_shares,
                    "市值 (USD)": lambda v: fmt_money(v, 0),
                    "权重 %": lambda v: fmt_pct(v, 1, signed=True),
                    "浮盈亏 %": lambda v: fmt_pct(v, 1, signed=True),
                    "浮盈亏 (USD)": lambda v: fmt_signed_money(v, 0),
                })
            )
            st.dataframe(
                styled_holdings,
                use_container_width=True,
                hide_index=True,
            )


# ------------------------------------------
# TAB 3: 区间单票与多市场盈亏归因
# ------------------------------------------
with tab3:
    if df_perf_period.empty:
        st.info("该区间内暂无股票归因数据。")
    else:
        long_pnl = float(df_perf_period.loc[df_perf_period["类型"] == "多头", "总盈亏"].sum())
        short_pnl = float(df_perf_period.loc[df_perf_period["类型"] == "空头", "总盈亏"].sum())
        closed_pnl = float(df_perf_period.loc[df_perf_period["类型"] == "已平仓", "总盈亏"].sum())
        closed_cnt = int((df_perf_period["类型"] == "已平仓").sum())

        winners = df_perf_period[df_perf_period["总盈亏"] > 1.0]
        losers = df_perf_period[df_perf_period["总盈亏"] < -1.0]
        active_cnt = len(winners) + len(losers)
        win_rate_str = (
            f"胜率 {len(winners)}/{active_cnt} ({len(winners) / active_cnt * 100:.0f}%)"
            if active_cnt > 0
            else "暂无显著波动"
        )

        us_pnl = float(df_perf_period.loc[df_perf_period["市场码"] == "US", "总盈亏"].sum())
        hk_pnl = float(df_perf_period.loc[df_perf_period["市场码"] == "HK", "总盈亏"].sum())
        cn_pnl = float(df_perf_period.loc[df_perf_period["市场码"] == "CN", "总盈亏"].sum())

        st.markdown(
            f'<div class="sx-stat-strip">'
            f'<div class="sx-stat-card"><div class="k">区间净投资盈亏</div>'
            f'<div class="v" style="color:{color_for_pnl(period_net_pnl)};">{fmt_signed_money(period_net_pnl)}</div>'
            f'<div class="s">TWR 收益率 {period_twr_ret * 100:+.2f}% · {win_rate_str}</div></div>'
            f'<div class="sx-stat-card"><div class="k">在途多头贡献</div>'
            f'<div class="v" style="color:{color_for_pnl(long_pnl)};">{fmt_signed_money(long_pnl)}</div>'
            f'<div class="s">在途空头贡献 {fmt_signed_money(short_pnl)}</div></div>'
            f'<div class="sx-stat-card"><div class="k">已平仓实现盈亏 ({closed_cnt}只)</div>'
            f'<div class="v" style="color:{color_for_pnl(closed_pnl)};">{fmt_signed_money(closed_pnl)}</div>'
            f'<div class="s">区间内清仓及波段兑现损益</div></div>'
            f'<div class="sx-stat-card"><div class="k">分市场盈亏 (US · HK · CN)</div>'
            f'<div class="v" style="font-size:0.96rem;">{fmt_signed_money(us_pnl)} · {fmt_signed_money(hk_pnl)} · {fmt_signed_money(cn_pnl)}</div>'
            f'<div class="s">含股价波动与汇率折算损益</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown(
                '<div class="sx-card-hdr"><span class="sx-card-title">区间单票美元盈亏贡献分解</span>'
                '<span class="sx-card-note">单票贡献之和严格等于区间净投资盈亏（零残差闭合）</span></div>',
                unsafe_allow_html=True,
            )
            attr_scope = ui_pills(
                "归因筛选",
                ["全部标的", "仅在途持仓", "仅已平仓", "Top 10 核心贡献/拖累"],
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
                    lambda r: f"{r['代码']} [{r['市场码']}·{tag_map.get(r['类型'], r['类型'])}]",
                    axis=1,
                )
                p_colors = [C_POS if x >= 0 else C_NEG for x in plot_pnl["总盈亏"]]
                pnl_hover = [
                    f"<b>{h_esc(r['标签'])}</b> · {h_esc(r['市场'])}{h_esc(r['类型'])}<br>"
                    f"区间净贡献 <b>{fmt_signed_money(r['总盈亏'])}</b> ({r['贡献%']:+.2f}%)<br>"
                    f"单票投入资本回报 {r['资本收益率%']:+.1f}%"
                    for _, r in plot_pnl.iterrows()
                ]
                fig_pnl = go.Figure(
                    go.Bar(
                        y=plot_pnl["标签"],
                        x=plot_pnl["总盈亏"],
                        orientation="h",
                        marker_color=p_colors,
                        marker_line_width=0,
                        text=[f"{fmt_signed_money(v)} ({c:+.1f}%)" for v, c in zip(plot_pnl["总盈亏"], plot_pnl["贡献%"])],
                        textposition="outside",
                        cliponaxis=False,
                        textfont=dict(size=11.2, color=C_INK),
                        hovertext=pnl_hover,
                        hoverinfo="text",
                    )
                )
                fig_pnl.add_vline(x=0, line_width=1, line_color=C_INK)
                fig_pnl.update_xaxes(
                    range=calc_hbar_range(plot_pnl["总盈亏"], min_span=500.0, pad_mult=1.42),
                    title="区间美元盈亏贡献 USD（括号内为对组合期初资产贡献百分点）",
                )
                apply_chart_style(fig_pnl, height=max(310, len(plot_pnl) * 36 + 64), showlegend=False, orientation="h")
                fig_pnl.update_layout(margin=dict(l=20, r=36, t=12, b=14))
                st.plotly_chart(fig_pnl, use_container_width=True, config={"displayModeBar": False})

                if not quiet_df.empty:
                    st.caption("注：区间盈亏绝对值小于 $25 的微小波动标的已折叠 — " + "、".join(quiet_df["代码"].tolist()))

        with st.container(border=True):
            ah_l, ah_r = st.columns([3.8, 1.0])
            with ah_l:
                st.markdown(
                    '<div class="sx-card-hdr" style="border-bottom:none;margin-bottom:2px;padding-bottom:0;">'
                    '<span class="sx-card-title">完整归因明细账本</span>'
                    '<span class="sx-card-note">包含区间内全部在途与已平仓标的 · 点击列标题可排序</span></div>',
                    unsafe_allow_html=True,
                )
            attr_show = pd.DataFrame({
                "代码": df_perf_period["代码"],
                "市场": df_perf_period["市场"],
                "期末状态": df_perf_period["类型"],
                "币种": df_perf_period["币种"],
                "区间盈亏 (USD)": df_perf_period["总盈亏"].astype(float),
                "组合贡献 %": df_perf_period["贡献%"].astype(float),
                "单票 ROI %": df_perf_period["资本收益率%"].astype(float),
                "期末持仓": df_perf_period["当前持仓"].astype(float),
                "期末市值 (USD)": df_perf_period["当前市值"].astype(float),
            })
            with ah_r:
                attr_csv = attr_show.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "导出归因明细 CSV",
                    data=attr_csv,
                    file_name=f"songxi_attribution_{actual_end_ts.strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            styled_attr = (
                attr_show.style.apply(style_exposure_dir, subset=["期末状态"])
                .apply(style_pnl_col, subset=["区间盈亏 (USD)", "组合贡献 %", "单票 ROI %"])
                .format({
                    "区间盈亏 (USD)": lambda v: fmt_signed_money(v, 0),
                    "组合贡献 %": lambda v: fmt_pct(v, 2, signed=True),
                    "单票 ROI %": lambda v: fmt_pct(v, 1, signed=True),
                    "期末持仓": lambda v: "—" if abs(float(v)) < 1e-6 else fmt_shares(v),
                    "期末市值 (USD)": lambda v: "—" if abs(float(v)) < 1e-2 else fmt_money(v, 0),
                })
            )
            st.dataframe(styled_attr, use_container_width=True, hide_index=True)


# ------------------------------------------
# TAB 4: 商业级交易流水台账 (Trade Blotter)
# ------------------------------------------
with tab4:
    with st.container(border=True):
        st.markdown(
            '<div class="sx-card-hdr"><span class="sx-card-title">历史交易与资金流水台账 (Trade Blotter)</span>'
            '<span class="sx-card-note">自动识别建仓 / 加减仓 / 平多平空生命周期动作</span></div>',
            unsafe_allow_html=True,
        )
        f1, f2, f3, f4 = st.columns([1.6, 1.1, 1.1, 1.5])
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
                ["日期 · 最新优先", "日期 · 最早优先", "证券代码 · A→Z", "成交金额 · 从大到小"],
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

        if target_tx.empty:
            st.info("当前筛选条件下暂无流水记录。")
        else:
            if sort_mode.startswith("日期 · 最新"):
                display_df = target_tx.sort_values(["Date_Norm", "_seq"], ascending=[False, False])
            elif sort_mode.startswith("日期 · 最早"):
                display_df = target_tx.sort_values(["Date_Norm", "_seq"], ascending=[True, True])
            elif sort_mode.startswith("证券代码"):
                display_df = target_tx.sort_values(["Ticker", "Date_Norm"], ascending=[True, False])
            else:
                display_df = target_tx.assign(_abs_u=target_tx["Notional_USD"].abs()).sort_values(
                    ["_abs_u", "Date_Norm"], ascending=[False, False]
                ).drop(columns="_abs_u")

            eq_sub = display_df[display_df["Ticker"] != "CASH"]
            buy_sum_u = float(eq_sub.loc[eq_sub["Action"] == "BUY", "Notional_USD"].abs().sum()) if not eq_sub.empty else 0.0
            sell_sum_u = float(eq_sub.loc[eq_sub["Action"] == "SELL", "Notional_USD"].abs().sum()) if not eq_sub.empty else 0.0
            st.caption(
                f"共 {len(display_df)} 笔记录  ·  股票买入/平空总额 {fmt_money(buy_sum_u)}  ·  股票卖出/做空总额 {fmt_money(sell_sum_u)}"
            )

            blotter_df = pd.DataFrame({
                "日期": display_df["Date_Norm"].dt.strftime("%Y-%m-%d"),
                "代码": display_df["Ticker"],
                "市场": display_df["Market"],
                "交易动作": display_df["Effect"],
                "成交数量": display_df["Shares"].astype(float),
                "成交价 (原币)": [
                    f"{sym}{px:,.{3 if str(tkr).endswith('.HK') else 2}f}" if tkr != "CASH" else "—"
                    for sym, px, tkr in zip(display_df["CurrSym"], display_df["Price"], display_df["Ticker"])
                ],
                "成交额 (USD)": display_df["Notional_USD"].astype(float),
                "交易后持仓": display_df["PostShares"].astype(float),
                "投资逻辑 / 备注": display_df["Reason"].fillna("").astype(str),
            })

            styled_blotter = blotter_df.style.apply(style_exposure_dir, subset=["交易动作"]).format({
                "成交数量": fmt_shares,
                "成交额 (USD)": lambda v: fmt_signed_money(v, 0),
                "交易后持仓": lambda v: "—" if pd.isna(v) else ("已平仓" if abs(float(v)) < 0.5 else fmt_shares(v)),
            })
            st.dataframe(
                styled_blotter,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "日期": st.column_config.TextColumn("日期", width="small"),
                    "代码": st.column_config.TextColumn("代码", width="small"),
                    "市场": st.column_config.TextColumn("市场", width="small"),
                    "交易动作": st.column_config.TextColumn("交易动作", width="small"),
                    "成交价 (原币)": st.column_config.TextColumn("成交价 (原币)", width="small"),
                    "投资逻辑 / 备注": st.column_config.TextColumn("投资逻辑 / 备注", width="large"),
                },
            )

st.markdown(
    f'<div class="sx-footer">'
    f'<span>SONGXI CAPITAL &nbsp;·&nbsp; INSTITUTIONAL PORTFOLIO ANALYTICS & EXECUTION OS</span>'
    f'<span>METHODOLOGY: TIME-WEIGHTED UNITIZED NAV (TWR) &nbsp;·&nbsp; BASE CURRENCY: USD &nbsp;·&nbsp; AS OF {date_str}</span>'
    f'</div>',
    unsafe_allow_html=True,
)
