# -*- coding: utf-8 -*-
import html
import json
import os
import pickle
import re
import shutil

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from reposcore_utils import (
    STRUCTURED_COLS,
    RepoFetchError,
    featurize,
    fetch_repo_features,
)

try:
    from ai_review import format_ai_review_for_display, generate_ai_review

    AI_REVIEW_AVAILABLE = True
except ImportError:
    AI_REVIEW_AVAILABLE = False

load_dotenv()

try:
    if "NVIDIA_API_KEY" in st.secrets and not os.environ.get("NVIDIA_API_KEY"):
        os.environ["NVIDIA_API_KEY"] = st.secrets["NVIDIA_API_KEY"]
except Exception:
    # Missing .streamlit/secrets.toml is expected in local/Docker runs; fall back to env vars
    pass

st.set_page_config(
    page_title="RepoScore",
    layout="wide",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-app: #121418;
    --bg-surface: #181B21;
    --bg-subtle: #1F242D;
    --border-hairline: #2A303C;
    --border-row: #222732;
    --text-primary: #E2E6ED;
    --text-secondary: #9AA4B2;
    --text-muted: #6E7887;
    --accent-green: #34B37E;
    --accent-amber: #D99B38;
    --accent-red: #DC6060;
    --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}

/* Hide Streamlit chrome clutter */
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stToolbar"],
[data-testid="stStatusWidget"], .stDeployButton {
    display: none !important;
    visibility: hidden !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
}

/* Global canvas and typography */
html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: var(--bg-app) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-sans) !important;
}

.block-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
    padding-top: 1.5rem !important;
    padding-bottom: 3rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

.mono, code, pre {
    font-family: var(--font-mono) !important;
    font-variant-numeric: tabular-nums;
}

.tabular {
    font-variant-numeric: tabular-nums;
}

/* Top Navigation Bar */
.rs-topbar {
    height: 48px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--border-hairline);
    margin-bottom: 1.5rem;
}
.rs-topbar-left {
    display: flex;
    align-items: center;
    gap: 10px;
}
.rs-wordmark {
    font-size: 15px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--text-primary);
}
.rs-badge {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--text-muted);
    border: 1px solid var(--border-hairline);
    background: var(--bg-surface);
    padding: 2px 8px;
    border-radius: 6px;
}
.rs-topbar-right {
    display: flex;
    align-items: center;
    gap: 18px;
}
.rs-nav-link {
    font-size: 13px;
    color: var(--text-secondary) !important;
    text-decoration: none !important;
    transition: color 0.15s ease;
}
.rs-nav-link:hover {
    color: var(--text-primary) !important;
}

/* Inputs and Buttons */
[data-testid="stTextInput"] > div,
[data-testid="stTextInput"] > div > div {
    background-color: var(--bg-surface) !important;
    border-color: var(--border-hairline) !important;
    border-radius: 6px !important;
    box-shadow: none !important;
}
[data-testid="stTextInput"] input {
    background-color: #181B21 !important;
    border: 1px solid #2A303C !important;
    border-radius: 6px !important;
    color: var(--text-primary) !important;
    font-family: var(--font-mono) !important;
    font-size: 13.5px !important;
    padding: 0.55rem 0.75rem !important;
    box-shadow: none !important;
}
[data-testid="stTextInput"] input:focus {
    background-color: #181B21 !important;
    border: 1px solid #5B8DEF !important;
    box-shadow: none !important;
    outline: none !important;
}
[data-testid="stTextInput"] input:-webkit-autofill,
[data-testid="stTextInput"] input:-webkit-autofill:hover,
[data-testid="stTextInput"] input:-webkit-autofill:focus {
    -webkit-box-shadow: 0 0 0 1000px #181B21 inset !important;
    -webkit-text-fill-color: #E2E6ED !important;
    border: 1px solid #2A303C !important;
}

button[kind="primary"] {
    background-color: #3B6FD8 !important;
    color: #F3F6FA !important;
    border: 1px solid #3B6FD8 !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    min-height: 38px !important;
    transition: background-color 0.15s ease, border-color 0.15s ease !important;
}
button[kind="primary"]:hover {
    background-color: #4A7DE3 !important;
    border-color: #4A7DE3 !important;
    color: #F3F6FA !important;
}

[data-testid="stSlider"] [role="slider"] {
    background-color: #5B8DEF !important;
    border-color: #5B8DEF !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {
    background-color: #5B8DEF !important;
}

button[kind="secondary"] {
    background-color: var(--bg-surface) !important;
    color: var(--text-secondary) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 6px !important;
    font-family: var(--font-mono) !important;
    font-size: 12px !important;
    min-height: 34px !important;
    transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease !important;
}
button[kind="secondary"]:hover {
    background-color: var(--bg-subtle) !important;
    color: var(--text-primary) !important;
    border-color: #3F3F46 !important;
}

[data-testid="stSelectbox"] > div > div {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 6px !important;
    color: var(--text-primary) !important;
}

/* Empty State */
.rs-empty-subtitle {
    color: var(--text-secondary);
    font-size: 14px;
    line-height: 1.5;
    margin: 0.25rem 0 1rem 0;
}
.rs-example-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 0.45rem;
}
.rs-footer-strip {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    background: var(--bg-surface);
    margin-top: 2rem;
}
.rs-footer-cell {
    padding: 12px 16px;
    border-right: 1px solid var(--border-hairline);
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--text-secondary);
    font-variant-numeric: tabular-nums;
}
.rs-footer-cell:last-child {
    border-right: none;
}

/* Unified Results Header */
.rs-header-panel {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    margin-top: 1rem;
    margin-bottom: 1rem;
    overflow: hidden;
}
.rs-header-top {
    display: grid;
    grid-template-columns: 1.5fr 1fr;
    gap: 24px;
    padding: 20px 24px;
    align-items: center;
    border-bottom: 1px solid var(--border-hairline);
}
.rs-repo-slug {
    font-family: var(--font-mono);
    font-size: 20px;
    font-weight: 600;
    color: var(--text-primary) !important;
    text-decoration: none !important;
    letter-spacing: -0.02em;
}
.rs-repo-slug:hover {
    text-decoration: underline !important;
}
.rs-repo-meta {
    font-size: 13px;
    color: var(--text-secondary);
    margin-top: 6px;
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
}
.rs-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    font-weight: 500;
    color: var(--text-primary);
    background: var(--bg-subtle);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    padding: 2px 9px;
}
.rs-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    display: inline-block;
}
.rs-conf-wrap {
    text-align: right;
}
.rs-conf-value {
    font-family: var(--font-mono);
    font-size: 32px;
    font-weight: 600;
    line-height: 1.1;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
}
.rs-progress-track {
    width: 100%;
    height: 4px;
    background: var(--bg-subtle);
    border-radius: 4px;
    margin-top: 8px;
    margin-bottom: 6px;
    overflow: hidden;
}
.rs-progress-fill {
    height: 100%;
    border-radius: 4px;
}
.rs-conf-sub {
    font-size: 12px;
    color: var(--text-muted);
    font-variant-numeric: tabular-nums;
}
.rs-kpi-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
}
.rs-kpi-cell {
    padding: 14px 24px;
    border-right: 1px solid var(--border-hairline);
}
.rs-kpi-cell:last-child {
    border-right: none;
}
.rs-kpi-label {
    font-size: 11px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 4px;
}
.rs-kpi-val {
    font-family: var(--font-mono);
    font-size: 18px;
    font-weight: 600;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
}
.rs-divergence-strip {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-left: 2px solid var(--accent-amber);
    border-radius: 6px;
    padding: 10px 14px;
    font-size: 13px;
    color: var(--text-secondary);
    margin-bottom: 1rem;
}

/* Underline Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 24px !important;
    border-bottom: 1px solid var(--border-hairline) !important;
    background: transparent !important;
    padding-bottom: 0 !important;
}
.stTabs button[data-baseweb="tab"],
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
    border-bottom: 2px solid transparent !important;
    box-shadow: none !important;
    outline: none !important;
    border-radius: 0 !important;
    padding: 10px 2px !important;
    color: var(--text-muted) !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
}
.stTabs button[data-baseweb="tab"]:hover,
.stTabs [data-baseweb="tab"]:hover {
    color: var(--text-secondary) !important;
}
.stTabs button[data-baseweb="tab"]:focus,
.stTabs button[data-baseweb="tab"]:focus-visible,
.stTabs [data-baseweb="tab"]:focus,
.stTabs [aria-selected="true"] {
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
    box-shadow: none !important;
    outline: none !important;
    border-radius: 0 !important;
}
.stTabs [aria-selected="true"] {
    color: var(--text-primary) !important;
    border-bottom: 2px solid #CBD5E1 !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}

/* Surfaces, Tables, Bars */
.rs-panel {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 18px 20px;
    margin-bottom: 16px;
}
.rs-panel-title {
    font-size: 13px;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 14px;
    letter-spacing: -0.01em;
}
.rs-overview-grid {
    display: grid;
    grid-template-columns: 1.2fr 1fr;
    gap: 16px;
    margin-top: 0.75rem;
}
.rs-spec-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 9px 0;
    border-bottom: 1px solid var(--border-row);
    font-size: 13px;
}
.rs-spec-row:last-child {
    border-bottom: none;
}
.rs-spec-key {
    color: var(--text-secondary);
}
.rs-spec-val {
    font-family: var(--font-mono);
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
}
.rs-pill-present {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--accent-green);
    background: rgba(52, 179, 126, 0.10);
    border: 1px solid rgba(52, 179, 126, 0.28);
    border-radius: 6px;
    padding: 2px 8px;
}
.rs-pill-missing {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--text-muted);
    background: var(--bg-subtle);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    padding: 2px 8px;
}
.rs-topic-tag {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--text-secondary);
    background: var(--bg-subtle);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    padding: 2px 8px;
    margin: 2px 4px 2px 0;
}
.rs-dim-row {
    margin-bottom: 14px;
}
.rs-dim-row:last-child {
    margin-bottom: 0;
}
.rs-dim-head {
    display: flex;
    justify-content: space-between;
    font-size: 13px;
    margin-bottom: 6px;
}
.rs-dim-label {
    color: var(--text-secondary);
}
.rs-dim-score {
    font-family: var(--font-mono);
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
}
.rs-note-strip {
    background: var(--bg-subtle);
    border-left: 2px solid #52525B;
    border-radius: 4px;
    padding: 8px 12px;
    font-size: 12.5px;
    color: var(--text-secondary);
    margin-top: 8px;
}

/* SHAP Equation & Diverging Chart */
.rs-eq-bar {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    margin-top: 0.75rem;
    margin-bottom: 1rem;
}
.rs-eq-cell {
    padding: 14px 18px;
    border-right: 1px solid var(--border-hairline);
}
.rs-eq-cell:last-child {
    border-right: none;
}
.rs-shap-row {
    display: grid;
    grid-template-columns: 180px 1fr 78px;
    align-items: center;
    gap: 12px;
    padding: 6px 0;
    border-bottom: 1px solid var(--border-row);
}
.rs-shap-row:last-child {
    border-bottom: none;
}
.rs-shap-name {
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--text-secondary);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.rs-shap-track {
    display: grid;
    grid-template-columns: 1fr 1px 1fr;
    align-items: center;
    height: 16px;
}
.rs-shap-neg-half {
    display: flex;
    justify-content: flex-end;
    height: 8px;
}
.rs-shap-axis {
    width: 1px;
    height: 16px;
    background: #3F3F46;
}
.rs-shap-pos-half {
    display: flex;
    justify-content: flex-start;
    height: 8px;
}
.rs-shap-val {
    font-family: var(--font-mono);
    font-size: 12px;
    text-align: right;
    font-variant-numeric: tabular-nums;
}

/* AI Review Editorial Surface */
.rs-editorial {
    max-width: 100%;
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 24px 28px;
    margin-top: 0.75rem;
}
.rs-editorial-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
    gap: 20px;
    margin: 14px 0;
    padding-top: 14px;
    border-top: 1px solid var(--border-row);
}
.rs-editorial-col {
    background: var(--bg-subtle);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    padding: 16px 18px;
}
.rs-editorial-body {
    font-size: 14.5px;
    line-height: 1.65;
    color: #CBD5E1;
}
.rs-editorial-h {
    font-size: 14px;
    font-weight: 600;
    color: var(--text-primary);
    margin-top: 18px;
    margin-bottom: 8px;
    padding-top: 14px;
    border-top: 1px solid var(--border-row);
}
.rs-editorial-h:first-child {
    margin-top: 0;
    padding-top: 0;
    border-top: none;
}
.rs-editorial-ul {
    margin: 6px 0 10px 0;
    padding-left: 18px;
}
.rs-editorial-ul li {
    margin-bottom: 6px;
}
.rs-editorial-footer {
    margin-top: 18px;
    padding-top: 12px;
    border-top: 1px solid var(--border-row);
    font-family: var(--font-mono);
    font-size: 11.5px;
    color: var(--text-muted);
}

/* Security & Trends Tables */
.rs-stat-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    margin-top: 0.75rem;
    margin-bottom: 1rem;
}
.rs-stat-cell {
    padding: 14px 18px;
    border-right: 1px solid var(--border-hairline);
}
.rs-stat-cell:last-child {
    border-right: none;
}
.rs-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}
.rs-table th {
    text-align: left;
    font-size: 11px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    padding: 8px 10px;
    border-bottom: 1px solid var(--border-hairline);
}
.rs-table td {
    padding: 10px;
    border-bottom: 1px solid var(--border-row);
    color: var(--text-secondary);
    vertical-align: top;
}
.rs-table tr:last-child td {
    border-bottom: none;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _esc(val) -> str:
    return html.escape(str(val))


def render_html(html_str: str) -> None:
    cleaned = "\n".join(line.lstrip() for line in html_str.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def render_top_bar() -> None:
    render_html(
        """
<div class="rs-topbar">
    <div class="rs-topbar-left">
        <span class="rs-wordmark">RepoScore</span>
        <span class="rs-badge">RF v2 &middot; 5-fold CV</span>
    </div>
    <div class="rs-topbar-right">
        <a class="rs-nav-link" href="https://github.com/mohit4236b-svg/reposcore" target="_blank" rel="noopener">GitHub</a>
        <a class="rs-nav-link" href="https://github.com/mohit4236b-svg/reposcore#methodology" target="_blank" rel="noopener">Methodology</a>
    </div>
</div>
"""
    )


def render_component_bar_html(label: str, value: float, max_value: int = 100) -> str:
    pct = max(0.0, min(1.0, value / max_value))
    color = "#34B37E" if pct >= 0.7 else "#D99B38" if pct >= 0.4 else "#DC6060"
    return (
        f'<div class="rs-dim-row">'
        f'<div class="rs-dim-head"><span class="rs-dim-label">{_esc(label)}</span>'
        f'<span class="rs-dim-score">{value:.1f} / {max_value}</span></div>'
        f'<div class="rs-progress-track" style="margin:0;">'
        f'<div class="rs-progress-fill" style="width:{pct * 100:.1f}%;background:{color};"></div>'
        f"</div></div>"
    )


def strip_emojis(text: str) -> str:
    return re.sub(
        r"[\u2705\u26a0\u2139\u2b50\u26a1\u274c\ufe0f\U0001f4ca\U0001f50d\U0001f916\U0001f6e1\U0001f4c8\U0001f4d1\U0001f6a8\U0001f389\U0001f4c4\U0001f7e2\U0001f7e1\U0001f534\U0001f374\U0001f41b\U0001f4c5]+",
        "",
        text,
    ).strip()


def _format_inline_md(text: str) -> str:
    escaped = _esc(text)
    escaped = re.sub(
        r"`([^`]+)`",
        r'<code style="background:var(--bg-subtle);border:1px solid var(--border-hairline);padding:1px 5px;border-radius:4px;font-size:12.5px;color:var(--text-primary);">\1</code>',
        escaped,
    )
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", escaped)
    return escaped


def render_editorial_review_html(raw_markdown: str, provider: str) -> str:
    cleaned = strip_emojis(raw_markdown)
    lines = cleaned.splitlines()
    sections = []
    current_heading = None
    current_blocks = []
    in_list = False

    def close_list():
        nonlocal in_list
        if in_list:
            current_blocks.append("</ul>")
            in_list = False

    def flush_section():
        nonlocal current_heading, current_blocks
        close_list()
        if current_heading is not None or current_blocks:
            sections.append((current_heading, "".join(current_blocks)))
        current_heading = None
        current_blocks = []

    for line in lines:
        s = line.strip()
        if not s:
            close_list()
            continue
        if s.startswith("**AI Review**"):
            continue
        if (s.startswith("**") and s.endswith("**") and s.count("**") == 2) or s.startswith("## "):
            flush_section()
            current_heading = s.lstrip("#").strip().strip("*").strip()
            continue
        if s.startswith("- ") or s.startswith("* "):
            if not in_list:
                current_blocks.append('<ul class="rs-editorial-ul">')
                in_list = True
            item = s[2:].strip()
            current_blocks.append(f"<li>{_format_inline_md(item)}</li>")
            continue
        close_list()
        current_blocks.append(f"<p style='margin:0 0 10px 0;'>{_format_inline_md(s)}</p>")

    flush_section()

    # Render Key Strengths and Gaps & Missing Elements side-by-side when both exist
    strengths_idx = next(
        (i for i, (h, _) in enumerate(sections) if h and "strength" in h.lower()), None
    )
    gaps_idx = next(
        (i for i, (h, _) in enumerate(sections) if h and "gap" in h.lower()), None
    )

    body_parts = []
    used = set()
    for idx, (heading, content_html) in enumerate(sections):
        if idx in used:
            continue
        if (
            strengths_idx is not None
            and gaps_idx is not None
            and idx in (strengths_idx, gaps_idx)
        ):
            used.add(strengths_idx)
            used.add(gaps_idx)
            s_h, s_c = sections[strengths_idx]
            g_h, g_c = sections[gaps_idx]
            body_parts.append(
                f'<div class="rs-editorial-grid">'
                f'<div class="rs-editorial-col">'
                f'<div class="rs-editorial-h" style="margin-top:0;padding-top:0;border-top:none;">{_esc(s_h)}</div>'
                f"{s_c}"
                f"</div>"
                f'<div class="rs-editorial-col">'
                f'<div class="rs-editorial-h" style="margin-top:0;padding-top:0;border-top:none;">{_esc(g_h)}</div>'
                f"{g_c}"
                f"</div>"
                f"</div>"
            )
            continue
        used.add(idx)
        heading_html = f'<div class="rs-editorial-h">{_esc(heading)}</div>' if heading else ""
        body_parts.append(f"{heading_html}{content_html}")

    provider_label = _esc(provider.upper() if provider else "NVIDIA NIM")
    if provider_label == "NVIDIA":
        provider_label = "NVIDIA NIM"
    return (
        f'<div class="rs-editorial">'
        f'<div class="rs-editorial-body">{"".join(body_parts)}</div>'
        f'<div class="rs-editorial-footer">Provider: {provider_label}</div>'
        f"</div>"
    )


token = os.getenv("GITHUB_TOKEN")
headers = {"Accept": "application/vnd.github+json"}
if token:
    headers["Authorization"] = f"Bearer {token}"


def safe_load(file_path):
    try:
        return joblib.load(file_path)
    except Exception:
        with open(file_path, "rb") as f:
            return pickle.load(f)


@st.cache_resource
def load_ml_assets():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "models")
    files = {
        "rf_model": "rf_model.pkl",
        "tfidf_readme": "tfidf_readme.pkl",
        "tfidf_topics": "tfidf_topics.pkl",
        "scaler": "scaler.pkl",
    }
    loaded = {}
    for key, filename in files.items():
        file_path = os.path.join(model_dir, filename)
        if not os.path.exists(file_path):
            st.error(f"Missing model artifact: `{filename}` was not found in `models/`.")
            st.stop()
        try:
            loaded[key] = safe_load(file_path)
        except Exception as err:
            st.error(f"Failed loading `{filename}`:")
            st.exception(err)
            st.stop()
    return (
        loaded["rf_model"],
        loaded["tfidf_readme"],
        loaded["tfidf_topics"],
        loaded["scaler"],
    )


@st.cache_resource
def load_explainer(_model):
    import shap

    return shap.TreeExplainer(_model)


def check_exceptions(features):
    exceptions = []
    if features.get("has_readme", 1) == 0:
        exceptions.append("No README detected.")
    elif features.get("readme_size", 0) < 50:
        exceptions.append("Very small README (less than 50 characters).")
    if not features.get("topics"):
        exceptions.append("No topics specified.")
    last_commit_days = features.get("last_commit_days")
    if last_commit_days is not None and last_commit_days > 730:
        exceptions.append("No commits in over 2 years.")
    return exceptions


def log_audit_trail(features, probability, prediction, threshold, caveats=None):
    import csv
    from datetime import datetime

    audit_dir = "audit_trail"
    if not os.path.exists(audit_dir):
        os.makedirs(audit_dir)
    csv_file = os.path.join(audit_dir, "scoring_decisions.csv")
    timestamp = datetime.now().isoformat()
    repo_id = features.get("full_name", "")
    logged_features = {
        "full_name": features.get("full_name", ""),
        "html_url": features.get("html_url", ""),
        "stars": features.get("stars", 0),
        "forks": features.get("forks", 0),
        "open_issues": features.get("open_issues", 0),
        "readme_size": features.get("readme_size", 0),
        "repo_age_days": features.get("repo_age_days", 0),
        "last_commit_days": features.get("last_commit_days", 0),
        "has_readme": features.get("has_readme", 0),
        "topics_count": len(features.get("topics", [])),
        "probability": f"{probability:.6f}",
        "prediction": prediction,
        "threshold": f"{threshold:.2f}",
        "timestamp": timestamp,
    }
    fieldnames = [
        "timestamp",
        "repo_id",
        "repo_url",
        "stars",
        "forks",
        "open_issues",
        "readme_size",
        "repo_age_days",
        "last_commit_days",
        "has_readme",
        "topics_count",
        "probability",
        "prediction",
        "threshold",
    ]
    file_exists = os.path.isfile(csv_file)
    with open(csv_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": timestamp,
                "repo_id": repo_id,
                "repo_url": logged_features["html_url"],
                "stars": logged_features["stars"],
                "forks": logged_features["forks"],
                "open_issues": logged_features["open_issues"],
                "readme_size": logged_features["readme_size"],
                "repo_age_days": logged_features["repo_age_days"],
                "last_commit_days": logged_features["last_commit_days"],
                "has_readme": logged_features["has_readme"],
                "topics_count": logged_features["topics_count"],
                "probability": logged_features["probability"],
                "prediction": logged_features["prediction"],
                "threshold": logged_features["threshold"],
            }
        )
    jsonl_file = os.path.join(audit_dir, "predictions.jsonl")
    logged_features_with_caveats = logged_features.copy()
    logged_features_with_caveats["caveats"] = caveats if caveats is not None else []
    with open(jsonl_file, "a", encoding="utf-8") as f:
        json.dump(logged_features_with_caveats, f)
        f.write("\n")


def run_analysis(target_repo: str, threshold_val: float) -> None:
    with st.status(f"Analyzing {target_repo}...", expanded=True) as status:
        st.write("Fetching GitHub metadata...")
        try:
            features = fetch_repo_features(target_repo, headers=headers)
        except RepoFetchError as e:
            status.update(label="Fetch failed", state="error")
            st.error(str(e))
            return

        st.write("Running Random Forest & SHAP...")
        topics = features["topics"]
        repo_age_days = features["repo_age_days"]
        x_dense = featurize(features, tfidf_readme, tfidf_topics, scaler)
        probability = rf_model.predict_proba(x_dense)[0][1]
        prediction = 1 if probability >= threshold_val else 0
        exceptions = check_exceptions(features)
        low_confidence = 0.4 <= probability <= 0.6
        warning_messages = exceptions.copy()
        if low_confidence:
            warning_messages.append("Low confidence prediction (probability near 0.5).")
        n_exceptions = len(exceptions)
        n_low_confidence_reasons = 1 if low_confidence else 0
        total_issues = n_exceptions + n_low_confidence_reasons

        st.write("Computing heuristic & security signals...")
        try:
            from scoring_engine import RepoScorer

            scorer = RepoScorer()
            heuristic_result = scorer.calculate_score(features)
            ml_score_pct = probability * 100
            heuristic_score = heuristic_result["total_score"]
            combined_score = (ml_score_pct + heuristic_score) / 2
            divergence = abs(ml_score_pct - heuristic_score)
        except Exception:
            heuristic_result = None
            ml_score_pct = probability * 100
            heuristic_score = None
            combined_score = None
            divergence = None

        st.write("Preparing AI review & report workspace...")
        st.session_state.repo_input_stored = target_repo
        st.session_state.report_content = None
        st.session_state.prediction_data = {
            "features": features,
            "threshold": threshold_val,
            "topics": topics,
            "repo_age_days": repo_age_days,
            "probability": probability,
            "prediction": prediction,
            "exceptions": exceptions,
            "low_confidence": low_confidence,
            "warning_messages": warning_messages,
            "n_exceptions": n_exceptions,
            "n_low_confidence_reasons": n_low_confidence_reasons,
            "total_issues": total_issues,
            "heuristic_result": heuristic_result,
            "ml_score_pct": ml_score_pct,
            "heuristic_score": heuristic_score,
            "combined_score": combined_score,
            "divergence": divergence,
        }
        status.update(label="Analysis complete", state="complete", expanded=False)


# ---------------------------------------------------------------------------
# App Initialization & Shell
# ---------------------------------------------------------------------------
rf_model, tfidf_readme, tfidf_topics, scaler = load_ml_assets()

if "repo_input_stored" not in st.session_state:
    st.session_state.repo_input_stored = ""
if "prediction_data" not in st.session_state:
    st.session_state.prediction_data = None
if "report_content" not in st.session_state:
    st.session_state.report_content = None
if "pending_example_repo" not in st.session_state:
    st.session_state.pending_example_repo = None

render_top_bar()

# Command-Bar Input
has_results = st.session_state.prediction_data is not None
col_in, col_go = st.columns([6.8, 1.4], gap="small")

with col_in:
    repo_input = st.text_input(
        "Repository",
        placeholder="scikit-learn/scikit-learn",
        value=st.session_state.repo_input_stored,
        label_visibility="collapsed",
    )
with col_go:
    analyze_clicked = st.button("Analyze", type="primary", key="predict_btn", use_container_width=True)

if has_results:
    col_thresh, _col_spacer, col_clr = st.columns([2.2, 2.8, 0.9], gap="small")
    with col_thresh:
        threshold = st.slider(
            "Quality threshold",
            min_value=0.1,
            max_value=0.9,
            value=0.3,
            step=0.05,
            help="Lower = higher recall; higher = higher precision. 5-fold CV F1 peaks near 0.30.",
        )
    with col_clr:
        st.markdown("<div style='height:22px;'></div>", unsafe_allow_html=True)
        if st.button("Clear", type="secondary", key="clear_btn", use_container_width=True):
            st.session_state.prediction_data = None
            st.session_state.repo_input_stored = ""
            st.session_state.report_content = None
            st.session_state.pending_example_repo = None
            st.rerun()
else:
    col_thresh, _col_spacer = st.columns([2.2, 3.3], gap="small")
    with col_thresh:
        threshold = st.slider(
            "Quality threshold",
            min_value=0.1,
            max_value=0.9,
            value=0.3,
            step=0.05,
            help="Lower = higher recall; higher = higher precision. 5-fold CV F1 peaks near 0.30.",
        )

# Handle pending example pill click or Analyze click
if st.session_state.pending_example_repo:
    chosen = st.session_state.pending_example_repo
    st.session_state.pending_example_repo = None
    run_analysis(chosen, threshold)
elif analyze_clicked and repo_input.strip():
    run_analysis(repo_input.strip(), threshold)

# Empty State
if st.session_state.prediction_data is None:
    render_html(
        '<p class="rs-empty-subtitle">Evaluate public GitHub repositories with a calibrated Random Forest classifier, SHAP attributions, and heuristic health checks.</p>'
    )
    render_html('<div class="rs-example-label">Examples</div>')
    examples = [
        "scikit-learn/scikit-learn",
        "tiangolo/fastapi",
        "pallets/flask",
        "octocat/Hello-World",
    ]
    ex_cols = st.columns(len(examples), gap="small")
    for idx, ex_repo in enumerate(examples):
        with ex_cols[idx]:
            if st.button(ex_repo, type="secondary", key=f"ex_{idx}", use_container_width=True):
                st.session_state.repo_input_stored = ex_repo
                st.session_state.pending_example_repo = ex_repo
                st.rerun()

    render_html(
        """
<div class="rs-footer-strip">
    <div class="rs-footer-cell">2,218 training repos</div>
    <div class="rs-footer-cell">5-fold CV ROC-AUC 0.936</div>
    <div class="rs-footer-cell">SHAP + LLM Review</div>
</div>
"""
    )

# ---------------------------------------------------------------------------
# Results View
# ---------------------------------------------------------------------------
if st.session_state.prediction_data is not None:
    data = st.session_state.prediction_data
    features = data["features"]
    threshold = data["threshold"]
    topics = data["topics"]
    repo_age_days = data["repo_age_days"]
    probability = data["probability"]
    prediction = data["prediction"]
    exceptions = data["exceptions"]
    low_confidence = data["low_confidence"]
    warning_messages = data["warning_messages"]
    total_issues = data["total_issues"]
    heuristic_result = data["heuristic_result"]
    combined_score = data["combined_score"]
    divergence = data["divergence"]

    primary_lang = features.get("primary_language") or features.get("language")
    lic_data = features.get("_license_data") or {}
    lic_spdx = lic_data.get("spdx_id") or ("Present" if features.get("has_license") else "No license")
    last_commit_days = features.get("last_commit_days", 0)
    meta_parts = []
    if primary_lang and str(primary_lang).strip().lower() != "unknown":
        meta_parts.append(_esc(primary_lang))
    meta_parts.append(_esc(lic_spdx))
    meta_parts.append(f"Updated {int(last_commit_days)}d ago")
    meta_line = " &middot; ".join(meta_parts)
    dot_color = "#34B37E" if prediction == 1 else "#DC6060"
    status_label = "High Quality" if prediction == 1 else "Low Quality / Unmaintained"
    bar_color = "#34B37E" if probability >= 0.7 else "#D99B38" if probability >= threshold else "#DC6060"

    render_html(
        f"""
<div class="rs-header-panel">
    <div class="rs-header-top">
        <div>
            <a class="rs-repo-slug" href="{_esc(features.get('html_url', '#'))}" target="_blank" rel="noopener">{_esc(features['full_name'])}</a>
            <div class="rs-repo-meta">
                <span>{meta_line}</span>
                <span class="rs-status-pill"><span class="rs-dot" style="background:{dot_color};"></span>{_esc(status_label)}</span>
            </div>
        </div>
        <div class="rs-conf-wrap">
            <div class="rs-conf-value">{probability:.1%}</div>
            <div class="rs-progress-track">
                <div class="rs-progress-fill" style="width:{probability * 100:.1f}%;background:{bar_color};"></div>
            </div>
            <div class="rs-conf-sub">Random Forest Probability (Threshold {threshold:.2f})</div>
        </div>
    </div>
    <div class="rs-kpi-strip">
        <div class="rs-kpi-cell">
            <div class="rs-kpi-label">Stars</div>
            <div class="rs-kpi-val">{int(features['stars']):,}</div>
        </div>
        <div class="rs-kpi-cell">
            <div class="rs-kpi-label">Forks</div>
            <div class="rs-kpi-val">{int(features['forks']):,}</div>
        </div>
        <div class="rs-kpi-cell">
            <div class="rs-kpi-label">Open Issues</div>
            <div class="rs-kpi-val">{int(features['open_issues']):,}</div>
        </div>
        <div class="rs-kpi-cell">
            <div class="rs-kpi-label">Repo Age</div>
            <div class="rs-kpi-val">{int(repo_age_days):,}d</div>
        </div>
    </div>
</div>
"""
    )

    if divergence is not None and divergence > 15:
        render_html(
            f'<div class="rs-divergence-strip">ML ({data["ml_score_pct"]:.1f}%) and Heuristic ({data["heuristic_score"]:.1f}/100) diverge by {divergence:.1f} points. Review both breakdowns in Explainability.</div>'
        )

    tab_overview, tab_why, tab_ai, tab_security, tab_trends, tab_report = st.tabs(
        ["Overview", "Explainability", "AI Review", "Security", "Trends", "Export"]
    )

    # -----------------------------------------------------------------------
    # Tab 1: Overview
    # -----------------------------------------------------------------------
    with tab_overview:
        ci_pill = (
            '<span class="rs-pill-present">Present</span>'
            if features.get("has_ci")
            else '<span class="rs-pill-missing">Missing</span>'
        )
        tests_pill = (
            '<span class="rs-pill-present">Present</span>'
            if features.get("has_tests")
            else '<span class="rs-pill-missing">Missing</span>'
        )
        lic_pill = (
            f'<span class="rs-pill-present">{_esc(lic_spdx)}</span>'
            if features.get("has_license")
            else '<span class="rs-pill-missing">Missing</span>'
        )
        topics_html = ""
        if topics:
            tags = "".join(f'<span class="rs-topic-tag">{_esc(t)}</span>' for t in topics[:12])
            topics_html = f'<div style="margin-top:14px;padding-top:12px;border-top:1px solid var(--border-row);">{tags}</div>'

        notes_html = ""
        if warning_messages:
            notes_html = "".join(
                f'<div class="rs-note-strip">{_esc(msg)}</div>' for msg in warning_messages
            )

        dim_bars_html = ""
        if heuristic_result and "components" in heuristic_result:
            comps = heuristic_result["components"]
            for label, key in [
                ("Maintenance", "maintenance"),
                ("Community", "community"),
                ("Documentation", "documentation"),
                ("Contributors", "contributors"),
            ]:
                dim_bars_html += render_component_bar_html(label, comps[key])
        else:
            dim_bars_html = '<div style="font-size:13px;color:var(--text-muted);">Heuristic breakdown unavailable.</div>'

        render_html(
            f"""
<div class="rs-overview-grid">
    <div class="rs-panel">
        <div class="rs-panel-title">Repository Health Signals</div>
        <div class="rs-spec-row"><span class="rs-spec-key">CI Pipeline</span>{ci_pill}</div>
        <div class="rs-spec-row"><span class="rs-spec-key">Test Suite</span>{tests_pill}</div>
        <div class="rs-spec-row"><span class="rs-spec-key">README Size</span><span class="rs-spec-val">{int(features.get('readme_size', 0)):,} chars</span></div>
        <div class="rs-spec-row"><span class="rs-spec-key">Contributors</span><span class="rs-spec-val">{int(features.get('total_contributors', 0)):,}</span></div>
        <div class="rs-spec-row"><span class="rs-spec-key">License</span>{lic_pill}</div>
        <div class="rs-spec-row"><span class="rs-spec-key">Last Commit</span><span class="rs-spec-val">{int(last_commit_days):,} days ago</span></div>
        {topics_html}
        {notes_html}
    </div>
    <div class="rs-panel">
        <div class="rs-panel-title">Heuristic Breakdown (RepoScorer)</div>
        {dim_bars_html}
    </div>
</div>
"""
        )

    # -----------------------------------------------------------------------
    # Tab 2: Explainability
    # -----------------------------------------------------------------------
    with tab_why:
        try:
            explainer = load_explainer(rf_model)
            x_dense_local = featurize(features, tfidf_readme, tfidf_topics, scaler)
            shap_values = explainer.shap_values(x_dense_local, check_additivity=False)
            if isinstance(shap_values, list):
                sv = shap_values[1][0]
            elif np.ndim(shap_values) == 3:
                sv = shap_values[0, :, 1]
            else:
                sv = shap_values[0]
            feature_names = (
                list(tfidf_readme.get_feature_names_out())
                + list(tfidf_topics.get_feature_names_out())
                + STRUCTURED_COLS
            )
            contrib = pd.DataFrame({"feature": feature_names, "shap_value": sv})
            contrib = contrib[contrib["shap_value"] != 0]
            top_pos = contrib.sort_values("shap_value", ascending=False).head(6)
            top_neg = contrib.sort_values("shap_value", ascending=True).head(6)
            expected_value = explainer.expected_value
            if isinstance(expected_value, (list, np.ndarray)):
                expected_value = np.ravel(expected_value)[-1]
            expected_value = float(expected_value)
            base_probability = 1 / (1 + np.exp(-expected_value))
            shift = probability - base_probability

            render_html(
                f"""
<div class="rs-eq-bar">
    <div class="rs-eq-cell">
        <div class="rs-kpi-label">Base Expectation</div>
        <div class="rs-kpi-val">{base_probability:.1%}</div>
    </div>
    <div class="rs-eq-cell">
        <div class="rs-kpi-label">Feature Shift</div>
        <div class="rs-kpi-val" style="color:{'#34B37E' if shift >= 0 else '#DC6060'};">{shift:+.1%}</div>
    </div>
    <div class="rs-eq-cell">
        <div class="rs-kpi-label">Final Prediction</div>
        <div class="rs-kpi-val">{probability:.1%}</div>
    </div>
</div>
"""
            )

            combined_shap = pd.concat([top_pos, top_neg], ignore_index=True)
            if not combined_shap.empty:
                combined_shap["abs_val"] = combined_shap["shap_value"].abs()
                combined_shap = combined_shap.sort_values("shap_value", ascending=False)
                max_abs = max(float(combined_shap["abs_val"].max()), 1e-6)
                shap_rows_html = []
                for _, row in combined_shap.iterrows():
                    val = float(row["shap_value"])
                    width_pct = min(100.0, (abs(val) / max_abs) * 100.0)
                    if val >= 0:
                        neg_bar = ""
                        pos_bar = f'<div style="width:{width_pct:.1f}%;height:8px;background:#34B37E;border-radius:0 3px 3px 0;"></div>'
                        val_color = "#34B37E"
                    else:
                        neg_bar = f'<div style="width:{width_pct:.1f}%;height:8px;background:#DC6060;border-radius:3px 0 0 3px;"></div>'
                        pos_bar = ""
                        val_color = "#DC6060"
                    shap_rows_html.append(
                        f'<div class="rs-shap-row">'
                        f'<div class="rs-shap-name" title="{_esc(row["feature"])}">{_esc(row["feature"])}</div>'
                        f'<div class="rs-shap-track">'
                        f'<div class="rs-shap-neg-half">{neg_bar}</div>'
                        f'<div class="rs-shap-axis"></div>'
                        f'<div class="rs-shap-pos-half">{pos_bar}</div>'
                        f"</div>"
                        f'<div class="rs-shap-val" style="color:{val_color};">{val:+.3f}</div>'
                        f"</div>"
                    )
                render_html(
                    f"""
<div class="rs-panel">
    <div class="rs-panel-title">SHAP Feature Attributions</div>
    {"".join(shap_rows_html)}
    <div style="margin-top:10px;font-size:12px;color:var(--text-muted);">Attributions reflect README/topic token patterns and structured metadata signals.</div>
</div>
"""
                )
        except Exception as err:
            st.caption(f"SHAP explanation unavailable: {err}")

        with st.expander("Heuristic Score Details (RepoScorer)", expanded=False):
            try:
                if heuristic_result is None:
                    from scoring_engine import RepoScorer

                    scorer = RepoScorer()
                    heuristic_result_local = scorer.calculate_score(features)
                else:
                    heuristic_result_local = heuristic_result
                ml_score_pct_local = probability * 100
                heuristic_score_local = heuristic_result_local["total_score"]
                delta = ml_score_pct_local - heuristic_score_local
                comps_local = heuristic_result_local["components"]
                bars_local = "".join(
                    render_component_bar_html(lbl, comps_local[k])
                    for lbl, k in [
                        ("Maintenance", "maintenance"),
                        ("Community", "community"),
                        ("Documentation", "documentation"),
                        ("Contributors", "contributors"),
                    ]
                )
                explanations_html = ""
                if heuristic_result_local.get("explanations"):
                    items = "".join(
                        f"<li>{_esc(exp)}</li>"
                        for exp in heuristic_result_local["explanations"][:3]
                    )
                    explanations_html = f'<ul style="margin:10px 0 0 0;padding-left:18px;font-size:13px;color:var(--text-secondary);">{items}</ul>'
                render_html(
                    f"""
<div class="rs-panel" style="margin-top:8px;">
    <div class="rs-spec-row"><span class="rs-spec-key">Heuristic Tier</span><span class="rs-spec-val">{_esc(heuristic_result_local['tier'])} ({heuristic_score_local:.1f}/100)</span></div>
    <div class="rs-spec-row" style="margin-bottom:14px;"><span class="rs-spec-key">Delta vs ML Model</span><span class="rs-spec-val">{delta:+.1f} pts</span></div>
    {bars_local}
    {explanations_html}
</div>
"""
                )
            except Exception as err:
                st.caption(f"Heuristic score unavailable: {err}")

    # -----------------------------------------------------------------------
    # Tab 3: AI Review
    # -----------------------------------------------------------------------
    with tab_ai:
        if AI_REVIEW_AVAILABLE:
            try:

                @st.cache_data(ttl=86400, show_spinner=False)
                def _cached_ai_review(
                    readme_text_clean: str,
                    features_hashable: tuple,
                    prediction: int,
                    probability: float,
                ):
                    features_dict = dict(features_hashable)
                    return generate_ai_review(
                        readme_content=readme_text_clean,
                        features=features_dict,
                        prediction=prediction,
                        probability=probability,
                    )

                readme_text = features.get("readme_text_clean", "")
                features_hashable = tuple(sorted(features.items()))
                with st.spinner("Generating AI review..."):
                    ai_result = _cached_ai_review(
                        readme_text, features_hashable, prediction, probability
                    )
                if ai_result.get("status") == "success":
                    formatted_md = format_ai_review_for_display(ai_result)
                    render_html(
                        render_editorial_review_html(
                            formatted_md, ai_result.get("provider", "nvidia")
                        )
                    )
                else:
                    _cached_ai_review.clear()
                    err_text = strip_emojis(format_ai_review_for_display(ai_result))
                    st.error(err_text)
            except Exception as err:
                st.error(f"AI review unavailable: {str(err)}")
        else:
            st.caption("AI review unavailable: ai_review module not found.")

    # -----------------------------------------------------------------------
    # Tab 4: Security
    # -----------------------------------------------------------------------
    with tab_security:
        with st.spinner("Scanning repository for vulnerabilities..."):
            try:
                from reposcore_utils import clone_repo_bounded
                from security_scanner import scan_repository

                repo_size_kb = features.get("size", 0) if "size" in features else 1000
                repo_path = clone_repo_bounded(
                    features.get("full_name", st.session_state.repo_input_stored),
                    repo_size_kb,
                )
                if repo_path and os.path.exists(repo_path):
                    try:
                        scan_result = scan_repository(repo_path)
                        render_html(
                            f"""
<div class="rs-stat-strip">
    <div class="rs-stat-cell">
        <div class="rs-kpi-label">Total</div>
        <div class="rs-kpi-val">{scan_result.total_vulnerabilities}</div>
    </div>
    <div class="rs-stat-cell">
        <div class="rs-kpi-label">Critical</div>
        <div class="rs-kpi-val" style="color:{'#DC6060' if scan_result.critical_count > 0 else 'var(--text-primary)'};">{scan_result.critical_count}</div>
    </div>
    <div class="rs-stat-cell">
        <div class="rs-kpi-label">High</div>
        <div class="rs-kpi-val" style="color:{'#D99B38' if scan_result.high_count > 0 else 'var(--text-primary)'};">{scan_result.high_count}</div>
    </div>
    <div class="rs-stat-cell">
        <div class="rs-kpi-label">Medium</div>
        <div class="rs-kpi-val">{scan_result.medium_count}</div>
    </div>
</div>
<div class="rs-panel">
    <div class="rs-spec-row"><span class="rs-spec-key">Risk Level</span><span class="rs-spec-val">{_esc(scan_result.risk_level)}</span></div>
    <div class="rs-spec-row"><span class="rs-spec-key">Scan Method</span><span class="rs-spec-val">{_esc(scan_result.scan_method)}</span></div>
    <div class="rs-spec-row"><span class="rs-spec-key">Dependencies Found</span><span class="rs-spec-val">{scan_result.dependencies_found}</span></div>
</div>
"""
                        )
                        if scan_result.vulnerabilities:
                            rows_html = []
                            for vuln in scan_result.vulnerabilities[:10]:
                                fix_ver = _esc(vuln.fix_version) if vuln.fix_version else "—"
                                rows_html.append(
                                    f"<tr>"
                                    f"<td class='mono' style='color:var(--text-primary);'>{_esc(vuln.package_name)}</td>"
                                    f"<td class='mono'>{_esc(vuln.severity.value)}</td>"
                                    f"<td class='mono'>{_esc(vuln.version)}</td>"
                                    f"<td class='mono'>{_esc(vuln.vulnerability_id)}</td>"
                                    f"<td class='mono'>{fix_ver}</td>"
                                    f"</tr>"
                                )
                            render_html(
                                f"""
<div class="rs-panel">
    <div class="rs-panel-title">Detected Vulnerabilities</div>
    <table class="rs-table">
        <thead><tr><th>Package</th><th>Severity</th><th>Version</th><th>ID</th><th>Fix</th></tr></thead>
        <tbody>{"".join(rows_html)}</tbody>
    </table>
</div>
"""
                            )
                        else:
                            render_html(
                                '<div class="rs-panel" style="color:var(--text-secondary);font-size:13px;">No known vulnerabilities detected.</div>'
                            )
                    finally:
                        shutil.rmtree(repo_path, ignore_errors=True)
                else:
                    st.warning("Repository too large to scan for vulnerabilities (max 50MB).")
            except ImportError:
                st.caption("Security scanner not available.")
            except Exception as err:
                st.error(f"Security scan failed: {str(err)}")

        try:
            from license_checker import check_license_from_repo

            lic_result = check_license_from_repo(None, github_license=features.get("_license_data"))
            lic_name = lic_result.license_info.name if lic_result.license_info else "Unknown"
            lic_spdx_val = lic_result.license_info.spdx_id if lic_result.license_info else "NOASSERTION"
            compat_text = "Yes" if lic_result.commercial_compatible else "No"
            warnings_html = ""
            if lic_result.warnings:
                warnings_html = "".join(
                    f'<div class="rs-note-strip">{_esc(w)}</div>' for w in lic_result.warnings
                )
            render_html(
                f"""
<div class="rs-panel">
    <div class="rs-panel-title">License Compliance</div>
    <div class="rs-spec-row"><span class="rs-spec-key">License</span><span class="rs-spec-val">{_esc(lic_name)}</span></div>
    <div class="rs-spec-row"><span class="rs-spec-key">SPDX Identifier</span><span class="rs-spec-val">{_esc(lic_spdx_val)}</span></div>
    <div class="rs-spec-row"><span class="rs-spec-key">Compliance Score</span><span class="rs-spec-val">{lic_result.compliance_score}/100</span></div>
    <div class="rs-spec-row"><span class="rs-spec-key">Commercial Compatible</span><span class="rs-spec-val">{compat_text}</span></div>
    {warnings_html}
</div>
"""
            )
        except ImportError:
            st.caption("License checker not available.")
        except Exception as err:
            st.caption(f"License check unavailable: {str(err)}")

    # -----------------------------------------------------------------------
    # Tab 5: Trends
    # -----------------------------------------------------------------------
    with tab_trends:
        with st.spinner("Analyzing repository trends..."):
            try:
                from trends_analyzer import analyze_repository, get_trend_summary

                trend_target = features.get("full_name", st.session_state.repo_input_stored)
                trend_analysis = analyze_repository(trend_target, features, headers)
                stars_30d_row = (
                    f'<div class="rs-spec-row"><span class="rs-spec-key">Stars 30 Days Ago</span><span class="rs-spec-val">{trend_analysis.stars_30d_ago:,}</span></div>'
                    if trend_analysis.stars_30d_ago
                    else ""
                )
                stars_90d_row = (
                    f'<div class="rs-spec-row"><span class="rs-spec-key">Stars 90 Days Ago</span><span class="rs-spec-val">{trend_analysis.stars_90d_ago:,}</span></div>'
                    if trend_analysis.stars_90d_ago
                    else ""
                )
                render_html(
                    f"""
<div class="rs-stat-strip">
    <div class="rs-stat-cell">
        <div class="rs-kpi-label">Star Growth (30d)</div>
        <div class="rs-kpi-val">{trend_analysis.star_growth_rate_30d:+.1f}%</div>
    </div>
    <div class="rs-stat-cell">
        <div class="rs-kpi-label">Star Growth (90d)</div>
        <div class="rs-kpi-val">{trend_analysis.star_growth_rate_90d:+.1f}%</div>
    </div>
    <div class="rs-stat-cell">
        <div class="rs-kpi-label">Commits (90d)</div>
        <div class="rs-kpi-val">{trend_analysis.commit_activity_90d}</div>
    </div>
    <div class="rs-stat-cell">
        <div class="rs-kpi-label">Health Score</div>
        <div class="rs-kpi-val">{trend_analysis.health_score}</div>
    </div>
</div>
<div class="rs-panel">
    <div class="rs-panel-title">Activity &amp; Momentum</div>
    <div class="rs-spec-row"><span class="rs-spec-key">Health Status</span><span class="rs-spec-val">{_esc(trend_analysis.health_status.title())}</span></div>
    <div class="rs-spec-row"><span class="rs-spec-key">Trend Direction</span><span class="rs-spec-val">{_esc(trend_analysis.trend_direction.title())}</span></div>
    <div class="rs-spec-row"><span class="rs-spec-key">Activity Trend</span><span class="rs-spec-val">{_esc(trend_analysis.activity_trend.title())}</span></div>
    <div class="rs-spec-row"><span class="rs-spec-key">Commit Frequency</span><span class="rs-spec-val">{_esc(trend_analysis.commit_frequency.replace('_', ' ').title())}</span></div>
    <div class="rs-spec-row"><span class="rs-spec-key">Fork Ratio</span><span class="rs-spec-val">{trend_analysis.fork_ratio:.3f} ({_esc(trend_analysis.fork_ratio_interpretation.replace('_', ' ').title())})</span></div>
    {stars_30d_row}
    {stars_90d_row}
    <div style="margin-top:12px;padding-top:12px;border-top:1px solid var(--border-row);font-size:13px;color:var(--text-secondary);">{_esc(get_trend_summary(trend_analysis))}</div>
</div>
"""
                )
            except ImportError:
                st.caption("Trend analyzer not available.")
            except Exception as err:
                st.error(f"Trend analysis failed: {str(err)}")

    # -----------------------------------------------------------------------
    # Tab 6: Export
    # -----------------------------------------------------------------------
    with tab_report:
        if "report_content" not in st.session_state:
            st.session_state.report_content = None
        if "report_format_generated" not in st.session_state:
            st.session_state.report_format_generated = "html"

        render_html(
            """
<div class="rs-panel" style="margin-top:0.75rem;">
    <div class="rs-panel-title">Export Quality Report</div>
    <div style="font-size:13px;color:var(--text-secondary);">Generate a self-contained HTML report for presentation or structured JSON for downstream pipelines.</div>
</div>
"""
        )

        exp_col1, exp_col2 = st.columns([3, 1.2], gap="small")
        with exp_col1:
            report_format = st.selectbox(
                "Report Format",
                ["html", "json"],
                format_func=lambda fmt: "HTML Report (standalone printable)"
                if fmt == "html"
                else "JSON Report (machine-readable)",
                label_visibility="collapsed",
            )
        with exp_col2:
            gen_clicked = st.button(
                "Generate Report",
                type="primary",
                key="generate_report_btn",
                use_container_width=True,
            )

        if gen_clicked:
            with st.spinner("Generating report..."):
                try:
                    from report_generator import generate_report

                    st.session_state.report_content = generate_report(
                        full_name=features["full_name"],
                        html_url=features.get("html_url", ""),
                        features=features,
                        ml_probability=probability,
                        heuristic_score=heuristic_result,
                        combined_score=combined_score
                        if combined_score
                        else (
                            probability * 100
                            + (heuristic_result.get("total_score", 0) if heuristic_result else 0)
                        )
                        / 2,
                        format=report_format,
                    )
                    st.session_state.report_format_generated = report_format
                except ImportError:
                    st.caption("Report generator not available.")
                    st.session_state.report_content = None
                except Exception as err:
                    st.error(f"Report generation failed: {str(err)}")
                    st.session_state.report_content = None

        if st.session_state.report_content:
            report_content = st.session_state.report_content
            active_fmt = st.session_state.get("report_format_generated", report_format)
            slug = features["full_name"].replace("/", "_")
            if active_fmt == "json":
                st.json(json.loads(report_content))
                st.download_button(
                    label="Download JSON Report",
                    data=report_content.encode("utf-8"),
                    file_name=f"reposcore_report_{slug}.json",
                    mime="application/json",
                    key="download_report_btn",
                )
            else:
                st.components.v1.html(report_content, height=600, scrolling=True)
                st.download_button(
                    label="Download HTML Report",
                    data=report_content.encode("utf-8"),
                    file_name=f"reposcore_report_{slug}.html",
                    mime="text/html",
                    key="download_report_btn",
                )
