"""Global CSS styles for RepoScore Streamlit UI."""

import streamlit as st


def inject_styles() -> None:
    """Inject application CSS into the Streamlit page."""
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
    @media (max-width: 768px) {
        .rs-header-top {
            flex-direction: column;
            align-items: flex-start;
        }
        .rs-conf-wrap {
            text-align: left;
            min-width: 100%;
        }
        .rs-kpi-strip,
        .rs-stat-strip {
            grid-template-columns: repeat(2, 1fr);
        }
        .rs-kpi-cell:nth-child(2n),
        .rs-stat-cell:nth-child(2n) {
            border-right: none;
        }
        .rs-overview-grid,
        .rs-eq-bar {
            grid-template-columns: 1fr;
        }
        .rs-eq-cell {
            border-right: none;
            border-bottom: 1px solid var(--border-hairline);
        }
        .rs-eq-cell:last-child {
            border-bottom: none;
        }
    }
    </style>
    """,
        unsafe_allow_html=True,
    )
