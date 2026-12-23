def get_dashboard_css() -> str:
    return """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0a0e17 !important;
    color: #c9d1d9 !important;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.1rem 1.8rem 2rem 1.8rem !important; max-width: 100% !important; }
.stApp { background-color: #0a0e17 !important; }

/* ── Top header bar ───────────────────────────────────── */
.cl-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #1e2d3d;
    padding-bottom: 0.7rem;
    margin-bottom: 1rem;
    flex-wrap: wrap;
    gap: 0.75rem;
}
.cl-logo {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.2rem;
    font-weight: 700;
    color: #58a6ff;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.cl-tagline {
    font-size: 0.7rem;
    color: #8b949e;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-top: 2px;
}
.ai-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    color: #3fb950;
    background: #10261b;
    border: 1px solid #238636;
    padding: 3px 10px;
    border-radius: 999px;
    letter-spacing: 0.04em;
}
.ai-badge::before {
    content: "● ";
    animation: blink 1.6s infinite;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.35} }

/* ── KPI metric tiles ─────────────────────────────────── */
.kpi-row { display: flex; gap: 0.85rem; margin-bottom: 1rem; flex-wrap: wrap; }
.kpi-tile {
    flex: 1;
    min-width: 155px;
    background: #0d1117;
    border: 1px solid #1e2d3d;
    border-radius: 6px;
    padding: 0.8rem 1rem;
    position: relative;
    overflow: hidden;
}
.kpi-tile::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
}
.kpi-tile.kpi-total::before    { background: #58a6ff; }
.kpi-tile.kpi-high::before     { background: #f85149; }
.kpi-tile.kpi-medium::before   { background: #d29922; }
.kpi-tile.kpi-override::before { background: #a371f7; }
.kpi-tile.kpi-cloud::before    { background: #64748b; }

.kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    color: #8b949e;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.65rem;
    font-weight: 700;
    color: #e6edf3;
    line-height: 1.05;
}
.kpi-sub {
    font-size: 0.66rem;
    color: #6e7681;
    margin-top: 0.25rem;
}

/* ── Section headers ──────────────────────────────────── */
.section-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: #8b949e;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    border-bottom: 1px solid #1e2d3d;
    padding-bottom: 0.35rem;
    margin-bottom: 0.75rem;
}

/* ── Recon / Conflict Cards ───────────────────────────── */
.recon-card {
    background: #0d1117;
    border: 1px solid #30363d;
    border-left: 3px solid #d29922;
    border-radius: 5px;
    padding: 0.75rem 0.9rem;
    margin-bottom: 0.65rem;
}
.recon-card.conflict { border-left-color: #f85149; }
.recon-card.occluded { border-left-color: #a371f7; }
.recon-card.rumor    { border-left-color: #d29922; }
.recon-card.single   { border-left-color: #64748b; }

.status-pill {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.58rem;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 3px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.pill-conflict { background: #3d1a1a; color: #f85149; border: 1px solid #6e2b2b; }
.pill-occluded { background: #261b3d; color: #c297ff; border: 1px solid #4c337a; }
.pill-rumor    { background: #332910; color: #d29922; border: 1px solid #66501f; }
.pill-single   { background: #1e293b; color: #94a3b8; border: 1px solid #334155; }
.pill-agreed   { background: #10261b; color: #3fb950; border: 1px solid #238636; }

.tag-chip {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    background: #162333;
    color: #58a6ff;
    border: 1px solid #27405c;
    padding: 2px 7px;
    border-radius: 3px;
    margin: 2px 4px 2px 0;
}
.quote-card {
    background: #0d1117;
    border: 1px solid #1e2d3d;
    border-left: 2px solid #58a6ff;
    border-radius: 4px;
    padding: 0.55rem 0.75rem;
    margin-bottom: 0.45rem;
    font-size: 0.78rem;
    line-height: 1.42;
}
.quote-card.unverified { border-left-color: #d29922; }
.rationale-box {
    background: #0d1522;
    border: 1px solid #21374f;
    border-radius: 6px;
    padding: 0.75rem 0.95rem;
    font-size: 0.78rem;
    line-height: 1.5;
    color: #c9d1d9;
    margin-top: 0.5rem;
}
.limitations-box {
    background: #16140f;
    border: 1px solid #4d3e1e;
    border-left: 3px solid #d29922;
    border-radius: 5px;
    padding: 0.85rem 1.05rem;
    font-size: 0.78rem;
    line-height: 1.55;
    color: #d9d0bd;
}
.legend-strip {
    display: flex;
    gap: 1rem;
    flex-wrap: wrap;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.64rem;
    color: #8b949e;
    margin-top: 0.4rem;
}
.legend-dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 2px;
    margin-right: 4px;
    vertical-align: middle;
}

/* ── Crisis legacy cards ──────────────────────────────── */
.crisis-card {
    background: #0d1117;
    border: 1px solid #1e2d3d;
    border-left: 3px solid #58a6ff;
    border-radius: 4px;
    padding: 0.75rem 0.95rem;
    margin-bottom: 0.6rem;
}
.crisis-card.sev-high   { border-left-color: #f85149; }
.crisis-card.sev-medium { border-left-color: #d29922; }
.crisis-card.sev-low    { border-left-color: #238636; }

/* ── Footer ───────────────────────────────────────────── */
.dl-footer {
    margin-top: 2.2rem;
    padding: 0.9rem 1rem 0.4rem 1rem;
    border-top: 1px solid #1e2d3d;
    text-align: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #8b949e;
    letter-spacing: 0.04em;
}
.dl-footer a { color: #58a6ff; text-decoration: none; }
.dl-footer a:hover { text-decoration: underline; }

/* ── Streamlit overrides ──────────────────────────────── */
div[data-testid="stMetric"] { display: none; }
.stSelectbox > div > div {
    background: #0d1117 !important;
    border-color: #1e2d3d !important;
    color: #c9d1d9 !important;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem;
    border-bottom: 1px solid #1e2d3d;
    padding-bottom: 0.25rem;
}
.stTabs [data-baseweb="tab"] {
    background: #0d1117;
    border: 1px solid #1e2d3d;
    border-radius: 5px 5px 0 0;
    color: #8b949e;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    padding: 0.45rem 0.95rem;
}
.stTabs [aria-selected="true"] {
    background: #162333 !important;
    border-color: #58a6ff !important;
    color: #e6edf3 !important;
}
button[kind="primary"] {
    background: #1f3a5f !important;
    border: 1px solid #58a6ff !important;
    color: #58a6ff !important;
}
</style>
"""
