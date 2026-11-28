# Shared helpers for all the dashboard pages:
# - get_table(): ask the FastAPI backend for a table (or build it directly if the API is not running)
# - the look of the dashboard (CSS and the Plotly chart style)
# - small building blocks: page header, KPI cards, finding boxes, charts

import os

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import requests
import streamlit as st

import data
import ml

# Address of the FastAPI backend (can be changed with the API_URL environment variable)
API_URL = os.environ.get('API_URL', 'http://127.0.0.1:8000')

# ---------------------------------------------------------------
# Colors: one color per meaning, used the same way on every page
# ---------------------------------------------------------------
BLUE = '#257de0'
ORANGE = '#f47230'
AQUA = '#00b894'
YELLOW = '#f2a600'
MAGENTA = '#ee7fac'
GREEN = '#008a17'
VIOLET = '#6a4ce2'
RED = '#ec4647'
GRAY = '#9c9c9c'
COLORS = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]

# light -> dark blue, for "more = darker" charts (maps, treemaps)
BLUE_SCALE = ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e']

# Fixed colors for groups that appear on many pages
STATUS_COLORS = {'On time': BLUE, 'Late': ORANGE}
CUSTOMER_COLORS = {'One-Time Customer': BLUE, 'Repeat Customer': ORANGE}
PAYMENT_COLORS = {'credit_card': BLUE, 'boleto': ORANGE, 'voucher': AQUA, 'debit_card': YELLOW}
MODEL_COLORS = {'Logistic Regression': BLUE, 'Decision Tree': ORANGE, 'Random Forest': AQUA,
                'XGBoost': YELLOW, 'SVC': MAGENTA}

# ---------------------------------------------------------------
# Plotly style for all charts
# ---------------------------------------------------------------
pio.templates['olist'] = go.layout.Template(
    layout=dict(
        font=dict(family='Inter, system-ui, Segoe UI, sans-serif', size=13, color='#191919'),
        colorway=COLORS,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        # title at the top, legend under it (just above the plot), so they never overlap
        title=dict(font=dict(size=16, color='#191919'), x=0.01, xanchor='left', xref='container',
                   y=0.985, yanchor='top', yref='container'),
        xaxis=dict(gridcolor='#e7e7e7', linecolor='#c2c2c2', zeroline=False, title_font_color='#666666',
                   tickfont_color='#666666'),
        yaxis=dict(gridcolor='#e7e7e7', linecolor='#c2c2c2', zeroline=False, title_font_color='#666666',
                   tickfont_color='#666666'),
        legend=dict(title_text='', orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0,
                    font_color='#666666'),
        hoverlabel=dict(bgcolor='white', bordercolor='#e7e7e7', font=dict(color='#191919', size=13)),
        margin=dict(t=85, b=40, l=10, r=10),
        bargap=0.25,
    )
)
pio.templates.default = 'plotly_white+olist'


# ---------------------------------------------------------------
# Data: ask the API first, build the table directly if the API is not running
# ---------------------------------------------------------------
@st.cache_data(show_spinner='Loading data...')
def get_table(name):
    try:
        response = requests.get(f'{API_URL}/tables/{name}', timeout=60)
        response.raise_for_status()
        table = pd.DataFrame(response.json())
    except requests.RequestException:
        table = data.TABLES[name]()

    # dates arrive from the API as text -> turn them back into dates
    for column in table.columns:
        if 'month' in column or 'date' in column:
            table[column] = pd.to_datetime(table[column])
    return table


@st.cache_data(show_spinner='Loading the models...')
def get_model_table(name):
    """name = 'results' (model results) or 'importance' (feature importance)."""
    try:
        response = requests.get(f'{API_URL}/models/{name}', timeout=60)
        response.raise_for_status()
        return pd.DataFrame(response.json())
    except requests.RequestException:
        return ml.model_results() if name == 'results' else ml.feature_importance()


def predict(customer):
    """Send the first order to the API and get the answer of every model."""
    try:
        response = requests.post(f'{API_URL}/predict', json=customer, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return ml.predict_all(customer)


@st.cache_data(ttl=30, show_spinner=False)
def api_is_running():
    try:
        return requests.get(API_URL, timeout=2).ok
    except requests.RequestException:
        return False


# ---------------------------------------------------------------
# Look of the pages
# ---------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, button, input { font-family: 'Inter', system-ui, sans-serif; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1300px; }
h1, h2, h3 { letter-spacing: -0.02em; }

/* Page header */
.page-header { margin-bottom: 1.2rem; }
.page-header .eyebrow { color: #257de0; font-weight: 700; font-size: 0.8rem; letter-spacing: 0.08em;
                        text-transform: uppercase; }
.page-header h1 { font-size: 2.1rem; font-weight: 800; margin: 0.2rem 0 0.3rem 0; padding: 0; color: #191919; }
.page-header p { color: #666666; font-size: 1.02rem; margin: 0; max-width: 900px; }

/* Hero banner (overview page) */
.hero { background: linear-gradient(120deg, #0e3d7e 0%, #1b64be 55%, #338ced 100%); color: white;
        border-radius: 18px; padding: 2.4rem 2.6rem; margin-bottom: 1.6rem; position: relative; overflow: hidden; }
.hero::after { content: ''; position: absolute; right: -80px; top: -80px; width: 320px; height: 320px;
               border-radius: 50%; background: rgba(255,255,255,0.07); }
.hero .eyebrow { font-weight: 700; font-size: 0.8rem; letter-spacing: 0.1em; text-transform: uppercase; opacity: 0.8; }
.hero h1 { color: white; font-size: 2.5rem; font-weight: 800; line-height: 1.15; margin: 0.4rem 0 0.8rem 0; padding: 0; }
.hero p { font-size: 1.08rem; opacity: 0.92; max-width: 820px; margin: 0 0 1.2rem 0; }
.tag { display: inline-block; background: rgba(255,255,255,0.15); border: 1px solid rgba(255,255,255,0.25);
       border-radius: 999px; padding: 0.25rem 0.8rem; margin: 0 0.35rem 0.35rem 0; font-size: 0.82rem; font-weight: 500; }

/* KPI cards */
.kpi-grid { display: grid; gap: 0.9rem; margin-bottom: 1.4rem; }
.kpi-card { background: white; border: 1px solid rgba(11,11,11,0.08); border-radius: 14px; padding: 1rem 1.15rem;
            box-shadow: 0 1px 2px rgba(16,24,40,0.04); }
.kpi-card .label { color: #666666; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-card .value { color: #191919; font-size: 1.75rem; font-weight: 800; margin-top: 0.25rem; line-height: 1.2; }
.kpi-card .note { color: #666666; font-size: 0.82rem; margin-top: 0.2rem; }
.kpi-card.accent { border-top: 4px solid #257de0; }
.kpi-card.highlight { border-top: 4px solid #f47230; }
@media (max-width: 900px) { .kpi-grid { grid-template-columns: repeat(2, 1fr) !important; } }

/* Finding box */
.finding { background: #f1f7fe; border-left: 4px solid #257de0; border-radius: 10px; padding: 0.9rem 1.1rem;
           margin: 0.4rem 0 1rem 0; color: #191919; font-size: 0.95rem; line-height: 1.55; }
.finding b.title { color: #1757ac; display: block; margin-bottom: 0.2rem; font-size: 0.78rem;
                   text-transform: uppercase; letter-spacing: 0.06em; }
.finding.warn { background: #fff4ee; border-left-color: #f47230; }
.finding.warn b.title { color: #b8501c; }

/* Workflow steps (overview page) */
.step-card { background: white; border: 1px solid rgba(11,11,11,0.08); border-radius: 14px; padding: 1.2rem;
             height: 100%; box-shadow: 0 1px 2px rgba(16,24,40,0.04); }
.step-card .num { display: inline-flex; align-items: center; justify-content: center; width: 34px; height: 34px;
                  border-radius: 10px; background: #e8f2fd; color: #1757ac; font-weight: 800; margin-bottom: 0.6rem; }
.step-card h4 { margin: 0 0 0.35rem 0; font-size: 1.02rem; font-weight: 700; color: #191919; padding: 0; }
.step-card p { color: #666666; font-size: 0.88rem; margin: 0; line-height: 1.5; }
.step-card .file { display: inline-block; margin-top: 0.6rem; font-family: ui-monospace, Consolas, monospace;
                   font-size: 0.75rem; color: #1757ac; background: #f1f7fe; border-radius: 6px; padding: 0.1rem 0.45rem; }

.section-title { font-size: 1.3rem; font-weight: 800; color: #191919; margin: 1.6rem 0 0.2rem 0; }
.section-sub { color: #666666; font-size: 0.95rem; margin-bottom: 0.8rem; }

/* Sidebar */
[data-testid="stSidebar"] { border-right: 1px solid rgba(11,11,11,0.06); }
.sidebar-brand { font-weight: 800; font-size: 1.15rem; color: #191919; }
.sidebar-brand span { color: #257de0; }
.api-status { font-size: 0.82rem; color: #666666; }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
</style>
"""


def setup_page():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(eyebrow, title, subtitle):
    st.markdown(f"""
    <div class="page-header">
        <div class="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>""", unsafe_allow_html=True)


def kpi_cards(cards, style='accent'):
    """cards = list of (label, value, note). Draws one row of KPI cards."""
    html = ''
    for label, value, note in cards:
        html += f"""<div class="kpi-card {style}"><div class="label">{label}</div>
                    <div class="value">{value}</div><div class="note">{note}</div></div>"""
    st.markdown(f'<div class="kpi-grid" style="grid-template-columns: repeat({len(cards)}, 1fr);">{html}</div>',
                unsafe_allow_html=True)


def finding(text, title='Finding', warn=False):
    css_class = 'finding warn' if warn else 'finding'
    st.markdown(f'<div class="{css_class}"><b class="title">{title}</b>{text}</div>', unsafe_allow_html=True)


def section(title, subtitle=''):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


def room_for_labels(fig, max_value):
    """Horizontal bars with the number at the end: make the axis a bit longer so the number fits."""
    fig.update_xaxes(range=[0, max_value * 1.2])


def show_chart(fig, height=420):
    fig.update_layout(height=height, legend_title_text='')
    st.plotly_chart(fig, width='stretch', config={'displaylogo': False})


# ---------------------------------------------------------------
# Number formats
# ---------------------------------------------------------------
def money(value):
    """13221498 -> 'R$ 13.2M'"""
    if value >= 1_000_000:
        return f'R$ {value / 1_000_000:.1f}M'
    if value >= 1_000:
        return f'R$ {value / 1_000:.0f}K'
    return f'R$ {value:.0f}'


def number(value):
    """96478 -> '96,478'"""
    return f'{value:,.0f}'
