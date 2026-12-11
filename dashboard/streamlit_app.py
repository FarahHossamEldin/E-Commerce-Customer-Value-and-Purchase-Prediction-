# Olist Customer Analytics: the whole dashboard in one Streamlit file.
#
# It uses the results of the 3 project notebooks:
#   1_data_cleaning.ipynb -> the cleaned data in data/processed/parquet
#   2_EDA.ipynb           -> the analysis pages (same steps)
#   3_Modelling.ipynb     -> the model results and the saved models in models/
#
# Run it locally:   streamlit run streamlit_app.py
# Online:           Streamlit Community Cloud (main file = streamlit_app.py)
#
# The file has 6 parts:
#   1. Settings (paths, colors, chart style, page style)
#   2. Data: the tables for the analysis pages
#   3. Models: results, loading the saved models and predicting
#   4. Small building blocks (page header, KPI cards, finding boxes, charts)
#   5. The pages (one function per page)
#   6. The navigation (sidebar with all the pages)

from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

st.set_page_config(page_title='Olist Customer Analytics', page_icon='🛒', layout='wide')


# =====================================================================
# 1. SETTINGS
# =====================================================================
# The project folder = the folder that has "data" and "models" in it.
# It is the folder of this file, or the folder above it if this file is inside a folder like "dashboard".
# (lowercase names work on Windows and on the Linux server of Streamlit Cloud)
PROJECT_FOLDER = Path(__file__).parent
if not (PROJECT_FOLDER / 'data').exists():
    PROJECT_FOLDER = PROJECT_FOLDER.parent
DATA_FOLDER = PROJECT_FOLDER / 'data' / 'processed' / 'parquet'
MODELS_FOLDER = PROJECT_FOLDER / 'models'

# Only complete months are used for the monthly charts (same as 2_EDA)
FIRST_MONTH = '2017-01-01'
LAST_MONTH = '2018-08-01'

# Colors: one color per meaning, used the same way on every page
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
BLUE_SCALE = ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e']   # light -> dark, "more = darker"
STATUS_COLORS = {'On time': BLUE, 'Late': ORANGE}
CUSTOMER_COLORS = {'One-Time Customer': BLUE, 'Repeat Customer': ORANGE}
PAYMENT_COLORS = {'credit_card': BLUE, 'boleto': ORANGE, 'voucher': AQUA, 'debit_card': YELLOW}

# Plotly style for all charts
pio.templates['olist'] = go.layout.Template(layout=dict(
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
))
pio.templates.default = 'plotly_white+olist'

# Page style (cards, header, finding boxes)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input { font-family: 'Inter', system-ui, sans-serif; }
.block-container { padding-top: 4rem; padding-bottom: 3rem; max-width: 1300px; }
h1, h2, h3 { letter-spacing: -0.02em; }

.page-header { margin-bottom: 1.2rem; }
.page-header .eyebrow { color: #257de0; font-weight: 700; font-size: 0.8rem; letter-spacing: 0.08em; text-transform: uppercase; }
.page-header h1 { font-size: 2.1rem; font-weight: 800; margin: 0.2rem 0 0.3rem 0; padding: 0; color: #191919; }
.page-header p { color: #666666; font-size: 1.02rem; margin: 0; max-width: 900px; }

.hero { background: linear-gradient(120deg, #0e3d7e 0%, #1b64be 55%, #338ced 100%); color: white;
        border-radius: 18px; padding: 2.4rem 2.6rem; margin-bottom: 1.6rem; position: relative; overflow: hidden; }
.hero::after { content: ''; position: absolute; right: -80px; top: -80px; width: 320px; height: 320px;
               border-radius: 50%; background: rgba(255,255,255,0.07); }
.hero .eyebrow { font-weight: 700; font-size: 0.8rem; letter-spacing: 0.1em; text-transform: uppercase; opacity: 0.8; }
.hero h1 { color: white; font-size: 2.5rem; font-weight: 800; line-height: 1.15; margin: 0.4rem 0 0.8rem 0; padding: 0; }
.hero p { font-size: 1.08rem; opacity: 0.92; max-width: 820px; margin: 0 0 1.2rem 0; }
.tag { display: inline-block; background: rgba(255,255,255,0.15); border: 1px solid rgba(255,255,255,0.25);
       border-radius: 999px; padding: 0.25rem 0.8rem; margin: 0 0.35rem 0.35rem 0; font-size: 0.82rem; font-weight: 500; }
.tag.step { background: rgba(255,255,255,0.92); border-color: transparent; color: #0e3d7e; font-weight: 600; }
.tag-row { margin-top: 0.8rem; }
.tag-label { display: block; margin-bottom: 0.4rem; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
             text-transform: uppercase; opacity: 0.75; }

.kpi-grid { display: grid; gap: 0.9rem; margin-bottom: 1.4rem; }
.kpi-card { background: white; border: 1px solid rgba(11,11,11,0.08); border-radius: 14px; padding: 1rem 1.15rem;
            box-shadow: 0 1px 2px rgba(16,24,40,0.04); }
.kpi-card .label { color: #666666; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-card .value { color: #191919; font-size: 1.75rem; font-weight: 800; margin-top: 0.25rem; line-height: 1.2; }
.kpi-card .note { color: #666666; font-size: 0.82rem; margin-top: 0.2rem; }
.kpi-card.accent { border-top: 4px solid #257de0; }
.kpi-card.highlight { border-top: 4px solid #f47230; }
@media (max-width: 900px) { .kpi-grid { grid-template-columns: repeat(2, 1fr) !important; } }

.finding { background: #f1f7fe; border-left: 4px solid #257de0; border-radius: 10px; padding: 0.9rem 1.1rem;
           margin: 0.4rem 0 1rem 0; color: #191919; font-size: 0.95rem; line-height: 1.55; }
.finding b.title { color: #1757ac; display: block; margin-bottom: 0.2rem; font-size: 0.78rem;
                   text-transform: uppercase; letter-spacing: 0.06em; }
.finding.warn { background: #fff4ee; border-left-color: #f47230; }
.finding.warn b.title { color: #b8501c; }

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
[data-testid="stSidebar"] { border-right: 1px solid rgba(11,11,11,0.06); }
.sidebar-brand { font-weight: 800; font-size: 1.15rem; color: #191919; }
.sidebar-brand span { color: #257de0; }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# 2. DATA (same steps as 2_EDA.ipynb)
# =====================================================================
@st.cache_resource(show_spinner='Loading the data...')
def load_data():
    """Read the cleaned files once and prepare the delivered orders."""
    customers = pd.read_parquet(DATA_FOLDER / 'olist_customers_dataset.parquet')
    orders = pd.read_parquet(DATA_FOLDER / 'olist_orders_dataset.parquet')
    order_items = pd.read_parquet(DATA_FOLDER / 'olist_order_items_dataset.parquet')
    payments = pd.read_parquet(DATA_FOLDER / 'olist_order_payments_dataset.parquet')
    reviews = pd.read_parquet(DATA_FOLDER / 'olist_order_reviews_dataset.parquet')
    products = pd.read_parquet(DATA_FOLDER / 'olist_products_dataset.parquet')
    translation = pd.read_parquet(DATA_FOLDER / 'product_category_name_translation.parquet')

    # Delivered orders + the real customer (customer_unique_id), state and city
    delivered = orders[orders['order_status'] == 'delivered'].copy()
    delivered = delivered.merge(customers[['customer_id', 'customer_unique_id', 'customer_state', 'customer_city']],
                                on='customer_id', how='left')
    delivered['purchase_month'] = delivered['order_purchase_timestamp'].dt.to_period('M').dt.to_timestamp()

    # Revenue of each order = sum of the item prices
    order_revenue = order_items.groupby('order_id')['price'].sum().reset_index(name='revenue')
    delivered = delivered.merge(order_revenue, on='order_id', how='left')

    # Delivery days, and late = delivered after the estimated date (compared by date only)
    # (1 = late, 0 = on time, empty = no delivery date, so we don't know)
    delivered['delivery_days'] = (delivered['order_delivered_customer_date']
                                  - delivered['order_purchase_timestamp']).dt.days
    is_late = (delivered['order_delivered_customer_date'].dt.normalize()
               > delivered['order_estimated_delivery_date']).astype(float)
    delivered['is_late'] = is_late.where(delivered['order_delivered_customer_date'].notna())

    # One review per delivered order
    reviews_clean = reviews[reviews['order_id'].isin(delivered['order_id'])].drop_duplicates('order_id')
    delivered = delivered.merge(reviews_clean[['order_id', 'review_score']], on='order_id', how='left')

    # Payments of delivered orders, without the 'not_defined' payments
    payments_clean = payments[payments['order_id'].isin(delivered['order_id'])]
    payments_clean = payments_clean[payments_clean['payment_type'] != 'not_defined']

    # Items of delivered orders with the English category name
    items = order_items[order_items['order_id'].isin(delivered['order_id'])]
    items = (items.merge(products[['product_id', 'product_category_name']], on='product_id', how='left')
                  .merge(translation, on='product_category_name', how='left'))
    items['category'] = items['product_category_name_english'].fillna(items['product_category_name']).fillna('unknown')

    return {'customers': customers, 'orders': orders, 'delivered': delivered,
            'payments': payments_clean, 'items': items}


@st.cache_data
def dataset_tables():
    """Rows and columns of each cleaned table."""
    rows = []
    for file in sorted(DATA_FOLDER.glob('*.parquet')):
        table = pd.read_parquet(file)
        name = file.stem.replace('olist_', '').replace('_dataset', '')
        rows.append({'table': name, 'rows': len(table), 'columns': table.shape[1]})
    return pd.DataFrame(rows)


@st.cache_data
def customer_behavior():
    """One row per customer: total spending, number of orders, repeat or one-time."""
    delivered = load_data()['delivered']
    first_purchase = delivered.groupby('customer_unique_id')['order_purchase_timestamp'].transform('min')
    days_since_first = (delivered['order_purchase_timestamp'] - first_purchase).dt.days
    behavior = (delivered.assign(days_since_first=days_since_first)
                .groupby('customer_unique_id')
                .agg(total_spending=('revenue', 'sum'), total_orders=('order_id', 'nunique'),
                     max_days_since_first=('days_since_first', 'max'),
                     # orders less than 1 day apart count as one purchase (one purchase split into two orders)
                     total_purchases=('days_since_first', 'nunique'))
                .reset_index())
    # repeat customer = has an order 1 day or more after the first one (same rule as 2_EDA)
    behavior['customer_type'] = 'One-Time Customer'
    behavior.loc[behavior['max_days_since_first'] >= 1, 'customer_type'] = 'Repeat Customer'
    behavior['spending_per_order'] = behavior['total_spending'] / behavior['total_orders']
    return behavior


@st.cache_data
def first_orders():
    """First order of each customer + did they buy again 1 to 90 days later (repeat_90d)."""
    data = load_data()
    delivered = data['delivered'].sort_values(['customer_unique_id', 'order_purchase_timestamp']).copy()
    delivered['order_number'] = delivered.groupby('customer_unique_id').cumcount() + 1

    first = delivered[delivered['order_number'] == 1].copy()
    second = delivered[delivered['order_number'] == 2][['customer_unique_id', 'order_purchase_timestamp']]
    second = second.rename(columns={'order_purchase_timestamp': 'second_purchase'})
    first = first.merge(second, on='customer_unique_id', how='left')

    days_to_second = (first['second_purchase'] - first['order_purchase_timestamp']).dt.days
    first['repeat_90d'] = ((days_to_second >= 1) & (days_to_second <= 90)).astype(int)

    # customers from the last 90 days did not have 90 days to come back yet
    cutoff_date = delivered['order_purchase_timestamp'].max() - pd.Timedelta(days=90)
    first = first[first['order_purchase_timestamp'] <= cutoff_date]

    payments = data['payments']
    first_payment = payments[payments['payment_sequential'] == 1][['order_id', 'payment_type']]
    return first.merge(first_payment, on='order_id', how='left')


@st.cache_data
def kpis():
    """The headline numbers of the project."""
    data = load_data()
    delivered = data['delivered']
    behavior = customer_behavior()
    return {
        'orders': len(data['orders']),
        'delivered_orders': len(delivered),
        'customers': data['customers']['customer_unique_id'].nunique(),
        'revenue': delivered['revenue'].sum(),
        'categories': data['items']['category'].nunique(),
        'avg_review': delivered['review_score'].mean(),
        'avg_delivery_days': delivered['delivery_days'].mean(),
        'late_pct': delivered['is_late'].mean() * 100,
        'repeat_pct': (behavior['customer_type'] == 'Repeat Customer').mean() * 100,
        'median_spending': behavior['total_spending'].median(),
        'repeat_90d_pct': first_orders()['repeat_90d'].mean() * 100,
        'first_date': data['orders']['order_purchase_timestamp'].min(),
        'last_date': data['orders']['order_purchase_timestamp'].max(),
    }


@st.cache_data
def order_status():
    status = load_data()['orders']['order_status'].value_counts().reset_index()
    status.columns = ['order_status', 'orders']
    status['percentage'] = status['orders'] / status['orders'].sum() * 100
    return status


@st.cache_data
def monthly_sales():
    """Orders and revenue per month and state (complete months only)."""
    delivered = load_data()['delivered']
    monthly = (delivered.groupby(['purchase_month', 'customer_state'])
               .agg(orders=('order_id', 'nunique'), revenue=('revenue', 'sum')).reset_index())
    return monthly[(monthly['purchase_month'] >= FIRST_MONTH) & (monthly['purchase_month'] <= LAST_MONTH)]


@st.cache_data
def states():
    """One row per state: customers, orders, revenue, delivery, reviews and the position on the map."""
    data = load_data()
    customers = data['customers'].groupby('customer_state')['customer_unique_id'].nunique().reset_index(name='customers')
    orders = (data['delivered'].groupby('customer_state')
              .agg(orders=('order_id', 'nunique'), revenue=('revenue', 'sum'),
                   avg_delivery_days=('delivery_days', 'mean'), late_pct=('is_late', 'mean'),
                   avg_review=('review_score', 'mean'))
              .reset_index())
    orders['late_pct'] = orders['late_pct'] * 100

    # Center of each state on the map = median position of its ZIP codes (only points inside Brazil's box)
    geo = pd.read_parquet(DATA_FOLDER / 'olist_geolocation_dataset.parquet')
    geo = geo[geo['geolocation_lat'].between(-34, 6) & geo['geolocation_lng'].between(-74, -34)]
    centers = geo.groupby('geolocation_state')[['geolocation_lat', 'geolocation_lng']].median().reset_index()
    centers.columns = ['customer_state', 'lat', 'lng']

    table = customers.merge(orders, on='customer_state', how='left').merge(centers, on='customer_state', how='left')
    table['customers_pct'] = table['customers'] / table['customers'].sum() * 100
    return table.sort_values('customers', ascending=False)


@st.cache_data
def cities():
    """Top 20 cities by number of customers."""
    return (load_data()['customers'].groupby(['customer_city', 'customer_state'])['customer_unique_id']
            .nunique().reset_index(name='customers').sort_values('customers', ascending=False).head(20))


@st.cache_data
def customer_types():
    """Compare repeat and one-time customers."""
    table = (customer_behavior().groupby('customer_type')
             .agg(customers=('total_orders', 'count'), median_spending=('total_spending', 'median'),
                  median_spending_per_order=('spending_per_order', 'median'), avg_orders=('total_orders', 'mean'))
             .reset_index())
    table['percentage'] = table['customers'] / table['customers'].sum() * 100
    return table


@st.cache_data
def purchase_gaps():
    """Days between two orders of the same customer."""
    delivered = load_data()['delivered'].sort_values(['customer_unique_id', 'order_purchase_timestamp'])
    gaps = delivered.groupby('customer_unique_id')['order_purchase_timestamp'].diff().dt.days
    return gaps.dropna().astype(int).reset_index(drop=True).to_frame('days_between_purchases')


@st.cache_data
def categories():
    data = load_data()
    items = data['items'].merge(data['delivered'][['order_id', 'review_score']], on='order_id', how='left')
    table = (items.groupby('category')
             .agg(orders=('order_id', 'nunique'), items_sold=('order_id', 'count'), revenue=('price', 'sum'),
                  avg_price=('price', 'mean'), avg_review=('review_score', 'mean'))
             .reset_index())
    table['name'] = table['category'].str.replace('_', ' ').str.capitalize()
    return table.sort_values('revenue', ascending=False).reset_index(drop=True)


@st.cache_data
def delivery_days():
    """Number of orders for each delivery time (days), on time and late."""
    delivered = load_data()['delivered'].dropna(subset=['delivery_days', 'is_late'])
    delivered = delivered.assign(status=delivered['is_late'].map({1: 'Late', 0: 'On time'}))
    return delivered.groupby(['delivery_days', 'status'])['order_id'].count().reset_index(name='orders')


@st.cache_data
def reviews_by_delivery():
    """Number of reviews for each score, on time and late."""
    delivered = load_data()['delivered'].dropna(subset=['review_score', 'is_late'])
    delivered = delivered.assign(status=delivered['is_late'].map({1: 'Late', 0: 'On time'}))
    table = delivered.groupby(['status', 'review_score'])['order_id'].count().reset_index(name='orders')
    table['review_score'] = table['review_score'].astype(int)
    return table


@st.cache_data
def review_by_delivery_days():
    """Average review for each delivery time (days), up to 60 days."""
    delivered = load_data()['delivered'].dropna(subset=['review_score', 'delivery_days'])
    table = delivered.groupby('delivery_days')['review_score'].agg(avg_review='mean', orders='count').reset_index()
    return table[table['delivery_days'] <= 60]


@st.cache_data
def payment_types():
    payments = load_data()['payments']
    table = (payments.groupby('payment_type')
             .agg(payments=('order_id', 'count'), total_value=('payment_value', 'sum'),
                  avg_value=('payment_value', 'mean'), avg_installments=('payment_installments', 'mean'))
             .reset_index())
    table['share'] = table['payments'] / table['payments'].sum() * 100
    table['name'] = table['payment_type'].str.replace('_', ' ').str.title()
    return table.sort_values('payments', ascending=False)


@st.cache_data
def installments():
    payments = load_data()['payments'].dropna(subset=['payment_installments'])
    table = payments.groupby(['payment_installments', 'payment_type'])['order_id'].count().reset_index(name='payments')
    table['payment_installments'] = table['payment_installments'].astype(int)
    return table


@st.cache_data
def repeat_rates():
    """Repeat rate (% who came back within 90 days) for each group of each first-order feature."""
    first = first_orders().copy()
    first['review_score'] = first['review_score'].astype('Int64')
    first['is_late'] = first['is_late'].map({1: 'Late', 0: 'On time'})
    first['delivery_group'] = pd.cut(first['delivery_days'], bins=[-1, 7, 14, 21, 1000],
                                     labels=['0-7 days', '8-14 days', '15-21 days', '22+ days'])
    first['spending_group'] = pd.cut(first['revenue'], bins=[0, 50, 100, 200, 100000],
                                     labels=['R$ 0-50', 'R$ 50-100', 'R$ 100-200', 'R$ 200+'])
    features = {'review_score': 'Review score', 'is_late': 'Late delivery', 'delivery_group': 'Delivery time',
                'payment_type': 'Payment type', 'spending_group': 'Order value'}
    tables = []
    for column, name in features.items():
        table = (first.groupby(column, observed=True)['repeat_90d']
                 .agg(customers='count', came_back='sum', repeat_rate='mean')
                 .reset_index().rename(columns={column: 'group'}))
        table['group'] = table['group'].astype(str)
        table['feature'] = name
        table['repeat_rate'] = table['repeat_rate'] * 100
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


@st.cache_data
def repeat_timeline():
    """Customers and repeat rate for each month of the first order."""
    table = first_orders().groupby('purchase_month')['repeat_90d'].agg(customers='count', repeat_rate='mean').reset_index()
    table['repeat_rate'] = table['repeat_rate'] * 100
    return table[table['purchase_month'] >= FIRST_MONTH]


# =====================================================================
# 3. MODELS (results and saved pipelines of 3_Modelling.ipynb)
# =====================================================================
MODEL_FILES = {
    'XGBoost': 'xgb_pipeline.pkl',
    'Random Forest': 'rf_pipeline.pkl',
    'Logistic Regression': 'lr_pipeline.pkl',
    'Decision Tree': 'tree_pipeline.pkl',
    'SVC': 'svc_pipeline.pkl',
}
BEST_MODEL = 'XGBoost'
TEST_CUSTOMERS = 15064   # the newest 20% of customers
TEST_CAME_BACK = 208     # 1.38% of them came back within 90 days


@st.cache_data
def model_results():
    """Results on the test data, copied from 3_Modelling.ipynb (Steps 5-10)."""
    # confusion matrix of each model: true negatives, false positives, false negatives, true positives
    confusion = {
        'Logistic Regression': (6629, 8227, 82, 126),
        'Decision Tree': (6945, 7911, 90, 118),
        'Random Forest': (10025, 4831, 133, 75),
        'XGBoost': (8099, 6757, 95, 113),
        'SVC': (5952, 8904, 68, 140),
    }
    best_parameters = {
        'Logistic Regression': 'C = 0.1',
        'Decision Tree': 'max_depth = 12, min_samples_leaf = 10',
        'Random Forest': 'n_estimators = 100, max_depth = 5, min_samples_leaf = 1',
        'XGBoost': 'n_estimators = 100, max_depth = 3, learning_rate = 0.05',
        'SVC': 'C = 0.1 (kernel = rbf)',
    }
    rows = []
    for model, (tn, fp, fn, tp) in confusion.items():
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        rows.append({
            'model': model, 'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / (precision + recall),
            'true_negative': tn, 'false_positive': fp, 'false_negative': fn, 'true_positive': tp,
            'flagged_pct': (tp + fp) / TEST_CUSTOMERS * 100,
            # precision compared to choosing customers at random (1.38%)
            'better_than_random_pct': (precision / (TEST_CAME_BACK / TEST_CUSTOMERS) - 1) * 100,
            'best_parameters': best_parameters[model],
        })
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner='Loading the models...')
def load_models():
    """Load the saved pipelines (only the files that exist), the train median and the feature list."""
    models = {}
    for name, file in MODEL_FILES.items():
        if (MODELS_FOLDER / file).exists():
            models[name] = joblib.load(MODELS_FOLDER / file)
    saved_median = joblib.load(MODELS_FOLDER / 'train_median.pkl')
    saved_features = joblib.load(MODELS_FOLDER / 'model1_features.pkl')
    return models, saved_median, saved_features


def prepare_customer(customer):
    """Turn the customer's first order (a dict) into the same columns as the train data."""
    _, saved_median, saved_features = load_models()
    table = pd.DataFrame([customer])
    table = pd.get_dummies(table, columns=['payment_type'], dtype=int)      # 1) one-hot encoding
    table = table.reindex(columns=saved_features, fill_value=0)             # 2) same columns as the train data
    return table.fillna(saved_median)                                       # 3) fill missing values


def predict_all(customer):
    """Prediction of every available model for one customer."""
    models = load_models()[0]
    table = prepare_customer(customer)
    rows = []
    for name, model in models.items():
        prediction = int(model.predict(table)[0])
        # SVC was trained without probabilities, so it only gives yes / no
        score = float(model.predict_proba(table)[0][1]) if hasattr(model, 'predict_proba') else None
        rows.append({'model': name, 'prediction': prediction, 'score': score})
    return pd.DataFrame(rows)


# =====================================================================
# 4. SMALL BUILDING BLOCKS
# =====================================================================
def page_header(eyebrow, title, subtitle):
    st.markdown(f'<div class="page-header"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1>'
                f'<p>{subtitle}</p></div>', unsafe_allow_html=True)


def kpi_cards(cards, style='accent'):
    """cards = list of (label, value, note). Draws one row of KPI cards."""
    html = ''.join(f'<div class="kpi-card {style}"><div class="label">{label}</div><div class="value">{value}</div>'
                   f'<div class="note">{note}</div></div>' for label, value, note in cards)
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


# =====================================================================
# 5. THE PAGES
# =====================================================================
def page_overview():
    k = kpis()

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">Data Science Graduation Project</div>
        <h1>Olist E-Commerce: Customer Behavior<br>& Repeat Purchase Prediction</h1>
        <p>An end-to-end project on about 100,000 orders from Olist, the largest marketplace in Brazil.
           We clean the data, explore how customers buy, and build machine learning models that predict
           which first-time customers will come back.</p>
        <div class="tag-row"><span class="tag-label">Tools & libraries</span>
            <span class="tag">SQL (SQLite)</span><span class="tag">Python</span><span class="tag">Pandas</span>
            <span class="tag">NumPy</span><span class="tag">Matplotlib</span><span class="tag">Seaborn</span>
            <span class="tag">Scikit-learn</span><span class="tag">XGBoost</span><span class="tag">Joblib</span>
            <span class="tag">Plotly</span><span class="tag">Streamlit</span></div>
        <div class="tag-row"><span class="tag-label">What we did</span>
            <span class="tag step">Data Cleaning</span><span class="tag step">SQL Analysis</span>
            <span class="tag step">EDA</span><span class="tag step">Data Visualization</span>
            <span class="tag step">Feature Engineering</span><span class="tag step">Machine Learning Modelling</span>
            <span class="tag step">Model Evaluation</span><span class="tag step">Interactive Dashboard</span>
            <span class="tag step">Deployment</span></div>
    </div>""", unsafe_allow_html=True)

    kpi_cards([
        ('Orders', number(k['orders']), f"{k['first_date']:%b %Y} to {k['last_date']:%b %Y}"),
        ('Unique customers', number(k['customers']), 'by customer_unique_id'),
        ('Revenue', money(k['revenue']), 'item prices, delivered orders'),
        ('Product categories', number(k['categories']), 'sold in delivered orders'),
        ('Average review', f"{k['avg_review']:.2f} ★", 'out of 5'),
    ])
    kpi_cards([
        ('Delivered orders', f"{k['delivered_orders'] / k['orders'] * 100:.0f}%", 'of all orders'),
        ('Average delivery time', f"{k['avg_delivery_days']:.0f} days", 'from purchase to delivery'),
        ('Late deliveries', f"{k['late_pct']:.1f}%", 'after the estimated date'),
        ('Repeat customers', f"{k['repeat_pct']:.1f}%", 'ordered again 1+ days later'),
        ('Back within 90 days', f"{k['repeat_90d_pct']:.2f}%", 'the target of our models'),
    ], style='highlight')

    left, right = st.columns([3, 2], gap='large')
    with left:
        section('The business problem')
        st.markdown(f"""
Olist connects small shops with customers all over Brazil. Getting a new customer is expensive,
so the business wants customers to **come back**. But in this data, almost everyone buys **only once**:
only **{k['repeat_pct']:.1f}%** of customers ever placed another order.

**Our question:** right after a customer's first order is **delivered and reviewed**, can we predict
whether they will buy again **within the next 90 days**?

If we can, the marketing team can focus coupons and follow-up messages on the customers who are most
likely to return, instead of sending them to everyone.
""")
    with right:
        section('What the prediction uses')
        st.markdown("""
Only information about the **first order**, known at the moment of the prediction:

- 💰 Order value, shipping cost and number of items
- 💳 Payment type and number of installments
- 🚚 Delivery time and whether the order was late
- ⭐ The customer's review score
""")
        finding('The target is very imbalanced: about 99 out of 100 customers do not come back within 90 days. '
                'This makes the prediction hard, and accuracy alone is misleading.', title='Challenge', warn=True)

    section('Project workflow', 'Three notebooks, then this dashboard.')
    steps = [
        ('1', 'Data Cleaning', 'Checked 9 tables: data types, duplicates, missing values, invalid dates and '
         'outliers. Documented every decision.', '1_data_cleaning.ipynb'),
        ('2', 'Exploratory Analysis', 'Sales, customers, products, delivery, reviews and payments, and how '
         'first-order features relate to repeat purchases.', '2_EDA.ipynb'),
        ('3', 'Modelling', 'Predict repeat purchase within 90 days with five models, a time-based split '
         'and class weights for the imbalance.', '3_Modelling.ipynb'),
        ('4', 'Dashboard', 'This Streamlit app shows the analysis and the model results with interactive '
         'Plotly charts, and predicts new customers.', 'streamlit_app.py'),
    ]
    for column, (num, title, text, file) in zip(st.columns(4), steps):
        column.markdown(f'<div class="step-card"><div class="num">{num}</div><h4>{title}</h4><p>{text}</p>'
                        f'<span class="file">{file}</span></div>', unsafe_allow_html=True)

    section('The data', 'Olist Brazilian E-Commerce Public Dataset (Kaggle): 9 tables linked by IDs.')
    tab_tables, tab_erd, tab_cleaning = st.tabs(['Tables', 'How the tables connect', 'Cleaning decisions'])
    with tab_tables:
        tables = dataset_tables().sort_values('rows')
        fig = px.bar(tables, x='rows', y='table', orientation='h', text='rows',
                     hover_data={'columns': True, 'rows': ':,'}, color_discrete_sequence=[BLUE])
        fig.update_traces(texttemplate='%{text:,}', textposition='outside', cliponaxis=False)
        fig.update_layout(title='Number of rows in each cleaned table (hover for the number of columns)',
                          xaxis_title='', yaxis_title='', xaxis_type='log', xaxis_showticklabels=False,
                          xaxis_range=[1, 6.6])   # log scale: from 10 to 10^6.6 rows (room for the numbers)
        show_chart(fig, height=380)
        st.caption('The axis uses a log scale, so the small tables are still visible next to geolocation (738K rows).')
    with tab_erd:
        # the diagram is in "images" on GitHub and in "Docs" on the local computer
        for erd in [PROJECT_FOLDER / 'images' / 'olist_erd.png', PROJECT_FOLDER / 'Docs' / 'olist_erd.png']:
            if erd.exists():
                st.image(str(erd), width='stretch')
                break
        st.caption('Use customer_unique_id for the real customer: customer_id is new for every order.')
    with tab_cleaning:
        st.markdown("""
| Problem found | What we did |
|---|---|
| 261,831 exact duplicate rows in geolocation | Removed |
| Carrier date before the purchase date, or customer delivery before the carrier date | Carrier date set to empty (NaT); orders kept |
| Missing dates (orders not delivered yet, canceled...) | Kept as empty, not filled |
| 775 orders without items, 1 delivered order without payment | Kept, but left out of the purchase analysis |
| Review comment title and message mostly empty | Columns dropped |
| Zero installments and zero product weight | Set to empty (NaN) |
| Outliers in price, freight and payment value | Kept: they are real transactions (expensive products, free shipping, vouchers) |
| customer_id is different for every order | All customer analysis uses customer_unique_id |
""")

    section('Key findings at a glance')
    kpi_cards([
        ('Customers buy once', f"{100 - k['repeat_pct']:.1f}%", 'of customers never came back'),
        ('Peak month', 'Nov 2017', 'Black Friday, about 7,300 orders'),
        ('Late delivery hurts', '−2 ★', 'average review 4.29 → 2.27'),
        ('São Paulo', '42%', 'of all customers live in SP'),
        ('Best model', 'XGBoost', 'its top 10% customers come back 1.7x more often'),
    ])

    section('Explore the dashboard')
    links = st.columns(3)
    for i, (page, label) in enumerate([
        (PAGES['sales'], 'Sales & Orders: growth and seasonality'),
        (PAGES['customers'], 'Customers: where they live and how they buy'),
        (PAGES['products'], 'Products: top categories by orders and revenue'),
        (PAGES['delivery'], 'Delivery & Reviews: the cost of being late'),
        (PAGES['payments'], 'Payments: methods and installments'),
        (PAGES['repeat'], 'Repeat Purchase: who comes back?'),
        (PAGES['models'], 'Model Results: 5 models compared'),
        (PAGES['predict'], 'Predict a Customer: try the models'),
    ]):
        links[i // 3].page_link(page, label=label)


def page_sales():
    page_header('Exploratory Data Analysis', 'Sales & Orders',
                'How many orders and how much revenue Olist made each month, and what happened to the orders. '
                'Delivered orders only, complete months from January 2017 to August 2018.')
    monthly = monthly_sales()
    status = order_status()

    # Filters (one row above the charts)
    months = sorted(monthly['purchase_month'].drop_duplicates())
    filter1, filter2, filter3 = st.columns([2, 3, 2])
    chosen_states = filter1.multiselect('States', sorted(monthly['customer_state'].unique()), placeholder='All states')
    start, end = filter2.select_slider('Months', options=months, value=(months[0], months[-1]),
                                       format_func=lambda m: pd.Timestamp(m).strftime('%b %Y'))
    metric = filter3.radio('Show', ['Orders', 'Revenue', 'Average order value'], horizontal=True)

    filtered = monthly[(monthly['purchase_month'] >= start) & (monthly['purchase_month'] <= end)]
    if chosen_states:
        filtered = filtered[filtered['customer_state'].isin(chosen_states)]
    per_month = filtered.groupby('purchase_month')[['orders', 'revenue']].sum().reset_index()
    per_month['Average order value'] = per_month['revenue'] / per_month['orders']
    per_month = per_month.rename(columns={'orders': 'Orders', 'revenue': 'Revenue'})

    peak = per_month.loc[per_month['Orders'].idxmax()]
    kpi_cards([
        ('Delivered orders', number(per_month['Orders'].sum()), 'in the chosen months'),
        ('Revenue', money(per_month['Revenue'].sum()), 'sum of item prices'),
        ('Average order value', f"R$ {per_month['Revenue'].sum() / per_month['Orders'].sum():.0f}", 'revenue / orders'),
        ('Busiest month', peak['purchase_month'].strftime('%b %Y'), f"{number(peak['Orders'])} orders"),
    ])

    with st.container(border=True):
        is_money = metric != 'Orders'
        fig = px.area(per_month, x='purchase_month', y=metric, markers=True, color_discrete_sequence=[BLUE])
        fig.update_traces(line_width=2, marker_size=7, fillcolor='rgba(37,125,224,0.12)',
                          hovertemplate='%{x|%B %Y}<br>' + metric + ': '
                                        + ('R$ %{y:,.0f}' if is_money else '%{y:,}') + '<extra></extra>')
        where = ', '.join(chosen_states) if chosen_states else 'all states'
        fig.update_layout(title=f'Monthly {metric.lower()} ({where})', xaxis_title='', yaxis_title='',
                          hovermode='x unified', yaxis_tickprefix='R$ ' if is_money else '')
        # mark Black Friday (November 2017) if it is in the chosen months
        black_friday = pd.Timestamp('2017-11-01')
        y = per_month.loc[per_month['purchase_month'] == black_friday, metric]
        if len(y):
            fig.add_annotation(x=black_friday, y=y.iloc[0], text='Black Friday', showarrow=True, arrowhead=0,
                               ay=-40, font=dict(color='#191919', size=12), arrowcolor=GRAY)
        show_chart(fig, height=430)

    finding('Orders grew steadily through 2017 and jumped to a peak in <b>November 2017</b> (Black Friday). '
            'In 2018 they stayed flat at about 6,000 to 7,000 orders per month. Revenue follows the same trend. '
            'Months before 2017 and after August 2018 are incomplete, so they are not shown.')

    left, right = st.columns([3, 2], gap='medium')
    with left:
        with st.container(border=True):
            top_states = monthly.groupby('customer_state')['orders'].sum().sort_values(ascending=False).index.tolist()
            compare = st.multiselect('Compare states', top_states, default=top_states[:3], max_selections=5)
            by_state = monthly[monthly['customer_state'].isin(compare)
                               & (monthly['purchase_month'] >= start) & (monthly['purchase_month'] <= end)]
            fig = px.line(by_state, x='purchase_month', y='orders', color='customer_state', markers=True,
                          category_orders={'customer_state': compare})
            fig.update_traces(line_width=2, marker_size=6,
                              hovertemplate='%{x|%b %Y}: %{y:,} orders<extra>%{fullData.name}</extra>')
            fig.update_layout(title='Monthly orders by state', xaxis_title='', yaxis_title='Orders',
                              hovermode='x unified')
            show_chart(fig, height=380)
    with right:
        with st.container(border=True):
            delivered_pct = status.loc[status['order_status'] == 'delivered', 'percentage'].iloc[0]
            others = status[status['order_status'] != 'delivered'].sort_values('orders')
            fig = px.bar(others, x='orders', y='order_status', orientation='h', text='orders',
                         custom_data=['percentage'], color_discrete_sequence=[ORANGE])
            fig.update_traces(texttemplate='%{text:,}', textposition='outside', cliponaxis=False,
                              hovertemplate='%{y}: %{x:,} orders (%{customdata[0]:.2f}%)<extra></extra>')
            fig.update_layout(title='Orders that were not delivered', xaxis_title='Orders', yaxis_title='')
            room_for_labels(fig, others['orders'].max())
            show_chart(fig, height=425)
            st.caption(f'{delivered_pct:.0f}% of all orders were delivered, so they are not in this chart.')

    finding('About 97% of all orders were delivered. Shipped, canceled, unavailable and the other statuses are '
            'each around 1% or less, so they do not change the overall picture.')


def page_customers():
    page_header('Exploratory Data Analysis', 'Customers',
                'Where the customers live, how often they buy and how much they spend. '
                'A customer is a customer_unique_id (the real person), not a customer_id.')
    k = kpis()
    state_table = states().copy()
    types = customer_types().set_index('customer_type')
    behavior = customer_behavior()
    gaps = purchase_gaps()

    repeat, one_time = types.loc['Repeat Customer'], types.loc['One-Time Customer']
    kpi_cards([
        ('Unique customers', number(k['customers']), 'all orders'),
        ('Top state', 'SP', f"São Paulo, {state_table.iloc[0]['customers_pct']:.0f}% of customers"),
        ('One-time customers', f"{one_time['percentage']:.1f}%", f"{number(one_time['customers'])} customers"),
        ('Repeat customers', f"{repeat['percentage']:.1f}%", f"{number(repeat['customers'])} customers"),
        ('Median spending', f"R$ {k['median_spending']:.0f}", 'per customer, all orders'),
    ])

    # 1. Where are the customers?
    section('Where are the customers?', 'Choose what to compare between the 27 states.')
    metrics = {
        'Customers': ('customers', '{:,.0f}'),
        'Revenue (R$)': ('revenue', 'R$ {:,.0f}'),
        'Average delivery time (days)': ('avg_delivery_days', '{:.1f} days'),
        'Late deliveries (%)': ('late_pct', '{:.1f}%'),
        'Average review score': ('avg_review', '{:.2f} ★'),
    }
    metric = st.radio('Compare states by', list(metrics.keys()), horizontal=True, label_visibility='collapsed')
    column, label_format = metrics[metric]
    state_table['label'] = state_table[column].map(label_format.format)

    left, right = st.columns([3, 2], gap='medium')
    with left:
        with st.container(border=True):
            fig = px.scatter_geo(state_table, lat='lat', lon='lng', size='customers', color=column,
                                 text='customer_state', color_continuous_scale=BLUE_SCALE, size_max=55,
                                 custom_data=['customer_state', 'label', 'customers'])
            fig.update_traces(textposition='middle center', textfont=dict(size=9, color='#191919'),
                              marker=dict(line=dict(width=1, color='white'), opacity=0.9),
                              hovertemplate='<b>%{customdata[0]}</b><br>' + metric + ': %{customdata[1]}'
                                            '<br>Customers: %{customdata[2]:,}<extra></extra>')
            # show only the box around Brazil
            fig.update_geos(scope='south america', lataxis_range=[-35, 6], lonaxis_range=[-75, -33],
                            showcountries=True, countrycolor='#c2c2c2', landcolor='#f4f6f9', showocean=True,
                            oceancolor='#ffffff', showframe=False, showcoastlines=True, coastlinecolor='#c2c2c2')
            fig.update_layout(title=f'{metric} by state (bubble size = customers)', margin=dict(t=50, b=0, l=0, r=0),
                              coloraxis_colorbar=dict(title='', thickness=12))
            show_chart(fig, height=520)
    with right:
        with st.container(border=True):
            top = state_table.sort_values(column, ascending=False).head(12).iloc[::-1]
            fig = px.bar(top, x=column, y='customer_state', orientation='h', text='label',
                         color_discrete_sequence=[BLUE])
            fig.update_traces(textposition='outside', cliponaxis=False, hovertemplate='%{y}: %{text}<extra></extra>')
            fig.update_layout(title=f'Top 12 states: {metric.lower()}', xaxis_title='', yaxis_title='',
                              xaxis_showticklabels=False)
            room_for_labels(fig, top[column].max())
            show_chart(fig, height=520)

    finding('São Paulo (SP) has about 42% of all customers, followed by Rio de Janeiro (about 13%) and Minas Gerais '
            '(about 12%). Every other state is below 6%. Try <b>Average delivery time</b> or <b>Late deliveries</b>: '
            'states far from São Paulo, in the north and northeast, wait much longer for their orders.')

    with st.expander('Top cities by number of customers'):
        n_cities = st.slider('Number of cities', 5, 20, 10)
        top_cities = cities().head(n_cities).iloc[::-1].copy()
        top_cities['city'] = top_cities['customer_city'].str.title() + ' (' + top_cities['customer_state'] + ')'
        fig = px.bar(top_cities, x='customers', y='city', orientation='h', text='customers',
                     color_discrete_sequence=[BLUE])
        fig.update_traces(texttemplate='%{text:,}', textposition='outside', cliponaxis=False,
                          hovertemplate='%{y}: %{x:,} customers<extra></extra>')
        fig.update_layout(xaxis_title='Customers', yaxis_title='', margin=dict(t=20))
        room_for_labels(fig, top_cities['customers'].max())
        show_chart(fig, height=120 + 28 * n_cities)

    # 2. How often do customers buy?
    section('How often do customers buy?',
            'A repeat customer has an order 1 day or more after the first one '
            '(orders on the same day are one purchase split in two).')
    left, right = st.columns(2, gap='medium')
    with left:
        with st.container(border=True):
            log_scale = st.toggle('Log scale', value=True, help='Makes the small groups (2+ orders) visible.')
            purchases_per_customer = behavior['total_purchases'].value_counts().sort_index().reset_index()
            purchases_per_customer.columns = ['total_purchases', 'customers']
            fig = px.bar(purchases_per_customer, x='total_purchases', y='customers', text='customers',
                         color_discrete_sequence=[BLUE])
            fig.update_traces(texttemplate='%{text:,}', textposition='outside', cliponaxis=False,
                              hovertemplate='%{x} purchases: %{y:,} customers<extra></extra>')
            fig.update_layout(title='Number of purchases per customer', xaxis_title='Purchases',
                              yaxis_title='Customers', xaxis_dtick=1, yaxis_type='log' if log_scale else 'linear')
            show_chart(fig, height=400)
            no_delivery = k['customers'] - len(behavior)
            st.caption(f'Delivered orders only: {len(behavior):,} customers with at least one delivered order. '
                       f'{no_delivery:,} customers had no delivered order and are not shown. '
                       'Orders less than 1 day apart count as one purchase.')
    with right:
        with st.container(border=True):
            compare = types.reset_index().melt(id_vars='customer_type',
                                               value_vars=['median_spending', 'median_spending_per_order'],
                                               var_name='measure', value_name='value')
            compare['measure'] = compare['measure'].map({'median_spending': 'Total spending',
                                                         'median_spending_per_order': 'Spending per order'})
            fig = px.bar(compare, x='measure', y='value', color='customer_type', barmode='group', text='value',
                         color_discrete_map=CUSTOMER_COLORS)
            fig.update_traces(texttemplate='R$ %{text:.0f}', textposition='outside', cliponaxis=False,
                              hovertemplate='%{fullData.name}<br>%{x}: R$ %{y:.0f}<extra></extra>')
            fig.update_layout(title='Median spending: repeat vs. one-time customers', xaxis_title='',
                              yaxis_title='R$', yaxis_range=[0, compare['value'].max() * 1.2])
            show_chart(fig, height=436)

    finding(f"<b>{one_time['percentage']:.1f}%</b> of customers bought only once. Repeat customers spend about "
            "twice as much in total, but only because they place more orders: <b>per order</b> they spend about "
            "the same as one-time customers.")

    # 3. Spending and time between purchases
    left, right = st.columns(2, gap='medium')
    with left:
        with st.container(border=True):
            max_value = st.slider('Show spending up to (R$)', 100, 2000, 600, step=100,
                                  help='A few customers spend more than R$ 13,000. Zoom in on the typical customer.')
            shown = behavior[behavior['total_spending'] < max_value]
            fig = px.histogram(shown, x='total_spending', nbins=60, color_discrete_sequence=[BLUE])
            fig.update_traces(hovertemplate='R$ %{x}: %{y:,} customers<extra></extra>')
            fig.add_vline(x=k['median_spending'], line_dash='dash', line_color='#191919', line_width=1,
                          annotation_text=f"median R$ {k['median_spending']:.0f}", annotation_position='top right')
            fig.update_layout(title='Total spending per customer', xaxis_title='Total spending (R$)',
                              yaxis_title='Customers', xaxis_tickprefix='R$ ', bargap=0.05)
            show_chart(fig, height=400)
            hidden = (behavior['total_spending'] >= max_value).mean() * 100
            st.caption(f'{hidden:.1f}% of customers spent R$ {max_value:,} or more and are not shown.')
    with right:
        with st.container(border=True):
            skip_same_day = st.toggle('Hide same-day orders', value=False,
                                      help='About 30% of second orders are placed on the same day as the first one.')
            shown = gaps[gaps['days_between_purchases'] >= 1] if skip_same_day else gaps
            fig = px.histogram(shown, x='days_between_purchases', nbins=60, color_discrete_sequence=[ORANGE])
            fig.update_traces(hovertemplate='%{x} days: %{y:,} orders<extra></extra>')
            fig.add_vline(x=90, line_dash='dash', line_color='#191919', line_width=1,
                          annotation_text='90 days', annotation_position='top right')
            fig.update_layout(title='Days between two orders of the same customer', xaxis_title='Days',
                              yaxis_title='Orders')
            show_chart(fig, height=400)
            within_90 = (shown['days_between_purchases'] <= 90).mean() * 100
            st.caption(f'{within_90:.0f}% of the orders shown come within 90 days of the previous order.')

    finding('Spending is <b>right-skewed</b>: the median customer spends about R$ 88-90, while a few spend over '
            'R$ 13,000, so the median describes a typical customer better than the mean. '
            'The median gap between two orders is 29 days, and about 56% of real repeats (1+ days) happen within '
            '90 days, which is why the model predicts a return <b>within 90 days</b>.')


def page_products():
    page_header('Exploratory Data Analysis', 'Products',
                'Which product categories sell the most and bring the most revenue (delivered orders only).')
    table = categories()

    top_revenue = table.sort_values('revenue', ascending=False).iloc[0]
    top_orders = table.sort_values('orders', ascending=False).iloc[0]
    kpi_cards([
        ('Categories', number(len(table)), 'with at least one delivered order'),
        ('Items sold', number(table['items_sold'].sum()), 'in delivered orders'),
        ('Most orders', top_orders['name'], f"{number(top_orders['orders'])} orders"),
        ('Most revenue', top_revenue['name'], money(top_revenue['revenue'])),
    ])

    measures = {'Revenue': 'revenue', 'Orders': 'orders', 'Items sold': 'items_sold',
                'Average item price': 'avg_price', 'Average review': 'avg_review'}
    filter1, filter2, filter3 = st.columns([3, 2, 2])
    measure = filter1.radio('Rank categories by', list(measures.keys()), horizontal=True)
    n_top = filter2.slider('Number of categories', 5, 25, 10)
    min_orders = filter3.number_input('Only categories with at least ... orders', 0, 5000, 100, step=50,
                                      help='Small categories can have extreme averages (price, review).')
    column = measures[measure]
    chosen = table[table['orders'] >= min_orders].sort_values(column, ascending=False).head(n_top).iloc[::-1]

    with st.container(border=True):
        fig = px.bar(chosen, x=column, y='name', orientation='h', text=column, color_discrete_sequence=[BLUE],
                     custom_data=['orders', 'revenue', 'avg_price', 'avg_review'])
        text_format = {'revenue': 'R$ %{text:,.0f}', 'avg_price': 'R$ %{text:.0f}', 'avg_review': '%{text:.2f}'}
        fig.update_traces(texttemplate=text_format.get(column, '%{text:,}'), textposition='outside', cliponaxis=False,
                          hovertemplate='<b>%{y}</b><br>Orders: %{customdata[0]:,}<br>Revenue: R$ %{customdata[1]:,.0f}'
                                        '<br>Average price: R$ %{customdata[2]:.0f}<br>Average review: '
                                        '%{customdata[3]:.2f}<extra></extra>')
        fig.update_layout(title=f'Top {n_top} categories by {measure.lower()}', xaxis_title='', yaxis_title='',
                          xaxis_showticklabels=False)
        room_for_labels(fig, chosen[column].max())
        show_chart(fig, height=140 + 30 * n_top)

    finding('By <b>orders</b>, the leaders are bed bath table, health beauty and sports leisure. By <b>revenue</b>, '
            'they are health beauty, watches gifts and bed bath table. Watches gifts is only 7th by orders but '
            '2nd by revenue: it sells fewer, but more expensive, items.')

    left, right = st.columns(2, gap='medium')
    with left:
        with st.container(border=True):
            big = table[table['orders'] >= 200]
            fig = px.scatter(big, x='orders', y='avg_price', size='revenue', size_max=45, hover_name='name',
                             color_discrete_sequence=[BLUE], custom_data=['revenue'])
            fig.update_traces(marker=dict(opacity=0.75, line=dict(width=1, color='white')),
                              hovertemplate='<b>%{hovertext}</b><br>Orders: %{x:,}<br>Average price: R$ %{y:.0f}'
                                            '<br>Revenue: R$ %{customdata[0]:,.0f}<extra></extra>')
            # label the 2 categories from the finding (hover shows the others)
            for _, row in big[big['name'].isin(['Watches gifts', 'Bed bath table'])].iterrows():
                fig.add_annotation(x=row['orders'], y=row['avg_price'], text=row['name'], showarrow=True,
                                   arrowhead=0, ax=0, ay=-40, arrowcolor=GRAY, font=dict(size=11, color='#191919'))
            fig.update_layout(title='Many cheap orders or few expensive ones?', xaxis_title='Orders',
                              yaxis_title='Average item price', yaxis_tickprefix='R$ ')
            show_chart(fig, height=440)
            st.caption('Bubble size = revenue. Only categories with 200+ orders. Hover for the name.')
    with right:
        with st.container(border=True):
            tree = table.nlargest(15, 'revenue')[['name', 'revenue']].reset_index(drop=True)
            tree.loc[len(tree)] = ['Other categories', table['revenue'].sum() - tree['revenue'].sum()]
            tree['share'] = tree['revenue'] / tree['revenue'].sum() * 100
            tree['group'] = 'Top 15'
            tree.loc[tree['name'] == 'Other categories', 'group'] = 'Other'
            fig = px.treemap(tree, path=['name'], values='revenue', color='group',
                             color_discrete_map={'Top 15': BLUE, 'Other': '#c2c2c2'}, custom_data=['share'])
            fig.update_traces(texttemplate='<b>%{label}</b><br>%{customdata[0]:.1f}%', textfont_color='white',
                              hovertemplate='<b>%{label}</b><br>Revenue: R$ %{value:,.0f}<br>%{customdata[0]:.1f}% '
                                            'of all revenue<extra></extra>',
                              marker=dict(line=dict(width=2, color='white')), pathbar_visible=False)
            fig.update_layout(title='Share of revenue: top 15 categories', margin=dict(t=60, b=0, l=0, r=0))
            show_chart(fig, height=440)
            st.caption('Gray = all the other categories together.')

    with st.expander('See the full table'):
        st.dataframe(
            table[['name', 'orders', 'items_sold', 'revenue', 'avg_price', 'avg_review']], hide_index=True,
            width='stretch',
            column_config={
                'name': 'Category',
                'orders': st.column_config.NumberColumn('Orders', format='%d'),
                'items_sold': st.column_config.NumberColumn('Items sold', format='%d'),
                'revenue': st.column_config.ProgressColumn('Revenue (R$)', format='%.0f', min_value=0,
                                                           max_value=float(table['revenue'].max())),
                'avg_price': st.column_config.NumberColumn('Average price (R$)', format='%.0f'),
                'avg_review': st.column_config.NumberColumn('Average review', format='%.2f ★'),
            })


def page_delivery_reviews():
    page_header('Exploratory Data Analysis', 'Delivery & Reviews',
                'How long orders take to arrive, how many arrive late, and how this changes the review score. '
                'Late = delivered after the estimated delivery date.')
    delivery = delivery_days()
    reviews = reviews_by_delivery().copy()
    review_days = review_by_delivery_days()

    total_orders = delivery['orders'].sum()
    late_orders = delivery.loc[delivery['status'] == 'Late', 'orders'].sum()
    avg_days = (delivery['delivery_days'] * delivery['orders']).sum() / total_orders
    cumulative = delivery.groupby('delivery_days')['orders'].sum().cumsum() / total_orders
    median_days = cumulative[cumulative >= 0.5].index[0]
    reviews['score_x_orders'] = reviews['review_score'] * reviews['orders']
    avg_review = reviews.groupby('status')[['score_x_orders', 'orders']].sum()
    avg_review = avg_review['score_x_orders'] / avg_review['orders']

    kpi_cards([
        ('Average delivery time', f'{avg_days:.1f} days', f'median {median_days:.0f} days'),
        ('Late deliveries', f'{late_orders / total_orders * 100:.1f}%', f'{number(late_orders)} orders'),
        ('Review when on time', f"{avg_review['On time']:.2f} ★", 'average score'),
        ('Review when late', f"{avg_review['Late']:.2f} ★", f"{avg_review['Late'] - avg_review['On time']:.1f} stars"),
    ])

    with st.container(border=True):
        max_days = st.slider('Show delivery times up to (days)', 15, 120, 60, step=5)
        fig = px.bar(delivery[delivery['delivery_days'] <= max_days], x='delivery_days', y='orders', color='status',
                     color_discrete_map=STATUS_COLORS, category_orders={'status': ['On time', 'Late']})
        fig.update_traces(hovertemplate='%{x} days: %{y:,} orders<extra>%{fullData.name}</extra>')
        fig.update_layout(title='Delivery time: days from purchase to delivery', xaxis_title='Delivery days',
                          yaxis_title='Orders', barmode='stack', bargap=0.1, hovermode='x unified')
        show_chart(fig, height=420)

    finding(f'Orders take about <b>{avg_days:.0f} days</b> on average to arrive (median {median_days:.0f}). '
            'About 75% arrive within 15 days, but a few take much longer (up to 209 days). '
            f'Only <b>{late_orders / total_orders * 100:.1f}%</b> arrive late: on-time orders usually arrive '
            'about 13 days <b>before</b> the estimate, so Olist\'s estimates are conservative.')

    left, right = st.columns(2, gap='medium')
    with left:
        with st.container(border=True):
            view = st.radio('Show', ['Share of reviews (%)', 'Number of reviews'], horizontal=True)
            reviews['share'] = reviews['orders'] / reviews.groupby('status')['orders'].transform('sum') * 100
            y = 'share' if view.startswith('Share') else 'orders'
            fig = px.bar(reviews, x='review_score', y=y, color='status', barmode='group',
                         color_discrete_map=STATUS_COLORS, category_orders={'status': ['On time', 'Late']},
                         custom_data=['orders', 'share'])
            fig.update_traces(hovertemplate='%{x} stars: %{customdata[0]:,} reviews (%{customdata[1]:.1f}%)'
                                            '<extra>%{fullData.name}</extra>')
            fig.update_layout(title='Review scores: on-time vs. late orders', xaxis_title='Review score (stars)',
                              yaxis_title='% of the group' if y == 'share' else 'Reviews', xaxis_dtick=1)
            show_chart(fig, height=400)
    with right:
        with st.container(border=True):
            fig = px.line(review_days, x='delivery_days', y='avg_review', markers=True, custom_data=['orders'],
                          color_discrete_sequence=[BLUE])
            fig.update_traces(line_width=2, marker_size=6,
                              hovertemplate='%{x} days: %{y:.2f} ★ (%{customdata[0]:,} orders)<extra></extra>')
            fig.update_layout(title='The longer the wait, the lower the review', xaxis_title='Delivery days',
                              yaxis_title='Average review score', yaxis_range=[1, 5])
            show_chart(fig, height=452)

    finding(f"Most reviews are positive: about 59% are 5 stars. But late orders average only "
            f"<b>{avg_review['Late']:.2f} stars</b> vs. <b>{avg_review['On time']:.2f}</b> for on-time orders, a "
            "drop of about 2 stars. For late orders, 1 star is the most common score. "
            "Late delivery clearly hurts customer satisfaction, even though only about 7% of orders are late.")


def page_payments():
    page_header('Exploratory Data Analysis', 'Payments',
                'How customers pay and in how many installments (payments of delivered orders).')
    types = payment_types()
    plan = installments().copy()
    names = dict(zip(types['payment_type'], types['name']))
    colors = {names[key]: value for key, value in PAYMENT_COLORS.items()}
    card = types.set_index('payment_type')

    kpi_cards([
        ('Payments', number(types['payments'].sum()), 'some orders have 2+'),
        ('Total paid', money(types['total_value'].sum()), 'all payment types'),
        ('Credit card', f"{card.loc['credit_card', 'share']:.0f}%", 'of all payments'),
        ('Boleto', f"{card.loc['boleto', 'share']:.0f}%", 'bank slip, paid in cash'),
        ('Installments', f"{card.loc['credit_card', 'avg_installments']:.1f}", 'average, credit card'),
    ])

    left, right = st.columns([2, 3], gap='medium')
    with left:
        with st.container(border=True):
            measure = st.radio('Share of', ['Number of payments', 'Amount paid'], horizontal=True)
            values = 'payments' if measure == 'Number of payments' else 'total_value'
            fig = px.pie(types, names='name', values=values, hole=0.6, color='name', color_discrete_map=colors)
            fig.update_traces(textinfo='percent', textposition='outside', sort=False,
                              marker=dict(line=dict(color='white', width=2)),
                              hovertemplate='<b>%{label}</b><br>%{value:,.0f}<br>%{percent}<extra></extra>')
            fig.update_layout(title=f'{measure} by payment type', legend=dict(y=-0.1, yanchor='top'),
                              margin=dict(t=60, b=60, l=20, r=20))
            show_chart(fig, height=430)
    with right:
        with st.container(border=True):
            fig = px.bar(types, x='name', y='avg_value', text='avg_value', color='name', color_discrete_map=colors,
                         custom_data=['payments', 'avg_installments'])
            fig.update_traces(texttemplate='R$ %{text:.0f}', textposition='outside', cliponaxis=False,
                              hovertemplate='<b>%{x}</b><br>Average payment: R$ %{y:.0f}<br>Payments: '
                                            '%{customdata[0]:,}<br>Average installments: %{customdata[1]:.1f}'
                                            '<extra></extra>')
            fig.update_layout(title='Average payment value by type', xaxis_title='', yaxis_title='R$',
                              showlegend=False, yaxis_range=[0, types['avg_value'].max() * 1.2])
            show_chart(fig, height=482)

    finding('Credit card is used in about <b>74%</b> of payments, followed by boleto (about 19%), voucher (about 6%) '
            'and debit card (about 1.5%). Vouchers are much smaller payments (about R$ 62 on average), because '
            'they often cover only part of an order. Only about 3% of orders use more than one payment.')

    with st.container(border=True):
        filter1, filter2 = st.columns([3, 1])
        chosen = filter1.multiselect('Payment types', list(names.values()), default=list(names.values()))
        log_scale = filter2.toggle('Log scale', value=False, help='Makes the rare long installment plans visible.')
        plan['name'] = plan['payment_type'].map(names)
        fig = px.bar(plan[plan['name'].isin(chosen)], x='payment_installments', y='payments', color='name',
                     color_discrete_map=colors, category_orders={'name': list(names.values())})
        fig.update_traces(hovertemplate='%{x} installments: %{y:,} payments<extra>%{fullData.name}</extra>')
        fig.update_layout(title='Number of installments per payment', xaxis_title='Installments',
                          yaxis_title='Payments', xaxis_dtick=1, hovermode='x unified',
                          # stacked bars can't be read on a log scale, so they are put side by side
                          barmode='group' if log_scale else 'stack', yaxis_type='log' if log_scale else 'linear')
        show_chart(fig, height=420)

    finding('Most payments are made in <b>1 installment</b> (the median is 1), but 25% use 4 or more and the '
            'maximum is 24. Only credit cards can be split into installments: boleto, voucher and debit card are '
            'always paid at once.')


def page_repeat_purchase():
    page_header('Exploratory Data Analysis', 'Repeat Purchase',
                'The target of our models: does a first-time customer buy again <b>1 to 90 days</b> after the '
                'first order? Here we check how the first order relates to coming back.')
    rates = repeat_rates()
    timeline = repeat_timeline()

    # every customer is in one group of "Order value", so its totals are the totals of all customers
    totals = rates[rates['feature'] == 'Order value'][['customers', 'came_back']].sum()
    overall = totals['came_back'] / totals['customers'] * 100
    kpi_cards([
        ('First-time customers', number(totals['customers']), 'with 90 days of data after the first order'),
        ('Came back within 90 days', number(totals['came_back']), 'the positive class (target = 1)'),
        ('Repeat rate', f'{overall:.2f}%', 'about 1 in 80 customers'),
        ('Did not come back', f'{100 - overall:.1f}%', 'the target is very imbalanced'),
    ], style='highlight')

    with st.expander('How the target is built'):
        st.markdown("""
1. Take the **first delivered order** of each customer (customer_unique_id).
2. Find the date of their **second order**, if there is one.
3. **repeat_90d = 1** if the second order came **1 to 90 days** after the first one. Orders on the same day
   don't count: they are one purchase split into two orders.
4. Remove customers whose first order was in the **last 90 days** of the data, because we can't know yet if they
   will come back.
""")

    section('Which first orders lead to a return?',
            'Choose a feature of the first order. The dashed line is the repeat rate of all customers.')
    feature = st.segmented_control('Feature', rates['feature'].unique().tolist(), default='Delivery time',
                                   label_visibility='collapsed') or 'Delivery time'
    chosen = rates[rates['feature'] == feature]

    left, right = st.columns([3, 2], gap='medium')
    with left:
        with st.container(border=True):
            fig = px.bar(chosen, x='group', y='repeat_rate', text='repeat_rate', custom_data=['customers', 'came_back'],
                         color_discrete_sequence=[BLUE])
            fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside', cliponaxis=False,
                              hovertemplate='<b>%{x}</b><br>Repeat rate: %{y:.2f}%<br>Came back: %{customdata[1]:,} '
                                            'of %{customdata[0]:,} customers<extra></extra>')
            fig.add_hline(y=overall, line_dash='dash', line_color='#191919', line_width=1,
                          annotation_text=f'all customers<br>{overall:.2f}%', annotation_position='right')
            # the label sits outside the plot (on the right), so it never covers a bar label
            fig.update_layout(title=f'Came back within 90 days, by {feature.lower()}', xaxis_title='',
                              margin=dict(r=95),
                              yaxis_title='Repeat rate (%)', xaxis_type='category',
                              yaxis_range=[0, max(chosen['repeat_rate'].max(), 1.8) * 1.2])
            show_chart(fig, height=420)
    with right:
        with st.container(border=True):
            # How far apart are the highest and the lowest group of each feature?
            spread = rates.groupby('feature')['repeat_rate'].agg(['min', 'max']).reset_index()
            spread['difference'] = spread['max'] - spread['min']
            spread = spread.sort_values('difference')
            fig = px.bar(spread, x='difference', y='feature', orientation='h', text='difference',
                         custom_data=['min', 'max'], color_discrete_sequence=[AQUA])
            fig.update_traces(texttemplate='%{text:.2f} pts', textposition='outside', cliponaxis=False,
                              hovertemplate='<b>%{y}</b><br>Lowest group: %{customdata[0]:.2f}%<br>Highest group: '
                                            '%{customdata[1]:.2f}%<extra></extra>')
            fig.update_layout(title='Effect of each feature', xaxis_title='Highest − lowest group (% points)',
                              yaxis_title='', xaxis_range=[0, spread['difference'].max() * 1.3])
            show_chart(fig, height=420)

    notes = {
        'Review score': '5-star customers come back the most (about 1.4%) and 1-2 star customers the least (about 1.0%).',
        'Late delivery': 'Customers whose first order was late come back less (about 0.9% vs. 1.3%).',
        'Delivery time': 'The faster the delivery, the more customers come back: about 1.5% for 0-7 days vs. 0.9% '
                         'for 22+ days.',
        'Payment type': 'Voucher (about 1.6%) and debit card (about 1.5%) are a bit higher than credit card and '
                        'boleto (about 1.2%), but these are small groups.',
        'Order value': 'No difference: about 1.2-1.3% in every group, so spending more does not mean coming back.',
    }
    finding(notes[feature], title=feature)
    finding('The differences are real but <b>small</b>: every group is between about 0.9% and 1.6%. No single '
            'feature separates the customers who come back, so we expect the models to be only somewhat better '
            'than random guessing.', title='Modelling note', warn=True)

    with st.container(border=True):
        fig = px.line(timeline, x='purchase_month', y='repeat_rate', markers=True, custom_data=['customers'],
                      color_discrete_sequence=[ORANGE])
        fig.update_traces(line_width=2, marker_size=7,
                          hovertemplate='%{x|%B %Y}<br>Repeat rate: %{y:.2f}%<br>First-time customers: '
                                        '%{customdata[0]:,}<extra></extra>')
        fig.add_hline(y=overall, line_dash='dash', line_color='#191919', line_width=1,
                      annotation_text='average', annotation_position='top left')
        fig.update_layout(title='Repeat rate by month of the first order', xaxis_title='Month of the first order',
                          yaxis_title='Repeat rate (%)', yaxis_range=[0, timeline['repeat_rate'].max() * 1.25])
        show_chart(fig, height=380)
    st.caption('Customers are split by time in the models too: the oldest 80% are used for training and the newest '
               '20% for testing, just like using the model on future customers.')


def page_model_results():
    page_header('Machine Learning', 'Model Results',
                'Five models predict whether a first-time customer buys again within 90 days. They were trained on '
                'the oldest 80% of customers and tested on the newest 20% (March to May 2018).')
    results = model_results()
    best = results[results['model'] == BEST_MODEL].iloc[0]
    random_precision = TEST_CAME_BACK / TEST_CUSTOMERS * 100

    kpi_cards([
        ('Best model', BEST_MODEL, f"highest F1: {best['f1']:.3f}"),
        ('Precision', f"{best['precision'] * 100:.2f}%", f'random guessing: {random_precision:.2f}%'),
        ('Recall', f"{best['recall'] * 100:.0f}%", f"found {best['true_positive']} of {TEST_CAME_BACK} who came back"),
        ('Test customers', number(TEST_CUSTOMERS), f'{TEST_CAME_BACK} came back ({random_precision:.2f}%)'),
        ('Better than random', f"+{best['better_than_random_pct']:.0f}%", 'precision vs. random'),
    ])

    with st.expander('How the models were trained'):
        st.markdown("""
- **Data:** 75,320 first-time customers. Target = bought again 1 to 90 days after the first order (1.24%).
- **Features:** 11 features of the first order only: order value, shipping cost, number of items, installments,
  delivery days, late or not, review score, and the payment type (one-hot encoded).
- **Split by time:** the oldest 80% of customers for training, the newest 20% for testing, like using the model on
  future customers. Missing values are filled with the median of the train data.
- **Imbalance:** `class_weight='balanced'` (and `scale_pos_weight` for XGBoost) gives more weight to the few
  customers who came back.
- **Each model is a pipeline** (scaling + model), tuned with `GridSearchCV` (cross validation, scoring = F1).
- **Metrics:** accuracy is misleading (saying "no" for everyone gives 98.6%), so we use precision, recall and F1
  of the customers who came back.
""")
        st.dataframe(results[['model', 'best_parameters']], hide_index=True, width='stretch',
                     column_config={'model': 'Model', 'best_parameters': 'Best parameters (GridSearchCV)'})

    # Where "+19%" comes from: how the customers are split, then the calculation step by step
    section('Where does "better than random" come from?',
            'How the customers were split, and how XGBoost is compared with random guessing.')
    all_customers = 75320
    train_customers = all_customers - TEST_CUSTOMERS
    tp, fp = int(best['true_positive']), int(best['false_positive'])
    left, right = st.columns([3, 2], gap='medium')
    with left:
        with st.container(border=True):
            st.graphviz_chart(f'''
                digraph {{
                    bgcolor="transparent";
                    node [shape=box, style="rounded,filled", fillcolor="#ffffff", color="{BLUE}",
                          fontname="sans-serif", fontsize=13, margin="0.3,0.12"];
                    edge [color="{BLUE}", arrowsize=0.6];
                    all   [label="Customers\\n{all_customers:,}", fillcolor="#e9f2fc"];
                    train [label="Training: oldest 80%\\n{train_customers:,}"];
                    test  [label="Testing: newest 20%\\n{TEST_CUSTOMERS:,}"];
                    back  [label="Came back within 90 days\\n{TEST_CAME_BACK}", color="{ORANGE}"];
                    all -> train;
                    all -> test;
                    test -> back;
                }}''', width='stretch')
    with right:
        with st.container(border=True):
            # the divisions are written as fractions (LaTeX); {,} keeps the thousands comma without a space
            test_n = f'{TEST_CUSTOMERS:,}'.replace(',', '{,}')
            fp_n = f'{fp:,}'.replace(',', '{,}')
            st.markdown(rf"""
**1. Random guessing**

$$\dfrac{{{TEST_CAME_BACK}}}{{{test_n}}} \times 100 = \mathbf{{{random_precision:.2f}\%}}$$

**2. XGBoost precision**

$$\dfrac{{\text{{TP}}}}{{\text{{TP}} + \text{{FP}}}} \times 100$$

$$= \dfrac{{{tp}}}{{{tp} + {fp_n}}} \times 100 = \mathbf{{{best['precision'] * 100:.2f}\%}}$$

**3. XGBoost vs. random guessing**

$$\dfrac{{{best['precision'] * 100:.2f}}}{{{random_precision:.2f}}} = \mathbf{{{best['precision'] * 100 / random_precision:.2f}}}$$

So XGBoost's precision is **{best['better_than_random_pct']:.0f}% higher** than random guessing
({best['precision'] * 100:.2f}% vs. {random_precision:.2f}%).
""")

    section('Compare the five models', 'On the test data, for the customers who came back (class 1).')
    metrics = {
        'F1': ('f1', '%{y:.3f}'),
        'Precision': ('precision', '%{y:.2%}'),
        'Recall': ('recall', '%{y:.0%}'),
        'Better than random (%)': ('better_than_random_pct', '+%{y:.0f}%'),
    }
    metric = st.segmented_control('Metric', list(metrics.keys()), default='F1', label_visibility='collapsed') or 'F1'
    column, text_format = metrics[metric]

    left, right = st.columns(2, gap='medium')
    with left:
        with st.container(border=True):
            chart = results.sort_values(column, ascending=False)
            # the best model of this metric is orange, the others blue
            colors = [ORANGE if value == chart[column].max() else BLUE for value in chart[column]]
            fig = go.Figure(go.Bar(x=chart['model'], y=chart[column], marker_color=colors, text=chart[column],
                                   texttemplate=text_format.replace('%{y', '%{text'), textposition='outside',
                                   cliponaxis=False, hovertemplate='%{x}: ' + text_format + '<extra></extra>'))
            if column == 'precision':
                fig.add_hline(y=random_precision / 100, line_dash='dash', line_color='#191919', line_width=1,
                              annotation_text=f'random: {random_precision:.2f}%', annotation_position='top right')
            fig.update_layout(title=f'{metric} of each model', xaxis_title='', yaxis_title='', xaxis_tickangle=0,
                              yaxis_range=[0, chart[column].max() * 1.25],
                              yaxis_tickformat='.1%' if column == 'precision' else ('.0%' if column == 'recall' else ''))
            show_chart(fig, height=420)
    with right:
        with st.container(border=True):
            # Trade-off: how many customers each model flags vs. how many of the returners it finds
            fig = px.scatter(results, x='flagged_pct', y=results['recall'] * 100, text='model',
                             custom_data=['true_positive', 'false_positive'], color_discrete_sequence=[BLUE])
            positions = {'Decision Tree': 'bottom right', 'Logistic Regression': 'top left'}
            fig.update_traces(marker=dict(size=14, line=dict(width=2, color='white')),
                              textposition=[positions.get(m, 'top center') for m in results['model']],
                              hovertemplate='<b>%{text}</b><br>Flags %{x:.0f}% of the customers<br>Finds %{y:.0f}% '
                                            'of the returners (%{customdata[0]})<br>Wrong flags: %{customdata[1]:,}'
                                            '<extra></extra>')
            fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode='lines', line=dict(dash='dash', color=GRAY),
                                     name='Random guessing', hoverinfo='skip'))
            fig.update_layout(title='Flag fewer customers, or find more returners?',
                              xaxis_title='% of customers flagged as "will come back"',
                              yaxis_title='% of returners found (recall)',
                              xaxis_range=[20, 70], yaxis_range=[20, 80], showlegend=True)
            show_chart(fig, height=420)

    finding(f"<b>XGBoost is the best model</b>: the highest F1 and precision, about "
            f"{best['better_than_random_pct']:.0f}% better than random. <b>SVC</b> finds the most returners (67%) but "
            "flags 60% of all customers, and <b>Random Forest</b> flags the fewest (33%) but finds only 36%. "
            "Every model is just above the dashed line, which means it is only a little better than random guessing, "
            "and the precision gap is small (95% confidence interval about 1.34% to 1.95% vs 1.38% at random). "
            "<b>Ranked by score</b>, XGBoost is clearly better: of the 10% of test customers with the highest scores, "
            "2.39% came back, <b>1.7 times</b> the random rate.")

    left, right = st.columns(2, gap='medium')
    with left:
        with st.container(border=True):
            chosen = st.selectbox('Confusion matrix of', results['model'].tolist(),
                                  index=results['model'].tolist().index(BEST_MODEL))
            row = results[results['model'] == chosen].iloc[0]
            matrix = [[row['true_negative'], row['false_positive']], [row['false_negative'], row['true_positive']]]
            fig = px.imshow(matrix, text_auto=',', x=['Predicted: no', 'Predicted: yes'],
                            y=['Real: did not come back', 'Real: came back'], color_continuous_scale=BLUE_SCALE)
            fig.update_traces(hovertemplate='%{y}<br>%{x}<br>%{z:,} customers<extra></extra>', textfont_size=16)
            fig.update_layout(title=f'Confusion matrix: {chosen}', coloraxis_showscale=False, xaxis_side='bottom')
            show_chart(fig, height=380)
            st.caption(f"Of the {TEST_CAME_BACK} customers who came back, {chosen} found {row['true_positive']}. "
                       f"It also flagged {number(row['false_positive'])} customers who did not come back.")
    with right:
        with st.container(border=True):
            models, _, saved_features = load_models()
            if BEST_MODEL in models:
                importance = pd.DataFrame({'feature': saved_features,
                                           'importance': models[BEST_MODEL].named_steps['model'].feature_importances_})
                importance = importance.sort_values('importance')
                importance['feature'] = (importance['feature'].str.replace('payment_type_', 'payment: ')
                                         .str.replace('_', ' '))
                fig = px.bar(importance, x='importance', y='feature', orientation='h', text='importance',
                             color_discrete_sequence=[BLUE])
                fig.update_traces(texttemplate='%{text:.2f}', textposition='outside', cliponaxis=False,
                                  hovertemplate='%{y}: %{x:.3f}<extra></extra>')
                fig.update_layout(title=f'Which features did {BEST_MODEL} use the most?', xaxis_title='Importance',
                                  yaxis_title='', xaxis_showticklabels=False)
                room_for_labels(fig, importance['importance'].max())
                show_chart(fig, height=440)
                st.caption('Because the models are weak, this ranking should be read with care.')
            else:
                st.info('Add xgb_pipeline.pkl to the models folder to see the feature importance.')

    section('Conclusion')
    finding('Five very different models give almost the same F1 (0.029 to 0.032), so the problem is not the '
            'algorithm. Coming back is <b>very rare</b> (1.24%), and the first order carries <b>very little '
            'information</b> about it: in the EDA every group has a repeat rate between about 0.9% and 1.6%. Adding '
            'the state, product category and month (112 features) did not help either.',
            title='Why are all the models weak?', warn=True)
    finding('Use the model only for <b>cheap actions</b>, like a follow-up email or a small coupon for the flagged '
            'customers. And focus on what the EDA showed: <b>fast, on-time delivery and good reviews</b> go with more '
            'customers coming back.', title='What the business can do')
    finding('More information about the customer (website visits, cart activity, opened emails) would probably help '
            'more than a better algorithm. A lower threshold than 0.5 would find more returners but flag more '
            'customers. The test data covers only about 2 months, so the results should be checked on newer data.',
            title='Next steps')


def page_predict():
    page_header('Machine Learning', 'Predict a Customer',
                'Enter the details of a customer\'s first order, right after it was delivered and reviewed. '
                'The models predict whether the customer will buy again within 90 days.')

    missing = [name for name, file in MODEL_FILES.items() if not (MODELS_FOLDER / file).exists()]
    if len(missing) == len(MODEL_FILES):
        st.error('No model files found. Put the .pkl files saved in Step 11 of 3_Modelling.ipynb in the "models" folder.')
        return
    if missing:
        st.warning(f"Missing model files: {', '.join(missing)}. Put their .pkl files in the \"models\" folder.")

    # Ready-made examples, to try the page quickly
    examples = {
        'Typical customer': dict(order_value=120.0, freight_value=18.0, items_count=1, payment_type='credit_card',
                                 payment_installments=3, delivery_days=10, is_late=False, review_score=5),
        'Happy customer': dict(order_value=90.0, freight_value=12.0, items_count=1, payment_type='voucher',
                               payment_installments=1, delivery_days=4, is_late=False, review_score=5),
        'Unhappy customer': dict(order_value=250.0, freight_value=45.0, items_count=2, payment_type='boleto',
                                 payment_installments=1, delivery_days=30, is_late=True, review_score=1),
    }
    payment_options = ['credit_card', 'boleto', 'voucher', 'debit_card']

    left, right = st.columns([2, 3], gap='large')
    with left:
        with st.container(border=True):
            example = st.segmented_control('Start from an example', list(examples.keys()),
                                           default='Typical customer') or 'Typical customer'
            values = examples[example]
            key = example   # new example -> the inputs are reset to its values
            with st.form('first_order'):
                a, b = st.columns(2)
                order_value = a.number_input('Order value (R$)', 0.0, 10000.0, values['order_value'], 10.0, key=f'v{key}')
                freight_value = b.number_input('Shipping cost (R$)', 0.0, 500.0, values['freight_value'], 1.0,
                                               key=f'f{key}')
                items_count = a.number_input('Number of items', 1, 20, values['items_count'], key=f'i{key}')
                payment_installments = b.number_input('Installments', 1, 24, values['payment_installments'],
                                                      key=f'n{key}')
                payment_type = st.selectbox('Payment type', payment_options,
                                            index=payment_options.index(values['payment_type']),
                                            format_func=lambda p: p.replace('_', ' ').title(), key=f'p{key}')
                delivery_days = st.slider('Delivery time (days)', 0, 60, values['delivery_days'], key=f'd{key}')
                is_late = st.toggle('Arrived after the estimated date (late)', values['is_late'], key=f'l{key}')
                review_score = st.select_slider('Review score', [1, 2, 3, 4, 5], values['review_score'],
                                                format_func=lambda s: '★' * s, key=f'r{key}')
                st.form_submit_button('Predict', type='primary', width='stretch')

    customer = {
        'order_value': order_value, 'freight_value': freight_value, 'items_count': int(items_count),
        'payment_type': payment_type, 'payment_installments': int(payment_installments),
        'delivery_days': int(delivery_days), 'is_late': int(is_late), 'review_score': int(review_score),
    }
    answers = predict_all(customer)

    with right:
        best = answers[answers['model'] == BEST_MODEL]
        best = best.iloc[0] if len(best) else answers.iloc[0]
        comes_back = best['prediction'] == 1
        votes = int(answers['prediction'].sum())
        color = ORANGE if comes_back else BLUE
        verdict = 'Likely to come back within 90 days' if comes_back else 'Not likely to come back within 90 days'
        advice = ('Worth a follow-up: send a thank-you email or a small coupon.' if comes_back
                  else 'Not a priority for a follow-up campaign.')
        st.markdown(f"""
        <div class="kpi-card" style="border-top: 4px solid {color}; margin-bottom: 1rem;">
            <div class="label">{best['model']} (best model) says</div>
            <div class="value" style="font-size: 1.6rem;">{'✅' if comes_back else '➖'} {verdict}</div>
            <div class="note">{advice} &nbsp;·&nbsp; {votes} of {len(answers)} models say "will come back".</div>
        </div>""", unsafe_allow_html=True)

        with st.container(border=True):
            if pd.notna(best['score']):
                gauge = go.Figure(go.Indicator(
                    mode='gauge+number', value=best['score'], number={'valueformat': '.3f'},
                    gauge={'axis': {'range': [0, 1], 'tickcolor': '#c2c2c2'},
                           'bar': {'color': color, 'thickness': 0.35}, 'bgcolor': '#f1f7fe', 'borderwidth': 0,
                           'threshold': {'line': {'color': '#191919', 'width': 3}, 'value': 0.5}},
                    title={'text': f"{best['model']} score (line = 0.5)", 'font': {'size': 15}},
                ))
                gauge.update_layout(margin=dict(t=60, b=10, l=30, r=30))
                show_chart(gauge, height=260)

            scores = answers.dropna(subset=['score'])
            fig = px.bar(scores.sort_values('score'), x='score', y='model', orientation='h', text='score',
                         color_discrete_sequence=[BLUE])
            fig.update_traces(texttemplate='%{text:.3f}', textposition='outside', cliponaxis=False,
                              hovertemplate='%{y}: %{x:.3f}<extra></extra>')
            fig.add_vline(x=0.5, line_dash='dash', line_color='#191919', line_width=1,
                          annotation_text='0.5 = "will come back"', annotation_position='top')
            fig.update_layout(title='Score of every model', xaxis_range=[0, 1.05], xaxis_title='Score',
                              yaxis_title='', margin=dict(t=85))
            show_chart(fig, height=280)
            svc = answers[answers['score'].isna()]
            if len(svc):
                answer = 'will come back' if svc.iloc[0]['prediction'] == 1 else 'will not come back'
                st.caption(f'SVC gives only yes / no (no score): {answer}.')

    st.info('**How to read the score:** it is not the real chance of coming back. The models were trained with '
            'balanced class weights, which pushes the scores up, so a score above 0.5 means "more likely than a '
            'typical customer", not "more than 50% sure". All models are only about 10-20% better than random '
            'guessing (see Model Results), so use the prediction as a rough signal.', icon=':material/info:')


# =====================================================================
# 6. NAVIGATION
# =====================================================================
PAGES = {
    'overview': st.Page(page_overview, title='Project Overview', icon=':material/home:', default=True),
    'sales': st.Page(page_sales, title='Sales & Orders', icon=':material/trending_up:', url_path='sales'),
    'customers': st.Page(page_customers, title='Customers', icon=':material/group:', url_path='customers'),
    'products': st.Page(page_products, title='Products', icon=':material/category:', url_path='products'),
    'delivery': st.Page(page_delivery_reviews, title='Delivery & Reviews', icon=':material/local_shipping:',
                        url_path='delivery_reviews'),
    'payments': st.Page(page_payments, title='Payments', icon=':material/credit_card:', url_path='payments'),
    'repeat': st.Page(page_repeat_purchase, title='Repeat Purchase', icon=':material/replay:',
                      url_path='repeat_purchase'),
    'models': st.Page(page_model_results, title='Model Results', icon=':material/model_training:',
                      url_path='model_results'),
    'predict': st.Page(page_predict, title='Predict a Customer', icon=':material/person_search:', url_path='predict'),
}

page = st.navigation({
    'Project': [PAGES['overview']],
    'Exploratory Data Analysis': [PAGES['sales'], PAGES['customers'], PAGES['products'], PAGES['delivery'],
                                  PAGES['payments'], PAGES['repeat']],
    'Machine Learning': [PAGES['models'], PAGES['predict']],
})

with st.sidebar:
    st.markdown('<div class="sidebar-brand">Olist <span>Customer Analytics</span></div>', unsafe_allow_html=True)
    st.caption('Brazilian e-commerce, 2016 - 2018')

page.run()
