# Page: Project Overview

from pathlib import Path

import plotly.express as px
import streamlit as st

import utils

kpis = utils.get_table('kpis').iloc[0]
tables = utils.get_table('dataset_tables')

# ---------------------------------------------------------------
# Hero banner
# ---------------------------------------------------------------
st.markdown(f"""
<div class="hero">
    <div class="eyebrow">Data Science Graduation Project</div>
    <h1>Olist E-Commerce: Customer Behavior<br>& Repeat Purchase Prediction</h1>
    <p>An end-to-end project on about 100,000 orders from Olist, the largest marketplace in Brazil.
       We clean the data, explore how customers buy, and build machine learning models that predict
       which first-time customers will come back.</p>
    <span class="tag">Python & Pandas</span><span class="tag">Data Cleaning</span>
    <span class="tag">EDA</span><span class="tag">Scikit-learn & XGBoost</span>
    <span class="tag">Plotly</span><span class="tag">Streamlit</span><span class="tag">FastAPI</span>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------
# Headline numbers
# ---------------------------------------------------------------
utils.kpi_cards([
    ('Orders', utils.number(kpis['orders']), f"{kpis['first_date']:%b %Y} to {kpis['last_date']:%b %Y}"),
    ('Unique customers', utils.number(kpis['customers']), 'by customer_unique_id'),
    ('Revenue', utils.money(kpis['revenue']), 'item prices, delivered orders'),
    ('Product categories', utils.number(kpis['categories']), 'sold in delivered orders'),
    ('Average review', f"{kpis['avg_review']:.2f} ★", 'out of 5'),
])
utils.kpi_cards([
    ('Delivered orders', f"{kpis['delivered_orders'] / kpis['orders'] * 100:.0f}%", 'of all orders'),
    ('Average delivery time', f"{kpis['avg_delivery_days']:.0f} days", 'from purchase to delivery'),
    ('Late deliveries', f"{kpis['late_pct']:.1f}%", 'after the estimated date'),
    ('Repeat customers', f"{kpis['repeat_pct']:.1f}%", 'ordered again 1+ days later'),
    ('Back within 90 days', f"{kpis['repeat_90d_pct']:.2f}%", 'the target of our models'),
], style='highlight')

# ---------------------------------------------------------------
# The problem
# ---------------------------------------------------------------
left, right = st.columns([3, 2], gap='large')
with left:
    utils.section('The business problem')
    st.markdown(f"""
Olist connects small shops with customers all over Brazil. Getting a new customer is expensive,
so the business wants customers to **come back**. But in this data, almost everyone buys **only once**:
only **{kpis['repeat_pct']:.1f}%** of customers ever placed another order.

**Our question:** right after a customer's first order is **delivered and reviewed**, can we predict
whether they will buy again **within the next 90 days**?

If we can, the marketing team can focus coupons and follow-up messages on the customers who are most
likely to return, instead of sending them to everyone.
""")
with right:
    utils.section('What the prediction uses')
    st.markdown("""
Only information about the **first order**, known at the moment of the prediction:

- 💰 Order value, shipping cost and number of items
- 💳 Payment type and number of installments
- 🚚 Delivery time and whether the order was late
- ⭐ The customer's review score
""")
    utils.finding('The target is very imbalanced: about 99 out of 100 customers do not come back within 90 days. '
                  'This makes the prediction hard, and accuracy alone is misleading.', title='Challenge', warn=True)

# ---------------------------------------------------------------
# Project workflow
# ---------------------------------------------------------------
utils.section('Project workflow', 'Three notebooks, then this dashboard and its API.')
steps = [
    ('1', 'Data Cleaning', 'Checked 9 tables: data types, duplicates, missing values, invalid dates and outliers. '
     'Documented every decision.', '1_data_cleaning.ipynb'),
    ('2', 'Exploratory Analysis', 'Sales, customers, products, delivery, reviews and payments, and how '
     'first-order features relate to repeat purchases.', '2_EDA.ipynb'),
    ('3', 'Modelling', 'Predict repeat purchase within 90 days with several models, a time-based split '
     'and class weights for the imbalance.', '3_Modelling.ipynb'),
    ('4', 'Dashboard & API', 'FastAPI serves the data and the models; this Streamlit app shows the results '
     'with interactive Plotly charts.', 'Dashboard/'),
]
columns = st.columns(4)
for column, (num, title, text, file) in zip(columns, steps):
    column.markdown(f"""<div class="step-card"><div class="num">{num}</div><h4>{title}</h4>
                        <p>{text}</p><span class="file">{file}</span></div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------
# The data
# ---------------------------------------------------------------
utils.section('The data', 'Olist Brazilian E-Commerce Public Dataset (Kaggle): 9 tables linked by IDs.')
tab_tables, tab_erd, tab_cleaning = st.tabs(['Tables', 'How the tables connect', 'Cleaning decisions'])

with tab_tables:
    tables = tables.sort_values('rows')
    fig = px.bar(tables, x='rows', y='table', orientation='h', text='rows',
                 hover_data={'columns': True, 'rows': ':,'}, color_discrete_sequence=[utils.BLUE])
    fig.update_traces(texttemplate='%{text:,}', textposition='outside', cliponaxis=False)
    fig.update_layout(title='Number of rows in each cleaned table (hover for the number of columns)',
                      xaxis_title='', yaxis_title='', xaxis_type='log', xaxis_showticklabels=False,
                      xaxis_range=[1, 6.6])   # log scale: from 10 to 10^6.6 rows (room for the numbers)
    utils.show_chart(fig, height=380)
    st.caption('The axis uses a log scale, so the small tables are still visible next to geolocation (738K rows).')

with tab_erd:
    # the diagram is in "images" on GitHub and in "Docs" on the local computer
    project_folder = Path(__file__).resolve().parents[2]
    for erd in [project_folder / 'images' / 'olist_erd.png', project_folder / 'Docs' / 'olist_erd.png']:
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

# ---------------------------------------------------------------
# Key findings + where to go next
# ---------------------------------------------------------------
utils.section('Key findings at a glance')
utils.kpi_cards([
    ('Customers buy once', f"{100 - kpis['repeat_pct']:.0f}%", 'of customers never came back'),
    ('Peak month', 'Nov 2017', 'Black Friday, about 7,300 orders'),
    ('Late delivery hurts', '−2 ★', 'average review 4.29 → 2.27'),
    ('São Paulo', '42%', 'of all customers live in SP'),
    ('Best model', 'XGBoost', '19% better than random guessing'),
])

utils.section('Explore the dashboard')
links = st.columns(3)
links[0].page_link('views/sales.py', label='Sales & Orders: growth and seasonality', icon=':material/trending_up:')
links[0].page_link('views/customers.py', label='Customers: where they live and how they buy', icon=':material/group:')
links[0].page_link('views/products.py', label='Products: top categories by orders and revenue', icon=':material/category:')
links[1].page_link('views/delivery_reviews.py', label='Delivery & Reviews: the cost of being late',
                   icon=':material/local_shipping:')
links[1].page_link('views/payments.py', label='Payments: methods and installments', icon=':material/credit_card:')
links[1].page_link('views/repeat_purchase.py', label='Repeat Purchase: who comes back?', icon=':material/replay:')
links[2].page_link('views/model_results.py', label='Model Results: 5 models compared', icon=':material/model_training:')
links[2].page_link('views/predict.py', label='Predict a Customer: try the models', icon=':material/person_search:')
