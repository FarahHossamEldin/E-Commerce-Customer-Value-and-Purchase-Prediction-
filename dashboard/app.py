# Olist dashboard (Streamlit): the main file.
# It sets up the page style, the sidebar and the list of pages.
#
# Run it (from the Dashboard folder):
#   1) uvicorn api:app --reload        (the FastAPI backend, in one terminal)
#   2) streamlit run app.py            (the dashboard, in a second terminal)
# If the API is not running, the dashboard still works: it builds the tables directly.

import streamlit as st

import utils

st.set_page_config(page_title='Olist Customer Analytics', page_icon='🛒', layout='wide')
utils.setup_page()

# All the pages, grouped in the sidebar
pages = {
    'Project': [
        st.Page('views/overview.py', title='Project Overview', icon=':material/home:', default=True),
    ],
    'Exploratory Data Analysis': [
        st.Page('views/sales.py', title='Sales & Orders', icon=':material/trending_up:'),
        st.Page('views/customers.py', title='Customers', icon=':material/group:'),
        st.Page('views/products.py', title='Products', icon=':material/category:'),
        st.Page('views/delivery_reviews.py', title='Delivery & Reviews', icon=':material/local_shipping:'),
        st.Page('views/payments.py', title='Payments', icon=':material/credit_card:'),
        st.Page('views/repeat_purchase.py', title='Repeat Purchase', icon=':material/replay:'),
    ],
    'Machine Learning': [
        st.Page('views/model_results.py', title='Model Results', icon=':material/model_training:'),
        st.Page('views/predict.py', title='Predict a Customer', icon=':material/person_search:'),
    ],
}
page = st.navigation(pages)

# Sidebar: project name and whether the FastAPI backend is connected
with st.sidebar:
    st.markdown('<div class="sidebar-brand">Olist <span>Customer Analytics</span></div>', unsafe_allow_html=True)
    st.caption('Brazilian e-commerce, 2016 - 2018')
    if utils.api_is_running():
        st.markdown(f'<div class="api-status"><span class="dot" style="background:{utils.AQUA}"></span>'
                    'Data source: FastAPI backend</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="api-status"><span class="dot" style="background:{utils.GRAY}"></span>'
                    'Data source: local files (API not running)</div>', unsafe_allow_html=True)

page.run()
