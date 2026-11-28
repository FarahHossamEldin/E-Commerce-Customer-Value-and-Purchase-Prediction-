# Data for the dashboard.
# Every function here returns one small table, built with the same steps as 2_EDA.ipynb.
# The FastAPI app (api.py) sends these tables as JSON, and the Streamlit pages draw them with Plotly.

from functools import lru_cache
from pathlib import Path

import pandas as pd

# The cleaned data from 1_data_cleaning.ipynb (data/processed/parquet in the project folder)
# (lowercase names: they work on Windows and on the Linux server of Streamlit Cloud)
DATA_FOLDER = Path(__file__).parent.parent / 'data' / 'processed' / 'parquet'

# Only complete months are used for the monthly charts (same as 2_EDA)
FIRST_MONTH = '2017-01-01'
LAST_MONTH = '2018-08-01'


# ---------------------------------------------------------------
# Read the files and prepare the delivered orders (only once, then kept in memory)
# ---------------------------------------------------------------
@lru_cache
def load_data():
    customers = pd.read_parquet(DATA_FOLDER / 'olist_customers_dataset.parquet')
    orders = pd.read_parquet(DATA_FOLDER / 'olist_orders_dataset.parquet')
    order_items = pd.read_parquet(DATA_FOLDER / 'olist_order_items_dataset.parquet')
    payments = pd.read_parquet(DATA_FOLDER / 'olist_order_payments_dataset.parquet')
    reviews = pd.read_parquet(DATA_FOLDER / 'olist_order_reviews_dataset.parquet')
    products = pd.read_parquet(DATA_FOLDER / 'olist_products_dataset.parquet')
    translation = pd.read_parquet(DATA_FOLDER / 'product_category_name_translation.parquet')

    # Delivered orders + the real customer (customer_unique_id) and their state and city
    delivered = orders[orders['order_status'] == 'delivered'].copy()
    delivered = delivered.merge(customers[['customer_id', 'customer_unique_id', 'customer_state', 'customer_city']],
                                on='customer_id', how='left')
    delivered['purchase_month'] = delivered['order_purchase_timestamp'].dt.to_period('M').dt.to_timestamp()

    # Revenue of each order = sum of the item prices
    order_revenue = order_items.groupby('order_id')['price'].sum().reset_index(name='revenue')
    delivered = delivered.merge(order_revenue, on='order_id', how='left')

    # Delivery time in days, and late = delivered after the estimated date (compared by date only)
    delivered['delivery_days'] = (delivered['order_delivered_customer_date']
                                  - delivered['order_purchase_timestamp']).dt.days
    # (1 = late, 0 = on time, empty = no delivery date, so we don't know)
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
    items['category'] = (items['product_category_name_english']
                         .fillna(items['product_category_name'])
                         .fillna('unknown'))

    return {
        'customers': customers,
        'orders': orders,
        'order_items': order_items,
        'delivered': delivered,
        'payments': payments_clean,
        'items': items,
    }


# ---------------------------------------------------------------
# Project overview
# ---------------------------------------------------------------
def dataset_tables():
    """Rows and columns of each cleaned table."""
    rows = []
    for file in sorted(DATA_FOLDER.glob('*.parquet')):
        table = pd.read_parquet(file)
        name = file.stem.replace('olist_', '').replace('_dataset', '')
        rows.append({'table': name, 'rows': len(table), 'columns': table.shape[1]})
    return pd.DataFrame(rows).sort_values('rows', ascending=False)


def kpis():
    """The headline numbers of the project (one row)."""
    d = load_data()
    delivered = d['delivered']
    first = first_orders()
    behavior = customer_behavior()

    return pd.DataFrame([{
        'orders': len(d['orders']),
        'delivered_orders': len(delivered),
        'customers': d['customers']['customer_unique_id'].nunique(),
        'revenue': delivered['revenue'].sum(),
        'categories': d['items']['category'].nunique(),
        'avg_review': delivered['review_score'].mean(),
        'avg_delivery_days': delivered['delivery_days'].mean(),
        'late_pct': delivered['is_late'].mean() * 100,
        'repeat_pct': (behavior['customer_type'] == 'Repeat Customer').mean() * 100,
        'median_spending': behavior['total_spending'].median(),
        'repeat_90d_pct': first['repeat_90d'].mean() * 100,
        'first_date': d['orders']['order_purchase_timestamp'].min().date().isoformat(),
        'last_date': d['orders']['order_purchase_timestamp'].max().date().isoformat(),
    }])


# ---------------------------------------------------------------
# 1. Sales
# ---------------------------------------------------------------
def order_status():
    status = load_data()['orders']['order_status'].value_counts().reset_index()
    status.columns = ['order_status', 'orders']
    status['percentage'] = status['orders'] / status['orders'].sum() * 100
    return status


def monthly_sales():
    """Orders and revenue per month and state (complete months only)."""
    delivered = load_data()['delivered']
    monthly = (delivered.groupby(['purchase_month', 'customer_state'])
               .agg(orders=('order_id', 'nunique'), revenue=('revenue', 'sum'))
               .reset_index())
    return monthly[(monthly['purchase_month'] >= FIRST_MONTH) & (monthly['purchase_month'] <= LAST_MONTH)]


# ---------------------------------------------------------------
# 2. Customers
# ---------------------------------------------------------------
def states():
    """One row per state: customers, orders, revenue, delivery and reviews."""
    d = load_data()
    customers = (d['customers'].groupby('customer_state')['customer_unique_id']
                 .nunique().reset_index(name='customers'))
    orders = (d['delivered'].groupby('customer_state')
              .agg(orders=('order_id', 'nunique'),
                   revenue=('revenue', 'sum'),
                   avg_delivery_days=('delivery_days', 'mean'),
                   late_pct=('is_late', 'mean'),
                   avg_review=('review_score', 'mean'))
              .reset_index())
    orders['late_pct'] = orders['late_pct'] * 100

    # Center of each state on the map = average position of its ZIP codes
    geo = pd.read_parquet(DATA_FOLDER / 'olist_geolocation_dataset.parquet')
    # a few points in the data are outside Brazil, so we keep only Brazil's box
    geo = geo[geo['geolocation_lat'].between(-34, 6) & geo['geolocation_lng'].between(-74, -34)]
    centers = (geo.groupby('geolocation_state')[['geolocation_lat', 'geolocation_lng']].median()
               .reset_index())
    centers.columns = ['customer_state', 'lat', 'lng']

    table = customers.merge(orders, on='customer_state', how='left').merge(centers, on='customer_state', how='left')
    table['customers_pct'] = table['customers'] / table['customers'].sum() * 100
    return table.sort_values('customers', ascending=False)


def cities():
    """Top 20 cities by number of customers."""
    top = (load_data()['customers'].groupby(['customer_city', 'customer_state'])['customer_unique_id']
           .nunique().reset_index(name='customers')
           .sort_values('customers', ascending=False).head(20))
    return top


@lru_cache
def customer_behavior():
    """One row per customer: total spending, number of orders, repeat or one-time."""
    d = load_data()
    delivered = d['delivered']
    first_purchase = delivered.groupby('customer_unique_id')['order_purchase_timestamp'].transform('min')
    days_since_first = (delivered['order_purchase_timestamp'] - first_purchase).dt.days

    behavior = (delivered.assign(days_since_first=days_since_first)
                .groupby('customer_unique_id')
                .agg(total_spending=('revenue', 'sum'),
                     total_orders=('order_id', 'nunique'),
                     max_days_since_first=('days_since_first', 'max'))
                .reset_index())
    # repeat customer = has an order 1 day or more after the first one (same rule as 2_EDA)
    behavior['customer_type'] = 'One-Time Customer'
    behavior.loc[behavior['max_days_since_first'] >= 1, 'customer_type'] = 'Repeat Customer'
    behavior['spending_per_order'] = behavior['total_spending'] / behavior['total_orders']
    return behavior[['total_spending', 'total_orders', 'spending_per_order', 'customer_type']]


def customer_types():
    """Compare repeat and one-time customers."""
    behavior = customer_behavior()
    table = (behavior.groupby('customer_type')
             .agg(customers=('total_orders', 'count'),
                  median_spending=('total_spending', 'median'),
                  median_spending_per_order=('spending_per_order', 'median'),
                  avg_orders=('total_orders', 'mean'))
             .reset_index())
    table['percentage'] = table['customers'] / table['customers'].sum() * 100
    return table


def orders_per_customer():
    counts = customer_behavior()['total_orders'].value_counts().sort_index().reset_index()
    counts.columns = ['total_orders', 'customers']
    return counts


def spending():
    """Number of customers for each spending step of R$ 10 (for the histogram).
    We send counts, not one row per customer, so the API sends a small table."""
    behavior = customer_behavior()
    step = (behavior['total_spending'] // 10 * 10).astype(int)
    table = step.value_counts().sort_index().reset_index()
    table.columns = ['spending', 'customers']
    return table


def purchase_gaps():
    """Days between two orders of the same customer."""
    delivered = load_data()['delivered'].sort_values(['customer_unique_id', 'order_purchase_timestamp'])
    gaps = delivered.groupby('customer_unique_id')['order_purchase_timestamp'].diff().dt.days
    return gaps.dropna().astype(int).reset_index(drop=True).to_frame('days_between_purchases')


# ---------------------------------------------------------------
# 3. Products
# ---------------------------------------------------------------
def categories():
    d = load_data()
    items = d['items'].merge(d['delivered'][['order_id', 'review_score']], on='order_id', how='left')
    table = (items.groupby('category')
             .agg(orders=('order_id', 'nunique'),
                  items_sold=('order_id', 'count'),
                  revenue=('price', 'sum'),
                  avg_price=('price', 'mean'),
                  avg_review=('review_score', 'mean'))
             .reset_index())
    return table.sort_values('revenue', ascending=False)


# ---------------------------------------------------------------
# 4. Delivery and reviews
# ---------------------------------------------------------------
def delivery_days():
    """Number of orders for each delivery time (days), on time and late."""
    delivered = load_data()['delivered'].dropna(subset=['delivery_days', 'is_late'])
    delivered = delivered.assign(status=delivered['is_late'].map({1: 'Late', 0: 'On time'}))
    return (delivered.groupby(['delivery_days', 'status'])['order_id'].count()
            .reset_index(name='orders'))


def reviews_by_delivery():
    """Number of reviews for each score, on time and late."""
    delivered = load_data()['delivered'].dropna(subset=['review_score', 'is_late'])
    delivered = delivered.assign(status=delivered['is_late'].map({1: 'Late', 0: 'On time'}))
    table = (delivered.groupby(['status', 'review_score'])['order_id'].count()
             .reset_index(name='orders'))
    table['review_score'] = table['review_score'].astype(int)
    return table


def review_by_delivery_days():
    """Average review for each delivery time (days), up to 60 days."""
    delivered = load_data()['delivered'].dropna(subset=['review_score', 'delivery_days'])
    table = (delivered.groupby('delivery_days')['review_score'].agg(avg_review='mean', orders='count')
             .reset_index())
    return table[table['delivery_days'] <= 60]


# ---------------------------------------------------------------
# 5. Payments
# ---------------------------------------------------------------
def payment_types():
    payments = load_data()['payments']
    table = (payments.groupby('payment_type')
             .agg(payments=('order_id', 'count'), total_value=('payment_value', 'sum'),
                  avg_value=('payment_value', 'mean'), avg_installments=('payment_installments', 'mean'))
             .reset_index())
    table['share'] = table['payments'] / table['payments'].sum() * 100
    return table.sort_values('payments', ascending=False)


def installments():
    payments = load_data()['payments'].dropna(subset=['payment_installments'])
    table = (payments.groupby(['payment_installments', 'payment_type'])['order_id'].count()
             .reset_index(name='payments'))
    table['payment_installments'] = table['payment_installments'].astype(int)
    return table


# ---------------------------------------------------------------
# 6. Repeat purchase (section 7 of 2_EDA, the target of 3_Modelling)
# ---------------------------------------------------------------
@lru_cache
def first_orders():
    """First order of each customer + did they buy again 1 to 90 days later (repeat_90d)."""
    delivered = load_data()['delivered'].sort_values(['customer_unique_id', 'order_purchase_timestamp']).copy()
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

    # payment type of the first payment
    payments = load_data()['payments']
    first_payment = payments[payments['payment_sequential'] == 1][['order_id', 'payment_type']]
    return first.merge(first_payment, on='order_id', how='left')


def repeat_rates():
    """Repeat rate (% who came back within 90 days) for each group of each first-order feature."""
    first = first_orders().copy()
    first['review_score'] = first['review_score'].astype('Int64')
    first['is_late'] = first['is_late'].map({1: 'Late', 0: 'On time'})
    first['delivery_group'] = pd.cut(first['delivery_days'], bins=[-1, 7, 14, 21, 1000],
                                     labels=['0-7 days', '8-14 days', '15-21 days', '22+ days'])
    first['spending_group'] = pd.cut(first['revenue'], bins=[0, 50, 100, 200, 100000],
                                     labels=['R$ 0-50', 'R$ 50-100', 'R$ 100-200', 'R$ 200+'])

    features = {
        'review_score': 'Review score',
        'is_late': 'Late delivery',
        'delivery_group': 'Delivery time',
        'payment_type': 'Payment type',
        'spending_group': 'Order value',
    }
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


def repeat_timeline():
    """Customers and repeat rate for each month of the first order."""
    first = first_orders()
    table = (first.groupby('purchase_month')['repeat_90d']
             .agg(customers='count', repeat_rate='mean').reset_index())
    table['repeat_rate'] = table['repeat_rate'] * 100
    return table[(table['purchase_month'] >= FIRST_MONTH)]


# All the tables the API can send, by name
TABLES = {
    'kpis': kpis,
    'dataset_tables': dataset_tables,
    'order_status': order_status,
    'monthly_sales': monthly_sales,
    'states': states,
    'cities': cities,
    'customer_types': customer_types,
    'orders_per_customer': orders_per_customer,
    'spending': spending,
    'purchase_gaps': purchase_gaps,
    'categories': categories,
    'delivery_days': delivery_days,
    'reviews_by_delivery': reviews_by_delivery,
    'review_by_delivery_days': review_by_delivery_days,
    'payment_types': payment_types,
    'installments': installments,
    'repeat_rates': repeat_rates,
    'repeat_timeline': repeat_timeline,
}
