# Page: Customers (section 2 of 2_EDA)

import plotly.express as px
import streamlit as st

import utils

utils.page_header('Exploratory Data Analysis', 'Customers',
                  'Where the customers live, how often they buy and how much they spend. '
                  'A customer is a customer_unique_id (the real person), not a customer_id.')

kpis = utils.get_table('kpis').iloc[0]
states = utils.get_table('states')
cities = utils.get_table('cities')
types = utils.get_table('customer_types').set_index('customer_type')
orders_per_customer = utils.get_table('orders_per_customer')
spending = utils.get_table('spending')
gaps = utils.get_table('purchase_gaps')

repeat = types.loc['Repeat Customer']
one_time = types.loc['One-Time Customer']
utils.kpi_cards([
    ('Unique customers', utils.number(kpis['customers']), 'all orders'),
    ('Top state', 'SP', f"São Paulo, {states.iloc[0]['customers_pct']:.0f}% of customers"),
    ('One-time customers', f"{one_time['percentage']:.1f}%", f"{utils.number(one_time['customers'])} customers"),
    ('Repeat customers', f"{repeat['percentage']:.1f}%", f"{utils.number(repeat['customers'])} customers"),
    ('Median spending', f"R$ {kpis['median_spending']:.0f}", 'per customer, all orders'),
])

# ---------------------------------------------------------------
# 1. Where are the customers?
# ---------------------------------------------------------------
utils.section('Where are the customers?', 'Choose what to compare between the 27 states.')

metrics = {
    'Customers': ('customers', '{:,.0f}'),
    'Revenue (R$)': ('revenue', 'R$ {:,.0f}'),
    'Average delivery time (days)': ('avg_delivery_days', '{:.1f} days'),
    'Late deliveries (%)': ('late_pct', '{:.1f}%'),
    'Average review score': ('avg_review', '{:.2f} ★'),
}
metric = st.radio('Compare states by', list(metrics.keys()), horizontal=True, label_visibility='collapsed')
column, label_format = metrics[metric]

left, right = st.columns([3, 2], gap='medium')
with left:
    with st.container(border=True):
        states['label'] = states[column].map(label_format.format)
        fig = px.scatter_geo(states, lat='lat', lon='lng', size='customers', color=column, text='customer_state',
                             color_continuous_scale=utils.BLUE_SCALE, size_max=55,
                             custom_data=['customer_state', 'label', 'customers'])
        fig.update_traces(textposition='middle center', textfont=dict(size=9, color='#191919'),
                          marker=dict(line=dict(width=1, color='white'), opacity=0.9),
                          hovertemplate='<b>%{customdata[0]}</b><br>' + metric + ': %{customdata[1]}'
                                        '<br>Customers: %{customdata[2]:,}<extra></extra>')
        # show only the box around Brazil
        fig.update_geos(scope='south america', lataxis_range=[-35, 6], lonaxis_range=[-75, -33],
                        showcountries=True, countrycolor='#c2c2c2',
                        landcolor='#f4f6f9', showocean=True, oceancolor='#ffffff', showframe=False,
                        showcoastlines=True, coastlinecolor='#c2c2c2')
        fig.update_layout(title=f'{metric} by state (bubble size = customers)', margin=dict(t=50, b=0, l=0, r=0),
                          coloraxis_colorbar=dict(title='', thickness=12))
        utils.show_chart(fig, height=520)

with right:
    with st.container(border=True):
        top = states.sort_values(column, ascending=False).head(12).iloc[::-1]
        fig = px.bar(top, x=column, y='customer_state', orientation='h', text='label',
                     color_discrete_sequence=[utils.BLUE])
        fig.update_traces(textposition='outside', cliponaxis=False,
                          hovertemplate='%{y}: %{text}<extra></extra>')
        fig.update_layout(title=f'Top 12 states: {metric.lower()}', xaxis_title='', yaxis_title='',
                          xaxis_showticklabels=False)
        utils.room_for_labels(fig, top[column].max())
        utils.show_chart(fig, height=520)

utils.finding('São Paulo (SP) has about 42% of all customers, followed by Rio de Janeiro (about 13%) and Minas Gerais '
              '(about 12%). Every other state is below 6%. Try <b>Average delivery time</b> or <b>Late deliveries</b>: '
              'states far from São Paulo, in the north and northeast, wait much longer for their orders.')

with st.expander('Top cities by number of customers'):
    n_cities = st.slider('Number of cities', 5, 20, 10)
    top_cities = cities.head(n_cities).iloc[::-1]
    top_cities['city'] = top_cities['customer_city'].str.title() + ' (' + top_cities['customer_state'] + ')'
    fig = px.bar(top_cities, x='customers', y='city', orientation='h', text='customers',
                 color_discrete_sequence=[utils.BLUE])
    fig.update_traces(texttemplate='%{text:,}', textposition='outside', cliponaxis=False,
                      hovertemplate='%{y}: %{x:,} customers<extra></extra>')
    fig.update_layout(xaxis_title='Customers', yaxis_title='', margin=dict(t=20))
    utils.room_for_labels(fig, top_cities['customers'].max())
    utils.show_chart(fig, height=120 + 28 * n_cities)

# ---------------------------------------------------------------
# 2. How often do customers buy?
# ---------------------------------------------------------------
utils.section('How often do customers buy?',
              'A repeat customer has an order 1 day or more after the first one '
              '(orders on the same day are one purchase split in two).')

left, right = st.columns(2, gap='medium')
with left:
    with st.container(border=True):
        log_scale = st.toggle('Log scale', value=True, help='Makes the small groups (2+ orders) visible.')
        fig = px.bar(orders_per_customer, x='total_orders', y='customers', text='customers',
                     color_discrete_sequence=[utils.BLUE])
        fig.update_traces(texttemplate='%{text:,}', textposition='outside', cliponaxis=False,
                          hovertemplate='%{x} orders: %{y:,} customers<extra></extra>')
        fig.update_layout(title='Number of delivered orders per customer', xaxis_title='Orders',
                          yaxis_title='Customers', xaxis_dtick=1, yaxis_type='log' if log_scale else 'linear')
        utils.show_chart(fig, height=400)

with right:
    with st.container(border=True):
        compare = types.reset_index().melt(id_vars='customer_type',
                                           value_vars=['median_spending', 'median_spending_per_order'],
                                           var_name='measure', value_name='value')
        compare['measure'] = compare['measure'].map({'median_spending': 'Total spending',
                                                     'median_spending_per_order': 'Spending per order'})
        fig = px.bar(compare, x='measure', y='value', color='customer_type', barmode='group', text='value',
                     color_discrete_map=utils.CUSTOMER_COLORS)
        fig.update_traces(texttemplate='R$ %{text:.0f}', textposition='outside', cliponaxis=False,
                          hovertemplate='%{fullData.name}<br>%{x}: R$ %{y:.0f}<extra></extra>')
        fig.update_layout(title='Median spending: repeat vs. one-time customers', xaxis_title='',
                          yaxis_title='R$', yaxis_range=[0, compare['value'].max() * 1.2])
        utils.show_chart(fig, height=400 + 36)

utils.finding(f"About <b>{one_time['percentage']:.0f}%</b> of customers bought only once. Repeat customers spend about "
              "twice as much in total, but only because they place more orders: <b>per order</b> they spend about "
              "the same as one-time customers.")

# ---------------------------------------------------------------
# 3. Spending and time between purchases
# ---------------------------------------------------------------
left, right = st.columns(2, gap='medium')
with left:
    with st.container(border=True):
        max_value = st.slider('Show spending up to (R$)', 100, 2000, 600, step=100,
                              help='A few customers spend more than R$ 13,000. Zoom in on the typical customer.')
        # each bar = customers who spent between R$ x and R$ x+10
        shown = spending[spending['spending'] < max_value]
        fig = px.bar(shown, x='spending', y='customers', color_discrete_sequence=[utils.BLUE])
        fig.update_traces(offset=0, width=10, marker_line_width=0,
                          hovertemplate='R$ %{x} to %{x}+10: %{y:,} customers<extra></extra>')
        fig.add_vline(x=kpis['median_spending'], line_dash='dash', line_color='#191919', line_width=1,
                      annotation_text=f"median R$ {kpis['median_spending']:.0f}", annotation_position='top right')
        fig.update_layout(title='Total spending per customer', xaxis_title='Total spending (R$)',
                          yaxis_title='Customers', xaxis_tickprefix='R$ ', bargap=0)
        utils.show_chart(fig, height=400)
        hidden = spending.loc[spending['spending'] >= max_value, 'customers'].sum() / spending['customers'].sum()
        st.caption(f'{hidden * 100:.1f}% of customers spent R$ {max_value:,} or more and are not shown.')

with right:
    with st.container(border=True):
        skip_same_day = st.toggle('Hide same-day orders', value=False,
                                  help='About 30% of second orders are placed on the same day as the first one.')
        shown = gaps[gaps['days_between_purchases'] >= 1] if skip_same_day else gaps
        fig = px.histogram(shown, x='days_between_purchases', nbins=60, color_discrete_sequence=[utils.ORANGE])
        fig.update_traces(hovertemplate='%{x} days: %{y:,} orders<extra></extra>')
        fig.add_vline(x=90, line_dash='dash', line_color='#191919', line_width=1,
                      annotation_text='90 days', annotation_position='top right')
        fig.update_layout(title='Days between two orders of the same customer', xaxis_title='Days',
                          yaxis_title='Orders')
        utils.show_chart(fig, height=400)
        within_90 = (shown['days_between_purchases'] <= 90).mean() * 100
        st.caption(f'{within_90:.0f}% of the orders shown come within 90 days of the previous order.')

utils.finding('Spending is <b>right-skewed</b>: the median customer spends about R$ 88-90, while a few spend over '
              'R$ 13,000, so the median describes a typical customer better than the mean. '
              'The median gap between two orders is 29 days, and about 56% of real repeats (1+ days) happen within '
              '90 days, which is why the model predicts a return <b>within 90 days</b>.')
