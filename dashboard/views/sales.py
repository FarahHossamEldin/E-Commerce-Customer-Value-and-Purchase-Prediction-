# Page: Sales & Orders (section 1 of 2_EDA)

import pandas as pd
import plotly.express as px
import streamlit as st

import utils

utils.page_header('Exploratory Data Analysis', 'Sales & Orders',
                  'How many orders and how much revenue Olist made each month, and what happened to the orders. '
                  'Delivered orders only, complete months from January 2017 to August 2018.')

monthly = utils.get_table('monthly_sales')
status = utils.get_table('order_status')

# ---------------------------------------------------------------
# Filters (one row above the charts)
# ---------------------------------------------------------------
months = sorted(monthly['purchase_month'].drop_duplicates())
all_states = sorted(monthly['customer_state'].unique())

filter1, filter2, filter3 = st.columns([2, 3, 2])
chosen_states = filter1.multiselect('States', all_states, placeholder='All states')
start, end = filter2.select_slider('Months', options=months, value=(months[0], months[-1]),
                                   format_func=lambda m: pd.Timestamp(m).strftime('%b %Y'))
metric = filter3.radio('Show', ['Orders', 'Revenue', 'Average order value'], horizontal=True)

# Apply the filters
filtered = monthly[(monthly['purchase_month'] >= start) & (monthly['purchase_month'] <= end)]
if chosen_states:
    filtered = filtered[filtered['customer_state'].isin(chosen_states)]

per_month = filtered.groupby('purchase_month')[['orders', 'revenue']].sum().reset_index()
per_month['Average order value'] = per_month['revenue'] / per_month['orders']
per_month = per_month.rename(columns={'orders': 'Orders', 'revenue': 'Revenue'})

# ---------------------------------------------------------------
# KPIs for the chosen filters
# ---------------------------------------------------------------
peak = per_month.loc[per_month['Orders'].idxmax()]
utils.kpi_cards([
    ('Delivered orders', utils.number(per_month['Orders'].sum()), 'in the chosen months'),
    ('Revenue', utils.money(per_month['Revenue'].sum()), 'sum of item prices'),
    ('Average order value', f"R$ {per_month['Revenue'].sum() / per_month['Orders'].sum():.0f}", 'revenue / orders'),
    ('Busiest month', peak['purchase_month'].strftime('%b %Y'), f"{utils.number(peak['Orders'])} orders"),
])

# ---------------------------------------------------------------
# Monthly trend
# ---------------------------------------------------------------
with st.container(border=True):
    is_money = metric != 'Orders'
    fig = px.area(per_month, x='purchase_month', y=metric, markers=True, color_discrete_sequence=[utils.BLUE])
    fig.update_traces(line_width=2, marker_size=7, fillcolor='rgba(37,125,224,0.12)',
                      hovertemplate='%{x|%B %Y}<br>' + metric + ': ' + ('R$ %{y:,.0f}' if is_money else '%{y:,}')
                      + '<extra></extra>')
    where = ', '.join(chosen_states) if chosen_states else 'all states'
    fig.update_layout(title=f'Monthly {metric.lower()} ({where})', xaxis_title='', yaxis_title='',
                      hovermode='x unified', yaxis_tickprefix='R$ ' if is_money else '')

    # mark Black Friday (November 2017) if it is in the chosen months
    black_friday = pd.Timestamp('2017-11-01')
    if start <= black_friday <= end:
        y = per_month.loc[per_month['purchase_month'] == black_friday, metric]
        if len(y):
            fig.add_annotation(x=black_friday, y=y.iloc[0], text='Black Friday', showarrow=True, arrowhead=0,
                               ay=-40, font=dict(color='#191919', size=12), arrowcolor='#9c9c9c')
    utils.show_chart(fig, height=430)

utils.finding('Orders grew steadily through 2017 and jumped to a peak in <b>November 2017</b> (Black Friday). '
              'In 2018 they stayed flat at about 6,000 to 7,000 orders per month. Revenue follows the same trend. '
              'Months before 2017 and after August 2018 are incomplete, so they are not shown.')

# ---------------------------------------------------------------
# Compare states + order status
# ---------------------------------------------------------------
left, right = st.columns([3, 2], gap='medium')

with left:
    with st.container(border=True):
        top_states = (monthly.groupby('customer_state')['orders'].sum().sort_values(ascending=False).index.tolist())
        compare = st.multiselect('Compare states', top_states, default=top_states[:3], max_selections=5)
        by_state = monthly[monthly['customer_state'].isin(compare)
                           & (monthly['purchase_month'] >= start) & (monthly['purchase_month'] <= end)]
        fig = px.line(by_state, x='purchase_month', y='orders', color='customer_state', markers=True,
                      category_orders={'customer_state': compare})
        fig.update_traces(line_width=2, marker_size=6,
                          hovertemplate='%{x|%b %Y}: %{y:,} orders<extra>%{fullData.name}</extra>')
        fig.update_layout(title='Monthly orders by state', xaxis_title='', yaxis_title='Orders', hovermode='x unified')
        utils.show_chart(fig, height=380)

with right:
    with st.container(border=True):
        delivered_pct = status.loc[status['order_status'] == 'delivered', 'percentage'].iloc[0]
        others = status[status['order_status'] != 'delivered'].sort_values('orders')
        fig = px.bar(others, x='orders', y='order_status', orientation='h', text='orders',
                     custom_data=['percentage'], color_discrete_sequence=[utils.ORANGE])
        fig.update_traces(texttemplate='%{text:,}', textposition='outside', cliponaxis=False,
                          hovertemplate='%{y}: %{x:,} orders (%{customdata[0]:.2f}%)<extra></extra>')
        fig.update_layout(title='Orders that were not delivered', xaxis_title='Orders', yaxis_title='')
        utils.room_for_labels(fig, others['orders'].max())
        utils.show_chart(fig, height=380 + 45)
        st.caption(f'{delivered_pct:.0f}% of all orders were delivered, so they are not in this chart.')

utils.finding('About 97% of all orders were delivered. Shipped, canceled, unavailable and the other statuses are '
              'each around 1% or less, so they do not change the overall picture.')
