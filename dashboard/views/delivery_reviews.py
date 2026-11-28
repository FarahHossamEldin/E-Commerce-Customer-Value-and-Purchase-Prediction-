# Page: Delivery & Reviews (sections 4 and 5 of 2_EDA)

import plotly.express as px
import streamlit as st

import utils

utils.page_header('Exploratory Data Analysis', 'Delivery & Reviews',
                  'How long orders take to arrive, how many arrive late, and how this changes the review score. '
                  'Late = delivered after the estimated delivery date.')

delivery = utils.get_table('delivery_days')
reviews = utils.get_table('reviews_by_delivery')
review_days = utils.get_table('review_by_delivery_days')

# ---------------------------------------------------------------
# KPIs
# ---------------------------------------------------------------
total_orders = delivery['orders'].sum()
late_orders = delivery.loc[delivery['status'] == 'Late', 'orders'].sum()
avg_days = (delivery['delivery_days'] * delivery['orders']).sum() / total_orders
cumulative = delivery.groupby('delivery_days')['orders'].sum().cumsum() / total_orders
median_days = cumulative[cumulative >= 0.5].index[0]

reviews['score_x_orders'] = reviews['review_score'] * reviews['orders']
avg_review = reviews.groupby('status')[['score_x_orders', 'orders']].sum()
avg_review = avg_review['score_x_orders'] / avg_review['orders']

utils.kpi_cards([
    ('Average delivery time', f'{avg_days:.1f} days', f'median {median_days:.0f} days'),
    ('Late deliveries', f'{late_orders / total_orders * 100:.1f}%', f'{utils.number(late_orders)} orders'),
    ('Review when on time', f"{avg_review['On time']:.2f} ★", 'average score'),
    ('Review when late', f"{avg_review['Late']:.2f} ★", f"{avg_review['Late'] - avg_review['On time']:.1f} stars"),
])

# ---------------------------------------------------------------
# Delivery time
# ---------------------------------------------------------------
with st.container(border=True):
    max_days = st.slider('Show delivery times up to (days)', 15, 120, 60, step=5)
    shown = delivery[delivery['delivery_days'] <= max_days]
    fig = px.bar(shown, x='delivery_days', y='orders', color='status', color_discrete_map=utils.STATUS_COLORS,
                 category_orders={'status': ['On time', 'Late']})
    fig.update_traces(hovertemplate='%{x} days: %{y:,} orders<extra>%{fullData.name}</extra>')
    fig.update_layout(title='Delivery time: days from purchase to delivery', xaxis_title='Delivery days',
                      yaxis_title='Orders', barmode='stack', bargap=0.1, hovermode='x unified')
    utils.show_chart(fig, height=420)

utils.finding(f'Orders take about <b>{avg_days:.0f} days</b> on average to arrive (median {median_days:.0f}). '
              'About 75% arrive within 15 days, but a few take much longer (up to 209 days). '
              f'Only <b>{late_orders / total_orders * 100:.1f}%</b> arrive late: on-time orders usually arrive '
              'about 13 days <b>before</b> the estimate, so Olist\'s estimates are conservative.')

# ---------------------------------------------------------------
# Reviews
# ---------------------------------------------------------------
left, right = st.columns(2, gap='medium')
with left:
    with st.container(border=True):
        view = st.radio('Show', ['Share of reviews (%)', 'Number of reviews'], horizontal=True)
        reviews['share'] = reviews['orders'] / reviews.groupby('status')['orders'].transform('sum') * 100
        y = 'share' if view.startswith('Share') else 'orders'
        fig = px.bar(reviews, x='review_score', y=y, color='status', barmode='group',
                     color_discrete_map=utils.STATUS_COLORS, category_orders={'status': ['On time', 'Late']},
                     custom_data=['orders', 'share'])
        fig.update_traces(hovertemplate='%{x} stars: %{customdata[0]:,} reviews (%{customdata[1]:.1f}%)'
                                        '<extra>%{fullData.name}</extra>')
        fig.update_layout(title='Review scores: on-time vs. late orders', xaxis_title='Review score (stars)',
                          yaxis_title='% of the group' if y == 'share' else 'Reviews', xaxis_dtick=1)
        utils.show_chart(fig, height=400)

with right:
    with st.container(border=True):
        fig = px.line(review_days, x='delivery_days', y='avg_review', markers=True, custom_data=['orders'],
                      color_discrete_sequence=[utils.BLUE])
        fig.update_traces(line_width=2, marker_size=6,
                          hovertemplate='%{x} days: %{y:.2f} ★ (%{customdata[0]:,} orders)<extra></extra>')
        fig.update_layout(title='The longer the wait, the lower the review', xaxis_title='Delivery days',
                          yaxis_title='Average review score', yaxis_range=[1, 5])
        utils.show_chart(fig, height=400 + 52)

utils.finding(f"Most reviews are positive: about 59% are 5 stars. But late orders average only "
              f"<b>{avg_review['Late']:.2f} stars</b> vs. <b>{avg_review['On time']:.2f}</b> for on-time orders, a "
              "drop of about 2 stars. For late orders, 1 star is the most common score. "
              "Late delivery clearly hurts customer satisfaction, even though only about 7% of orders are late.")
