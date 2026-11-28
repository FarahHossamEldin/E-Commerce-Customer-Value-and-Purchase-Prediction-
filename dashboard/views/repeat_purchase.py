# Page: Repeat Purchase (section 7 of 2_EDA = the target of 3_Modelling)

import plotly.express as px
import streamlit as st

import utils

utils.page_header('Exploratory Data Analysis', 'Repeat Purchase',
                  'The target of our models: does a first-time customer buy again <b>1 to 90 days</b> after the '
                  'first order? Here we check how the first order relates to coming back.')

rates = utils.get_table('repeat_rates')
timeline = utils.get_table('repeat_timeline')

# every customer is in one group of "Order value", so its totals are the totals of all customers
totals = rates[rates['feature'] == 'Order value'][['customers', 'came_back']].sum()
came_back = totals['came_back']
overall = came_back / totals['customers'] * 100

utils.kpi_cards([
    ('First-time customers', utils.number(totals['customers']),
     'with 90 days of data after the first order'),
    ('Came back within 90 days', utils.number(came_back), 'the positive class (target = 1)'),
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

# ---------------------------------------------------------------
# Repeat rate by feature
# ---------------------------------------------------------------
utils.section('Which first orders lead to a return?',
              'Choose a feature of the first order. The dashed line is the repeat rate of all customers.')

features = rates['feature'].unique().tolist()
feature = st.segmented_control('Feature', features, default='Delivery time', label_visibility='collapsed')
feature = feature or 'Delivery time'
chosen = rates[rates['feature'] == feature]

left, right = st.columns([3, 2], gap='medium')
with left:
    with st.container(border=True):
        fig = px.bar(chosen, x='group', y='repeat_rate', text='repeat_rate', custom_data=['customers', 'came_back'],
                     color_discrete_sequence=[utils.BLUE])
        fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside', cliponaxis=False,
                          hovertemplate='<b>%{x}</b><br>Repeat rate: %{y:.2f}%<br>Came back: %{customdata[1]:,} of '
                                        '%{customdata[0]:,} customers<extra></extra>')
        fig.add_hline(y=overall, line_dash='dash', line_color='#191919', line_width=1,
                      annotation_text=f'all customers: {overall:.2f}%', annotation_position='top right')
        fig.update_layout(title=f'Came back within 90 days, by {feature.lower()}', xaxis_title='',
                          yaxis_title='Repeat rate (%)', yaxis_range=[0, max(chosen['repeat_rate'].max(), 1.8) * 1.2],
                          xaxis_type='category')
        utils.show_chart(fig, height=420)

with right:
    with st.container(border=True):
        # How far apart are the highest and the lowest group of each feature?
        spread = rates.groupby('feature')['repeat_rate'].agg(['min', 'max']).reset_index()
        spread['difference'] = spread['max'] - spread['min']
        spread = spread.sort_values('difference')
        fig = px.bar(spread, x='difference', y='feature', orientation='h', text='difference',
                     custom_data=['min', 'max'], color_discrete_sequence=[utils.AQUA])
        fig.update_traces(texttemplate='%{text:.2f} pts', textposition='outside', cliponaxis=False,
                          hovertemplate='<b>%{y}</b><br>Lowest group: %{customdata[0]:.2f}%<br>Highest group: '
                                        '%{customdata[1]:.2f}%<extra></extra>')
        fig.update_layout(title='Effect of each feature',
                          xaxis_title='Highest − lowest group (% points)', yaxis_title='',
                          xaxis_range=[0, spread['difference'].max() * 1.3])
        utils.show_chart(fig, height=420)

notes = {
    'Review score': '5-star customers come back the most (about 1.4%) and 1-2 star customers the least (about 1.0%).',
    'Late delivery': 'Customers whose first order was late come back less (about 0.9% vs. 1.3%).',
    'Delivery time': 'The faster the delivery, the more customers come back: about 1.5% for 0-7 days vs. 0.9% for '
                     '22+ days.',
    'Payment type': 'Voucher (about 1.6%) and debit card (about 1.5%) are a bit higher than credit card and boleto '
                    '(about 1.2%), but these are small groups.',
    'Order value': 'No difference: about 1.2-1.3% in every group, so spending more does not mean coming back.',
}
utils.finding(notes.get(feature, ''), title=feature)
utils.finding('The differences are real but <b>small</b>: every group is between about 0.9% and 1.6%. No single '
              'feature separates the customers who come back, so we expect the models to be only somewhat better '
              'than random guessing.', title='Modelling note', warn=True)

# ---------------------------------------------------------------
# Over time
# ---------------------------------------------------------------
with st.container(border=True):
    fig = px.line(timeline, x='purchase_month', y='repeat_rate', markers=True, custom_data=['customers'],
                  color_discrete_sequence=[utils.ORANGE])
    fig.update_traces(line_width=2, marker_size=7,
                      hovertemplate='%{x|%B %Y}<br>Repeat rate: %{y:.2f}%<br>First-time customers: '
                                    '%{customdata[0]:,}<extra></extra>')
    fig.add_hline(y=overall, line_dash='dash', line_color='#191919', line_width=1,
                  annotation_text='average', annotation_position='top left')
    fig.update_layout(title='Repeat rate by month of the first order', xaxis_title='Month of the first order',
                      yaxis_title='Repeat rate (%)', yaxis_range=[0, timeline['repeat_rate'].max() * 1.25])
    utils.show_chart(fig, height=380)

st.caption('Customers are split by time in the models too: the oldest 80% are used for training and the newest 20% '
           'for testing, just like using the model on future customers.')
