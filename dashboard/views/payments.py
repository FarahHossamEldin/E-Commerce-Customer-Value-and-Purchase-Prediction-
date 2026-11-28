# Page: Payments (section 6 of 2_EDA)

import plotly.express as px
import streamlit as st

import utils

utils.page_header('Exploratory Data Analysis', 'Payments',
                  'How customers pay and in how many installments (payments of delivered orders).')

types = utils.get_table('payment_types')
installments = utils.get_table('installments')
types['name'] = types['payment_type'].str.replace('_', ' ').str.title()
names = dict(zip(types['payment_type'], types['name']))
colors = {names[key]: value for key, value in utils.PAYMENT_COLORS.items()}

card = types.set_index('payment_type')
utils.kpi_cards([
    ('Payments', utils.number(types['payments'].sum()), 'some orders have 2+'),
    ('Total paid', utils.money(types['total_value'].sum()), 'all payment types'),
    ('Credit card', f"{card.loc['credit_card', 'share']:.0f}%", 'of all payments'),
    ('Boleto', f"{card.loc['boleto', 'share']:.0f}%", 'bank slip, paid in cash'),
    ('Installments', f"{card.loc['credit_card', 'avg_installments']:.1f}", 'average, credit card'),
])

# ---------------------------------------------------------------
# Payment types
# ---------------------------------------------------------------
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
        utils.show_chart(fig, height=430)

with right:
    with st.container(border=True):
        fig = px.bar(types, x='name', y='avg_value', text='avg_value', color='name', color_discrete_map=colors,
                     custom_data=['payments', 'avg_installments'])
        fig.update_traces(texttemplate='R$ %{text:.0f}', textposition='outside', cliponaxis=False,
                          hovertemplate='<b>%{x}</b><br>Average payment: R$ %{y:.0f}<br>Payments: %{customdata[0]:,}'
                                        '<br>Average installments: %{customdata[1]:.1f}<extra></extra>')
        fig.update_layout(title='Average payment value by type', xaxis_title='', yaxis_title='R$',
                          showlegend=False, yaxis_range=[0, types['avg_value'].max() * 1.2])
        utils.show_chart(fig, height=430 + 52)

utils.finding('Credit card is used in about <b>74%</b> of payments, followed by boleto (about 19%), voucher (about 6%) '
              'and debit card (about 1.5%). Vouchers are much smaller payments (about R$ 62 on average), because '
              'they often cover only part of an order. Only about 3% of orders use more than one payment.')

# ---------------------------------------------------------------
# Installments
# ---------------------------------------------------------------
with st.container(border=True):
    filter1, filter2 = st.columns([3, 1])
    chosen = filter1.multiselect('Payment types', list(names.values()), default=list(names.values()))
    log_scale = filter2.toggle('Log scale', value=False, help='Makes the rare long installment plans visible.')
    installments['name'] = installments['payment_type'].map(names)
    shown = installments[installments['name'].isin(chosen)]
    fig = px.bar(shown, x='payment_installments', y='payments', color='name', color_discrete_map=colors,
                 category_orders={'name': list(names.values())})
    fig.update_traces(hovertemplate='%{x} installments: %{y:,} payments<extra>%{fullData.name}</extra>')
    fig.update_layout(title='Number of installments per payment', xaxis_title='Installments', yaxis_title='Payments',
                      # stacked bars can't be read on a log scale, so they are put side by side
                      barmode='group' if log_scale else 'stack', xaxis_dtick=1, yaxis_type='log' if log_scale else 'linear',
                      hovermode='x unified')
    utils.show_chart(fig, height=420)

utils.finding('Most payments are made in <b>1 installment</b> (the median is 1), but 25% use 4 or more and the '
              'maximum is 24. Only credit cards can be split into installments: boleto, voucher and debit card are '
              'always paid at once.')
