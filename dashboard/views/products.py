# Page: Products (section 3 of 2_EDA)

import plotly.express as px
import streamlit as st

import utils

utils.page_header('Exploratory Data Analysis', 'Products',
                  'Which product categories sell the most and bring the most revenue (delivered orders only).')

categories = utils.get_table('categories')
categories['name'] = categories['category'].str.replace('_', ' ').str.capitalize()

top_revenue = categories.sort_values('revenue', ascending=False).iloc[0]
top_orders = categories.sort_values('orders', ascending=False).iloc[0]
utils.kpi_cards([
    ('Categories', utils.number(len(categories)), 'with at least one delivered order'),
    ('Items sold', utils.number(categories['items_sold'].sum()), 'in delivered orders'),
    ('Most orders', top_orders['name'], f"{utils.number(top_orders['orders'])} orders"),
    ('Most revenue', top_revenue['name'], utils.money(top_revenue['revenue'])),
])

# ---------------------------------------------------------------
# Top categories
# ---------------------------------------------------------------
measures = {
    'Revenue': ('revenue', 'R$ %{x:,.0f}'),
    'Orders': ('orders', '%{x:,} orders'),
    'Items sold': ('items_sold', '%{x:,} items'),
    'Average item price': ('avg_price', 'R$ %{x:,.0f}'),
    'Average review': ('avg_review', '%{x:.2f} ★'),
}
filter1, filter2, filter3 = st.columns([3, 2, 2])
measure = filter1.radio('Rank categories by', list(measures.keys()), horizontal=True)
n_top = filter2.slider('Number of categories', 5, 25, 10)
min_orders = filter3.number_input('Only categories with at least ... orders', 0, 5000, 100, step=50,
                                  help='Small categories can have extreme averages (price, review).')

column, hover = measures[measure]
chosen = categories[categories['orders'] >= min_orders].sort_values(column, ascending=False).head(n_top).iloc[::-1]

with st.container(border=True):
    fig = px.bar(chosen, x=column, y='name', orientation='h', text=column, color_discrete_sequence=[utils.BLUE],
                 custom_data=['orders', 'revenue', 'avg_price', 'avg_review'])
    text_format = {'revenue': 'R$ %{text:,.0f}', 'avg_price': 'R$ %{text:.0f}', 'avg_review': '%{text:.2f}'}
    fig.update_traces(texttemplate=text_format.get(column, '%{text:,}'), textposition='outside', cliponaxis=False,
                      hovertemplate='<b>%{y}</b><br>Orders: %{customdata[0]:,}<br>Revenue: R$ %{customdata[1]:,.0f}'
                                    '<br>Average price: R$ %{customdata[2]:.0f}<br>Average review: %{customdata[3]:.2f}'
                                    '<extra></extra>')
    fig.update_layout(title=f'Top {n_top} categories by {measure.lower()}', xaxis_title='', yaxis_title='',
                      xaxis_showticklabels=False)
    utils.room_for_labels(fig, chosen[column].max())
    utils.show_chart(fig, height=140 + 30 * n_top)

utils.finding('By <b>orders</b>, the leaders are bed bath table, health beauty and sports leisure. By <b>revenue</b>, '
              'they are health beauty, watches gifts and bed bath table. Watches gifts is only 7th by orders but '
              '2nd by revenue: it sells fewer, but more expensive, items.')

# ---------------------------------------------------------------
# Volume vs price + revenue share
# ---------------------------------------------------------------
left, right = st.columns(2, gap='medium')
with left:
    with st.container(border=True):
        big = categories[categories['orders'] >= 200]
        fig = px.scatter(big, x='orders', y='avg_price', size='revenue', size_max=45, hover_name='name',
                         color_discrete_sequence=[utils.BLUE],
                         custom_data=['revenue', 'avg_review'])
        fig.update_traces(marker=dict(opacity=0.75, line=dict(width=1, color='white')),
                          hovertemplate='<b>%{hovertext}</b><br>Orders: %{x:,}<br>Average price: R$ %{y:.0f}'
                                        '<br>Revenue: R$ %{customdata[0]:,.0f}<extra></extra>')
        # label the 2 categories from the finding (hover shows the others)
        for _, row in big[big['name'].isin(['Watches gifts', 'Bed bath table'])].iterrows():
            fig.add_annotation(x=row['orders'], y=row['avg_price'], text=row['name'], showarrow=True, arrowhead=0,
                               ax=0, ay=-40, arrowcolor='#9c9c9c', font=dict(size=11, color='#191919'))
        fig.update_layout(title='Many cheap orders or few expensive ones?',
                          xaxis_title='Orders', yaxis_title='Average item price', yaxis_tickprefix='R$ ')
        utils.show_chart(fig, height=440)
        st.caption('Bubble size = revenue. Only categories with 200+ orders. Hover for the name.')

with right:
    with st.container(border=True):
        top15 = categories.nlargest(15, 'revenue')[['name', 'revenue', 'avg_price']]
        other = categories[~categories['name'].isin(top15['name'])]
        tree = top15.reset_index(drop=True)
        tree.loc[len(tree)] = ['Other categories', other['revenue'].sum(), None]
        tree['share'] = tree['revenue'] / tree['revenue'].sum() * 100
        tree['group'] = 'Top 15'
        tree.loc[tree['name'] == 'Other categories', 'group'] = 'Other'
        fig = px.treemap(tree, path=['name'], values='revenue', color='group',
                         color_discrete_map={'Top 15': utils.BLUE, 'Other': '#c2c2c2'}, custom_data=['share'])
        fig.update_traces(texttemplate='<b>%{label}</b><br>%{customdata[0]:.1f}%', textfont_color='white',
                          hovertemplate='<b>%{label}</b><br>Revenue: R$ %{value:,.0f}<br>%{customdata[0]:.1f}% '
                                        'of all revenue<extra></extra>',
                          marker=dict(line=dict(width=2, color='white')), pathbar_visible=False)
        fig.update_layout(title='Share of revenue: top 15 categories', margin=dict(t=60, b=0, l=0, r=0))
        utils.show_chart(fig, height=440)
        st.caption('Gray = all the other categories together.')

with st.expander('See the full table'):
    st.dataframe(
        categories[['name', 'orders', 'items_sold', 'revenue', 'avg_price', 'avg_review']],
        hide_index=True, width='stretch',
        column_config={
            'name': 'Category',
            'orders': st.column_config.NumberColumn('Orders', format='%d'),
            'items_sold': st.column_config.NumberColumn('Items sold', format='%d'),
            'revenue': st.column_config.ProgressColumn('Revenue (R$)', format='%.0f',
                                                       min_value=0, max_value=float(categories['revenue'].max())),
            'avg_price': st.column_config.NumberColumn('Average price (R$)', format='%.0f'),
            'avg_review': st.column_config.NumberColumn('Average review', format='%.2f ★'),
        })
