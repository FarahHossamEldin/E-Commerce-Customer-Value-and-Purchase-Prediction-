# Page: Model Results (3_Modelling.ipynb)

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ml
import utils

utils.page_header('Machine Learning', 'Model Results',
                  'Five models predict whether a first-time customer buys again within 90 days. They were trained on '
                  'the oldest 80% of customers and tested on the newest 20% (March to May 2018).')

results = utils.get_model_table('results')
importance = utils.get_model_table('importance')
best = results[results['model'] == ml.BEST_MODEL].iloc[0]
random_precision = ml.TEST_CAME_BACK / ml.TEST_CUSTOMERS * 100

utils.kpi_cards([
    ('Best model', ml.BEST_MODEL, f"highest F1: {best['f1']:.3f}"),
    ('Precision', f"{best['precision'] * 100:.2f}%", f'random guessing: {random_precision:.2f}%'),
    ('Better than random', f"+{best['better_than_random_pct']:.0f}%", 'precision vs. random'),
    ('Recall', f"{best['recall'] * 100:.0f}%", f"found {best['true_positive']} of {ml.TEST_CAME_BACK} who came back"),
    ('Test customers', utils.number(ml.TEST_CUSTOMERS), f'{ml.TEST_CAME_BACK} came back ({random_precision:.2f}%)'),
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

# ---------------------------------------------------------------
# Compare the models
# ---------------------------------------------------------------
utils.section('Compare the five models', 'On the test data, for the customers who came back (class 1).')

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
        colors = [utils.ORANGE if value == chart[column].max() else utils.BLUE for value in chart[column]]
        fig = go.Figure(go.Bar(x=chart['model'], y=chart[column], marker_color=colors, text=chart[column],
                               texttemplate=text_format.replace('%{y', '%{text'), textposition='outside',
                               cliponaxis=False, hovertemplate='%{x}: ' + text_format + '<extra></extra>'))
        if column == 'precision':
            fig.add_hline(y=random_precision / 100, line_dash='dash', line_color='#191919', line_width=1,
                          annotation_text=f'random: {random_precision:.2f}%', annotation_position='top right')
        fig.update_layout(title=f'{metric} of each model', xaxis_title='', yaxis_title='', xaxis_tickangle=0,
                          yaxis_range=[0, chart[column].max() * 1.25],
                          yaxis_tickformat='.1%' if column == 'precision' else ('.0%' if column == 'recall' else ''))
        utils.show_chart(fig, height=420)

with right:
    with st.container(border=True):
        # Trade-off: how many customers each model flags vs. how many of the returners it finds
        fig = px.scatter(results, x='flagged_pct', y=results['recall'] * 100, text='model',
                         custom_data=['true_positive', 'false_positive'], color_discrete_sequence=[utils.BLUE])
        # put each name where it doesn't cover another point
        positions = {'Decision Tree': 'bottom right', 'Logistic Regression': 'top left'}
        fig.update_traces(marker=dict(size=14, line=dict(width=2, color='white')),
                          textposition=[positions.get(m, 'top center') for m in results['model']],
                          hovertemplate='<b>%{text}</b><br>Flags %{x:.0f}% of the customers<br>Finds %{y:.0f}% of '
                                        'the returners (%{customdata[0]})<br>Wrong flags: %{customdata[1]:,}'
                                        '<extra></extra>')
        fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode='lines', line=dict(dash='dash', color=utils.GRAY),
                                 name='Random guessing', hoverinfo='skip'))
        fig.update_layout(title='Flag fewer customers, or find more returners?',
                          xaxis_title='% of customers flagged as "will come back"',
                          yaxis_title='% of returners found (recall)',
                          xaxis_range=[20, 70], yaxis_range=[20, 80], showlegend=True)
        utils.show_chart(fig, height=420)

utils.finding(f"<b>XGBoost is the best model</b>: the highest F1 and precision, about "
              f"{best['better_than_random_pct']:.0f}% better than random. <b>SVC</b> finds the most returners (67%) but "
              "flags 60% of all customers, and <b>Random Forest</b> flags the fewest (33%) but finds only 36%. "
              "Every model is just above the dashed line, which means it is only a little better than random guessing.")

# ---------------------------------------------------------------
# Confusion matrix + feature importance
# ---------------------------------------------------------------
left, right = st.columns(2, gap='medium')
with left:
    with st.container(border=True):
        chosen = st.selectbox('Confusion matrix of', results['model'].tolist(),
                              index=results['model'].tolist().index(ml.BEST_MODEL))
        row = results[results['model'] == chosen].iloc[0]
        matrix = [[row['true_negative'], row['false_positive']], [row['false_negative'], row['true_positive']]]
        fig = px.imshow(matrix, text_auto=',', x=['Predicted: no', 'Predicted: yes'],
                        y=['Real: did not come back', 'Real: came back'], color_continuous_scale=utils.BLUE_SCALE)
        fig.update_traces(hovertemplate='%{y}<br>%{x}<br>%{z:,} customers<extra></extra>', textfont_size=16)
        fig.update_layout(title=f'Confusion matrix: {chosen}', coloraxis_showscale=False, xaxis_side='bottom')
        utils.show_chart(fig, height=380)
        st.caption(f"Of the {ml.TEST_CAME_BACK} customers who came back, {chosen} found {row['true_positive']}. "
                   f"It also flagged {utils.number(row['false_positive'])} customers who did not come back.")

with right:
    with st.container(border=True):
        if len(importance):
            name = importance['model'].iloc[0]
            chart = importance.sort_values('importance')
            chart['feature'] = chart['feature'].str.replace('payment_type_', 'payment: ').str.replace('_', ' ')
            fig = px.bar(chart, x='importance', y='feature', orientation='h', text='importance',
                         color_discrete_sequence=[utils.BLUE])
            fig.update_traces(texttemplate='%{text:.2f}', textposition='outside', cliponaxis=False,
                              hovertemplate='%{y}: %{x:.3f}<extra></extra>')
            fig.update_layout(title=f'Which features did {name} use the most?', xaxis_title='Importance',
                              yaxis_title='', xaxis_showticklabels=False)
            utils.room_for_labels(fig, chart['importance'].max())
            utils.show_chart(fig, height=380 + 60)
            st.caption('Because the models are weak, this ranking should be read with care.')
        else:
            st.info('Add the model files (.pkl) to the models folder to see the feature importance.')

# ---------------------------------------------------------------
# Conclusion
# ---------------------------------------------------------------
utils.section('Conclusion')
utils.finding('Five very different models give almost the same F1 (0.029 to 0.032), so the problem is not the '
              'algorithm. Coming back is <b>very rare</b> (1.24%), and the first order carries <b>very little '
              'information</b> about it: in the EDA every group has a repeat rate between about 0.9% and 1.6%. Adding '
              'the state, product category and month (112 features) did not help either.',
              title='Why are all the models weak?', warn=True)
utils.finding('Use the model only for <b>cheap actions</b>, like a follow-up email or a small coupon for the flagged '
              'customers. And focus on what the EDA showed: <b>fast, on-time delivery and good reviews</b> go with more '
              'customers coming back.', title='What the business can do')
utils.finding('More information about the customer (website visits, cart activity, opened emails) would probably help '
              'more than a better algorithm. A lower threshold than 0.5 would find more returners but flag more '
              'customers. The test data covers only about 2 months, so the results should be checked on newer data.',
              title='Next steps')
