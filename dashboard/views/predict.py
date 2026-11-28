# Page: Predict a Customer (uses the models from 3_Modelling.ipynb through the FastAPI /predict endpoint)

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ml
import utils

utils.page_header('Machine Learning', 'Predict a Customer',
                  'Enter the details of a customer\'s first order, right after it was delivered and reviewed. '
                  'The models predict whether the customer will buy again within 90 days.')

missing = [name for name, file in ml.MODEL_FILES.items() if not (ml.MODELS_FOLDER / file).exists()]
if len(missing) == len(ml.MODEL_FILES):
    st.error('No model files found. Download the .pkl files saved in Step 11 of 3_Modelling.ipynb '
             '(from Colab) and put them in the "models" folder of the project.')
    st.stop()
if missing:
    st.warning(f"Missing model files: {', '.join(missing)}. Put their .pkl files in the \"models\" folder.")

# Ready-made examples, to try the page quickly
examples = {
    'Typical customer': dict(order_value=120.0, freight_value=18.0, items_count=1, payment_type='credit_card',
                             payment_installments=3, delivery_days=10, is_late=False, review_score=5),
    'Happy customer': dict(order_value=90.0, freight_value=12.0, items_count=1, payment_type='voucher',
                           payment_installments=1, delivery_days=4, is_late=False, review_score=5),
    'Unhappy customer': dict(order_value=250.0, freight_value=45.0, items_count=2, payment_type='boleto',
                             payment_installments=1, delivery_days=30, is_late=True, review_score=1),
}

left, right = st.columns([2, 3], gap='large')

with left:
    with st.container(border=True):
        example = st.segmented_control('Start from an example', list(examples.keys()), default='Typical customer')
        values = examples[example or 'Typical customer']
        key = example or 'Typical customer'   # new example -> the inputs are reset to its values

        with st.form('first_order'):
            a, b = st.columns(2)
            order_value = a.number_input('Order value (R$)', 0.0, 10000.0, values['order_value'], 10.0, key=f'v{key}')
            freight_value = b.number_input('Shipping cost (R$)', 0.0, 500.0, values['freight_value'], 1.0,
                                           key=f'f{key}')
            items_count = a.number_input('Number of items', 1, 20, values['items_count'], key=f'i{key}')
            payment_installments = b.number_input('Installments', 1, 24, values['payment_installments'],
                                                  key=f'n{key}')
            payment_type = st.selectbox('Payment type', ['credit_card', 'boleto', 'voucher', 'debit_card'],
                                        index=['credit_card', 'boleto', 'voucher', 'debit_card']
                                        .index(values['payment_type']),
                                        format_func=lambda p: p.replace('_', ' ').title(), key=f'p{key}')
            delivery_days = st.slider('Delivery time (days)', 0, 60, values['delivery_days'], key=f'd{key}')
            is_late = st.toggle('Arrived after the estimated date (late)', values['is_late'], key=f'l{key}')
            review_score = st.select_slider('Review score', [1, 2, 3, 4, 5], values['review_score'],
                                            format_func=lambda s: '★' * s, key=f'r{key}')
            st.form_submit_button('Predict', type='primary', width='stretch')

customer = {
    'order_value': order_value, 'freight_value': freight_value, 'items_count': int(items_count),
    'payment_type': payment_type, 'payment_installments': int(payment_installments),
    'delivery_days': int(delivery_days), 'is_late': int(is_late), 'review_score': int(review_score),
}
answers = pd.DataFrame(utils.predict(customer))

with right:
    best = answers[answers['model'] == ml.BEST_MODEL]
    best = best.iloc[0] if len(best) else answers.iloc[0]
    comes_back = best['prediction'] == 1
    votes = int(answers['prediction'].sum())

    color = utils.ORANGE if comes_back else utils.BLUE
    verdict = 'Likely to come back within 90 days' if comes_back else 'Not likely to come back within 90 days'
    advice = ('Worth a follow-up: send a thank-you email or a small coupon.' if comes_back
              else 'Not a priority for a follow-up campaign.')
    st.markdown(f"""
    <div class="kpi-card" style="border-top: 4px solid {color}; margin-bottom: 1rem;">
        <div class="label">{best['model']} (best model) says</div>
        <div class="value" style="font-size: 1.6rem;">{'✅' if comes_back else '➖'} {verdict}</div>
        <div class="note">{advice} &nbsp;·&nbsp; {votes} of {len(answers)} models say "will come back".</div>
    </div>""", unsafe_allow_html=True)

    with st.container(border=True):
        scores = answers.dropna(subset=['score'])
        if pd.notna(best['score']):
            gauge = go.Figure(go.Indicator(
                mode='gauge+number', value=best['score'], number={'valueformat': '.3f'},
                gauge={'axis': {'range': [0, 1], 'tickcolor': '#c2c2c2'},
                       'bar': {'color': color, 'thickness': 0.35},
                       'bgcolor': '#f1f7fe', 'borderwidth': 0,
                       'threshold': {'line': {'color': '#191919', 'width': 3}, 'value': 0.5}},
                title={'text': f"{best['model']} score (line = 0.5)", 'font': {'size': 15}},
            ))
            gauge.update_layout(margin=dict(t=60, b=10, l=30, r=30))
            utils.show_chart(gauge, height=260)

        answers['answer'] = answers['prediction'].map({1: 'Will come back', 0: 'Will not come back'})
        fig = px.bar(scores.sort_values('score'), x='score', y='model', orientation='h', text='score',
                     color_discrete_sequence=[utils.BLUE])
        fig.update_traces(texttemplate='%{text:.3f}', textposition='outside', cliponaxis=False,
                          hovertemplate='%{y}: %{x:.3f}<extra></extra>')
        fig.add_vline(x=0.5, line_dash='dash', line_color='#191919', line_width=1,
                      annotation_text='0.5 = "will come back"', annotation_position='top')
        fig.update_layout(title='Score of every model', xaxis_range=[0, 1.05], xaxis_title='Score',
                          yaxis_title='', margin=dict(t=85))
        utils.show_chart(fig, height=280)
        svc = answers[answers['score'].isna()]
        if len(svc):
            st.caption(f"SVC gives only yes / no (no score): {svc.iloc[0]['answer'].lower()}.")

st.info('**How to read the score:** it is not the real chance of coming back. The models were trained with '
        'balanced class weights, which pushes the scores up, so a score above 0.5 means "more likely than a typical '
        'customer", not "more than 50% sure". All models are only about 10-20% better than random guessing '
        '(see Model Results), so use the prediction as a rough signal.', icon=':material/info:')
