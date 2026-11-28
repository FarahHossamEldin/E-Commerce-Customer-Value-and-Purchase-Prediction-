# FastAPI backend of the dashboard.
# It sends the tables from data.py as JSON, the results of the models,
# and predicts whether a new customer will come back (with the models from 3_Modelling.ipynb).
#
# Run it with:   uvicorn api:app --reload
# Then open:     http://127.0.0.1:8000/docs   (interactive documentation of all the endpoints)

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

import data
import ml

app = FastAPI(
    title='Olist Dashboard API',
    description='Data for the Olist customer behavior dashboard, and repeat purchase predictions.',
    version='1.0',
)


def send_table(table):
    # to_json turns dates and empty values (NaN) into valid JSON
    return Response(content=table.to_json(orient='records', date_format='iso'), media_type='application/json')


@app.get('/')
def home():
    """Check that the API is running, and list the tables and models it has."""
    return {'status': 'running', 'tables': list(data.TABLES.keys()), 'models': ml.available_models()}


@app.get('/tables/{name}')
def get_table(name: str):
    """Send one table as a list of rows, for example /tables/monthly_sales."""
    if name not in data.TABLES:
        raise HTTPException(status_code=404, detail=f'Unknown table: {name}')
    return send_table(data.TABLES[name]())


@app.get('/models/results')
def model_results():
    """Precision, recall, F1 and confusion matrix of each model on the test data."""
    return send_table(ml.model_results())


@app.get('/models/importance')
def feature_importance():
    """Which features the best tree model used the most."""
    return send_table(ml.feature_importance())


# The first order of a new customer (the same inputs the models were trained on)
class FirstOrder(BaseModel):
    order_value: float = Field(150.0, ge=0, description='Total paid for the order (R$)')
    freight_value: float = Field(20.0, ge=0, description='Shipping cost (R$)')
    items_count: int = Field(1, ge=1, description='Number of items')
    payment_type: Literal['credit_card', 'boleto', 'voucher', 'debit_card'] = 'credit_card'
    payment_installments: int = Field(1, ge=1, description='Number of installments')
    delivery_days: int = Field(10, ge=0, description='Days from purchase to delivery')
    is_late: int = Field(0, ge=0, le=1, description='1 = delivered after the estimated date')
    review_score: int = Field(5, ge=1, le=5, description='Review score (1 to 5)')


@app.post('/predict')
def predict(order: FirstOrder):
    """Will this customer buy again within 90 days? Answer of every available model."""
    return ml.predict_all(order.model_dump())
