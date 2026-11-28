# Olist Customer Analytics Dashboard

Interactive dashboard for the graduation project, built with **Streamlit** (pages), **Plotly** (charts)
and **FastAPI** (backend that serves the data).

## Files

| File | What it does |
|---|---|
| `data.py` | Reads the cleaned data (`../Data/Processed/PARQUET`) and builds every table, with the same steps as `2_EDA.ipynb` |
| `api.py` | FastAPI backend: sends the tables as JSON (`/tables/{name}`), the model results (`/models/results`, `/models/importance`) and predicts a new customer (`POST /predict`) |
| `ml.py` | Model results from `3_Modelling.ipynb`, loading the saved pipelines (`../models/*.pkl`) and predicting |
| `app.py` | Streamlit main file: style, sidebar and the list of pages |
| `utils.py` | Shared helpers: get data from the API, colors, chart style, KPI cards |
| `views/` | One file per page |

## Pages

1. **Project Overview**: the problem, headline numbers, workflow, the data and the cleaning decisions
2. **Sales & Orders**: monthly orders and revenue (filter by state and months), order status
3. **Customers**: map of Brazil, top cities, orders per customer, spending, time between purchases
4. **Products**: top categories (choose the measure), price vs. volume, revenue share
5. **Delivery & Reviews**: delivery time, late orders and their effect on the review score
6. **Payments**: payment types and installments
7. **Repeat Purchase**: the model's target and the repeat rate by first-order feature
8. **Model Results**: the 5 models compared, the trade-off chart, confusion matrices, feature importance, conclusion
9. **Predict a Customer**: enter a first order and get the answer of every model (through the API)

## Model files

The prediction page needs the files saved in Step 11 of `3_Modelling.ipynb`, in `Graduation Project/models/`:
`lr_pipeline.pkl`, `tree_pipeline.pkl`, `rf_pipeline.pkl`, `xgb_pipeline.pkl`, `svc_pipeline.pkl`,
`train_median.pkl`, `model1_features.pkl`.

## How to run

```bash
cd Dashboard
pip install -r requirements.txt

# terminal 1: the API  (docs at http://127.0.0.1:8000/docs)
uvicorn api:app --reload

# terminal 2: the dashboard  (opens http://localhost:8501)
streamlit run app.py
```

If the API is not running, the dashboard still works: it builds the tables directly from `data.py`
(the sidebar shows which data source is used).
