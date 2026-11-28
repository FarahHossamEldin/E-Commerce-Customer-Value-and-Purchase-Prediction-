# E-Commerce Customer Value and Purchase Prediction

An end-to-end data analytics and machine learning project focused on analyzing e-commerce customer behavior, identifying purchasing patterns, evaluating customer value, and predicting future purchase outcomes using SQL, Python, and Machine Learning.

<p align="center">
  <a href="[https://olistcustomerprediction.streamlit.app/predict](https://olistcustomerprediction.streamlit.app/)"><img alt="Open the live dashboard" src="https://img.shields.io/badge/Live%20dashboard-Open%20app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"></a>
  &nbsp;
  <a href="dashboard/dashboard_demo.mp4"><img alt="Watch the demo" src="https://img.shields.io/badge/Demo%20video-2%3A45-257DE0?style=for-the-badge&logo=youtube&logoColor=white"></a>
</p>

## Dashboard Demo

<!-- VIDEO: drag dashboard/dashboard_demo.mp4 onto this line in the GitHub editor to get a video player here -->

<p align="center">
  <a href="dashboard/dashboard_demo.mp4">
    <img src="dashboard/dashboard_preview.gif" alt="Dashboard demo: all 9 pages, from the project overview to predicting a new customer" width="850">
  </a>
  <br>
  <sub>A quick preview at 5× speed. Click it to watch the full demo with captions (2:45).</sub>
</p>

The dashboard has **9 interactive pages**, built with **Streamlit** and **Plotly**:

| Section | Pages |
|---|---|
| Project | Project Overview (KPIs, workflow, how the tables connect, cleaning decisions) |
| Exploratory Data Analysis | Sales & Orders · Customers · Products · Delivery & Reviews · Payments · Repeat Purchase |
| Machine Learning | Model Results (5 models compared) · Predict a Customer (enter a first order and get each model's answer) |

## 1. Problem Statement

Olist is a Brazilian online marketplace that connects small sellers with customers. Between 2016 and 2018, the platform recorded approximately 100,000 orders across multiple product categories, sellers, and regions.

Despite its growing customer base, approximately **97.9%** of customers made only one purchase during the available data period. This indicates a significant customer retention challenge, while the business lacks a unified analytical framework to understand repeat purchasing behavior and identify customers with a higher likelihood of returning.

This project aims to build a database-backed analytics and machine learning solution to analyze sales, customer purchasing behavior, and delivery performance, identify factors associated with repeat purchases, and predict whether a first-time customer will place another order within a defined time window.

The resulting insights and predictions will help the business better understand customer retention patterns, identify valuable customer segments, and develop more targeted retention strategies.

<div align="center">
  <img src="images/Problem_statement.png" alt="Project Overview" width="800">
</div>

## 2. Project Objectives

1. **Database Design & Development:** Design a normalized relational database covering Customers, Orders, Order Items, Products, Categories, Sellers, and Payments, with appropriate primary and foreign keys. Load the CSV datasets using Python.

2. **Business Analysis:** Analyze revenue, average order value, repeat-purchase rates, product performance, and time between orders.

3. **Data Preparation & Feature Engineering:** Extract data into Pandas, clean and transform it, handle missing values and outliers, and engineer customer features using first-order information only.

4. **Exploratory Data Analysis (EDA):** Perform exploratory and correlation analysis to identify factors associated with repeat purchases.

5. **Predictive Modeling:** Train and compare classification models against a baseline to predict 90-day repeat purchases and identify the most important factors influencing customer retention.

6. **Interactive Dashboard:** Build an interactive dashboard covering revenue, customer behavior, product performance, customer segments, and model predictions.

## 3. Business Questions

This project aims to answer five key business questions:

1. **Customer Retention:** What percentage of customers make repeat purchases, and how long does it take them to place a second order?

2. **Revenue Performance:** Which product categories, states, and payment methods generate the highest revenue?

3. **Customer Purchasing Behavior:** How do order value and payment preferences differ between one-time and repeat customers, and which customer segments are most valuable?

4. **Customer Experience:** How do delivery delays and review scores relate to the likelihood of repeat purchases?

5. **Predictive Analysis:** Which first-order features best predict a second purchase, and how accurately can the model identify potential repeat customers?

## 4. Dataset

**Brazilian E-Commerce Public Dataset by Olist**

- **Source:** [Kaggle – Brazilian E-Commerce Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- **Period:** 2016–2018
- **Format:** 9 CSV files
- **Total Columns:** 52

![Database Schema](images/olist_tables_overview.png)

**Note:** Yellow dots indicate join keys (columns used to link tables together).

## 5. Project Workflow

| Step | Notebook | What we did |
|---|---|---|
| 1. SQL analysis | [`SQL/SQL_Analysis.ipynb`](SQL/SQL_Analysis.ipynb) | Relational database and business queries |
| 2. Data cleaning | [`notebooks/1_data_cleaning.ipynb`](notebooks/1_data_cleaning.ipynb) | Duplicates, missing values, data types, outliers; saved as Parquet |
| 3. EDA | [`notebooks/2_EDA.ipynb`](notebooks/2_EDA.ipynb) | Sales, customers, products, delivery, reviews, payments, repeat purchase |
| 4. Modelling | [`notebooks/3_Modelling.ipynb`](notebooks/3_Modelling.ipynb) | 5 classification models to predict a repeat purchase within 90 days |
| 5. Dashboard | [`dashboard/streamlit_app.py`](dashboard/streamlit_app.py) | 9-page interactive Streamlit + Plotly dashboard |

## 6. Key Findings

| | |
|---|---|
| **99,441** orders · **96,096** customers · **R$ 13.2M** revenue | Sep 2016 to Oct 2018 |
| **Black Friday** (Nov 2017) | The busiest month: 7,289 delivered orders |
| **São Paulo** | 42% of all customers; far states in the north and northeast wait up to 29 days |
| **Health & beauty** | The top category by revenue; watches & gifts sells fewer but more expensive items |
| **Credit card** | 74% of payments, often in installments |
| **Late delivery** | 6.8% of orders arrive late, and they get 2.27★ on average vs 4.29★ on time |
| **Repeat purchase** | Only **2.1%** of customers ever came back, and **1.24%** within 90 days of their first order |
| **What helps a little** | Fast delivery (1.46% repeat for 0–7 days vs 0.89% for 22+ days) and 5-star reviews (1.38% vs 0.98% for 1 star) |

## 7. Model Results

**Target:** `repeat_90d` = a first-time customer buys again 1–90 days after their first order is delivered.
**Setup:** time-based split (the oldest 80% of customers for training, the newest 20% for testing), class weights for the imbalance, and GridSearchCV tuned on F1.

| Model | Precision | Recall | F1 | Customers flagged |
|---|---:|---:|---:|---:|
| **XGBoost** (best) | **1.64%** | 54.3% | **3.19%** | 46% |
| SVC | 1.55% | 67.3% | 3.03% | 60% |
| Logistic Regression | 1.51% | 60.6% | 2.94% | 55% |
| Random Forest | 1.53% | 36.1% | 2.93% | 33% |
| Decision Tree | 1.47% | 56.7% | 2.87% | 53% |

Only 1.38% of the test customers came back, so XGBoost's precision of 1.64% is **about 19% better than random guessing**.

**Conclusion:** five very different models reach almost the same F1, so the limit is the data, not the algorithm. The first order carries very little information about whether a customer will return. The model is useful only for **cheap actions**, like a follow-up email or a small coupon, and the clearest business lever is **fast, on-time delivery**. See [`docs/Modelling_Summary.pdf`](docs/Modelling_Summary.pdf) for details.

## 8. Repository Structure

```
├── SQL/                 SQL analysis notebook
├── notebooks/           1_data_cleaning · 2_EDA · 3_Modelling
├── data/                cleaned tables (Parquet) used by the dashboard
├── models/              trained pipelines (.pkl) used by the dashboard
├── dashboard/           streamlit_app.py + requirements.txt + demo video and preview GIF
├── docs/                modelling summary, data dictionary
├── images/              figures used in this README
└── .streamlit/          dashboard theme
```

## 9. Run the Dashboard Locally

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/streamlit_app.py
```

## 10. Tools

Python · Pandas · SQL · Scikit-learn · XGBoost · Plotly · Streamlit · Streamlit Community Cloud
