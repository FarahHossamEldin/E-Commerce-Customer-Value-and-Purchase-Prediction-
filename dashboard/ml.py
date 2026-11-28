# The machine learning part of the dashboard: results of 3_Modelling.ipynb and predictions.
# The models are the pipelines saved in Step 11 of 3_Modelling.ipynb (Graduation Project/models/*.pkl).

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

MODELS_FOLDER = Path(__file__).parent.parent / 'models'

MODEL_FILES = {
    'XGBoost': 'xgb_pipeline.pkl',
    'Random Forest': 'rf_pipeline.pkl',
    'Logistic Regression': 'lr_pipeline.pkl',
    'Decision Tree': 'tree_pipeline.pkl',
    'SVC': 'svc_pipeline.pkl',
}
BEST_MODEL = 'XGBoost'

# Test data: the newest 20% of customers (15,064), 208 of them came back = 1.38%
TEST_CUSTOMERS = 15064
TEST_CAME_BACK = 208


# ---------------------------------------------------------------
# Results on the test data (copied from 3_Modelling.ipynb, Steps 5-10)
# ---------------------------------------------------------------
def model_results():
    # confusion matrix of each model: true negatives, false positives, false negatives, true positives
    confusion = {
        'Logistic Regression': (6629, 8227, 82, 126),
        'Decision Tree': (6945, 7911, 90, 118),
        'Random Forest': (10025, 4831, 133, 75),
        'XGBoost': (8099, 6757, 95, 113),
        'SVC': (5952, 8904, 68, 140),
    }
    best_parameters = {
        'Logistic Regression': 'C = 0.1',
        'Decision Tree': 'max_depth = 12, min_samples_leaf = 10',
        'Random Forest': 'n_estimators = 100, max_depth = 5, min_samples_leaf = 1',
        'XGBoost': 'n_estimators = 100, max_depth = 3, learning_rate = 0.05',
        'SVC': 'C = 0.1 (kernel = rbf)',
    }
    rows = []
    for model, (tn, fp, fn, tp) in confusion.items():
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        rows.append({
            'model': model,
            'precision': precision,
            'recall': recall,
            'f1': 2 * precision * recall / (precision + recall),
            'true_negative': tn, 'false_positive': fp, 'false_negative': fn, 'true_positive': tp,
            'flagged_pct': (tp + fp) / TEST_CUSTOMERS * 100,
            # precision compared to choosing customers at random (1.38%)
            'better_than_random_pct': (precision / (TEST_CAME_BACK / TEST_CUSTOMERS) - 1) * 100,
            'best_parameters': best_parameters[model],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Load the saved pipelines (only the files that exist)
# ---------------------------------------------------------------
@lru_cache
def load_models():
    models = {}
    for name, file in MODEL_FILES.items():
        if (MODELS_FOLDER / file).exists():
            models[name] = joblib.load(MODELS_FOLDER / file)
    saved_median = joblib.load(MODELS_FOLDER / 'train_median.pkl')
    saved_features = joblib.load(MODELS_FOLDER / 'model1_features.pkl')
    return models, saved_median, saved_features


def available_models():
    return list(load_models()[0].keys())


def feature_importance():
    """Feature importance of the best tree model that is available (XGBoost, else Random Forest)."""
    models, _, saved_features = load_models()
    for name in ['XGBoost', 'Random Forest']:
        if name in models:
            importance = models[name].named_steps['model'].feature_importances_
            table = pd.DataFrame({'feature': saved_features, 'importance': importance})
            table['model'] = name
            return table.sort_values('importance', ascending=False)
    return pd.DataFrame(columns=['feature', 'importance', 'model'])


# ---------------------------------------------------------------
# Predict for a new customer
# ---------------------------------------------------------------
def prepare_customer(customer):
    """Turn the customer's first order (a dict) into the same columns as the train data."""
    _, saved_median, saved_features = load_models()
    table = pd.DataFrame([customer])
    # 1) one-hot encoding for payment_type
    table = pd.get_dummies(table, columns=['payment_type'], dtype=int)
    # 2) same columns as the train data (missing payment columns are added with 0)
    table = table.reindex(columns=saved_features, fill_value=0)
    # 3) fill missing values with the train median
    return table.fillna(saved_median)


def predict_all(customer):
    """Prediction of every available model for one customer."""
    models = load_models()[0]
    table = prepare_customer(customer)
    results = []
    for name, model in models.items():
        prediction = int(model.predict(table)[0])
        # SVC was trained without probabilities, so it only gives yes / no
        score = float(model.predict_proba(table)[0][1]) if hasattr(model, 'predict_proba') else None
        results.append({'model': name, 'prediction': prediction, 'score': score})
    return results
