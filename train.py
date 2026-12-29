import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from category_encoders import TargetEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import StackingClassifier

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

df = pd.read_csv('Bank_Churn.csv')

X_raw = df.drop(['CustomerId', 'Surname', 'Exited'], axis=1)
y = df['Exited']

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y,
    test_size=0.2,
    random_state=42,
    stratify=y          
)


object_cols = X_train_raw.select_dtypes(include='object').columns
cols_to_encode = [c for c in object_cols if c not in ['Surname', 'CustomerId']]


if not cols_to_encode:
    X_train = X_train_raw.copy()
    X_test = X_test_raw.copy()
    encoder = None
else:
    encoder = TargetEncoder(cols=cols_to_encode)
    X_train_enc = encoder.fit_transform(X_train_raw[cols_to_encode], y_train)
    X_test_enc = encoder.transform(X_test_raw[cols_to_encode])

    X_train = pd.concat([
        X_train_raw.drop(columns=cols_to_encode).reset_index(drop=True),
        X_train_enc.reset_index(drop=True)
    ], axis=1)

    X_test = pd.concat([
        X_test_raw.drop(columns=cols_to_encode).reset_index(drop=True),
        X_test_enc.reset_index(drop=True)
    ], axis=1)



stacked_model = CatBoostClassifier()


stacked_model.fit(X_train, y_train)

stacked_model.save_model("model.json")

import joblib

joblib.dump(stacked_model, 'stacked_model.joblib')


if encoder is not None:
    joblib.dump(encoder, 'encoder.joblib')

joblib.dump(list(X_train.columns), 'feature_columns.joblib')
print("Сохранено: stacked_model.joblib, encoder.joblib, feature_columns.joblib")