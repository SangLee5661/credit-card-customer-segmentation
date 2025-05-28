import os

import joblib
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

class BaseTrain:
    def __init__(self, xgb_params=None, lgbm_params=None, cat_params=None):
        self.xgb_model = XGBClassifier(**(xgb_params or {}))
        self.lgbm_model = LGBMClassifier(**(lgbm_params or {}))
        self.cat_model = CatBoostClassifier(**(cat_params or {}))

    def train_xgb(self, X_train, y_train, sample_weight=None):
        self.xgb_model.fit(X_train, y_train, sample_weight=sample_weight)

    def train_lgbm(self, X_train, y_train, sample_weight=None):
        self.lgbm_model.fit(X_train, y_train, sample_weight=sample_weight)

    def train_cat(self, X_train, y_train, sample_weight=None):
        self.cat_model.fit(X_train, y_train, sample_weight=sample_weight, verbose=0)

    def save_models(self, out_dir, fold_idx):
        os.makedirs(out_dir, exist_ok=True)
        joblib.dump(self.xgb_model, f"{out_dir}/xgb_fold{fold_idx}.pkl")
        joblib.dump(self.lgbm_model, f"{out_dir}/lgbm_fold{fold_idx}.pkl")
        joblib.dump(self.cat_model, f"{out_dir}/cat_fold{fold_idx}.pkl")
