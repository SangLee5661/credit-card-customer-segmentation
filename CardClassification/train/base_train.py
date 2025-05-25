from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

class BaseTrain:
    def __init__(self, xgb_params=None, lgbm_params=None, cat_params=None):
        self.xgb_model = XGBClassifier(**(xgb_params or {}))
        self.lgbm_model = LGBMClassifier(**(lgbm_params or {}))
        self.cat_model = CatBoostClassifier(**(cat_params or {}))

    def train_xgb(self, X_train, y_train):
        self.xgb_model.fit(X_train, y_train)

    def train_lgbm(self, X_train, y_train):
        self.lgbm_model.fit(X_train, y_train)

    def train_cat(self, X_train, y_train):
        self.cat_model.fit(X_train, y_train, verbose=0)

