# CardClassification/train/hyperopt.py

import optuna
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedKFold
import numpy as np

def tune_model(X, y, model_type="xgb", n_trials=20, n_folds=3):
    def objective(trial):
        if model_type == "xgb":
            params = {
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
                "n_estimators": trial.suggest_int("n_estimators", 100, 300),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "objective": "multi:softprob",
                "eval_metric": "mlogloss",
                "use_label_encoder": False,
                "num_class": len(np.unique(y))
            }
            model = XGBClassifier(**params)

        elif model_type == "lgbm":
            params = {
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
                "n_estimators": trial.suggest_int("n_estimators", 100, 300),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            }
            model = LGBMClassifier(**params)

        elif model_type == "cat":
            params = {
                "depth": trial.suggest_int("depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
                "iterations": trial.suggest_int("iterations", 100, 300),
                "verbose": False,
                "loss_function": "MultiClass",
                "random_seed": 42
            }
            model = CatBoostClassifier(**params)

        else:
            raise ValueError(f"지원하지 않는 모델: {model_type}")

        # 교차검증
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        score = cross_val_score(model, X, y, cv=cv, scoring=make_scorer(f1_score, average="macro"))
        return score.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    return study.best_params
