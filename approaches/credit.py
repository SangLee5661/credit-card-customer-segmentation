"""
크레딧 접근법 (A/B/C/D/E 5-class) – 스태킹 앙상블
검증 세트를 이용해 메타 모델(LogisticRegression) 학습
"""
import os
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from CardClassification.utils import compute_class_weight_dict, plot_confusion_matrix
from CardClassification.train import tune_model
from CardClassification.dataset import AugmentedDataset


class CreditApproach:
    def __init__(self, tune=False, n_trials=50,
                 output_dir="./results", n_folds=10):
        self.tune = tune
        self.n_trials = n_trials
        self.n_folds = n_folds
        self.output_dir = os.path.join(output_dir, "credit")
        os.makedirs(self.output_dir, exist_ok=True)

        # 폴드별 {weight_type:{'xgb':model,'lgb':model}}
        self.fold_models = {i: {} for i in range(1, n_folds + 1)}
        # 최종 메타 모델 저장소 {weight_type: meta_model}
        self.meta_models = {}

    # ------------------------------------------------------------------ #
    #                        학습 메인 함수                               #
    # ------------------------------------------------------------------ #
    def fit(self, fold_dir):
        self.dataset = AugmentedDataset(
            fold_dir=os.path.join(fold_dir, "credit"))
        folds = self.dataset.get_available_folds()
        print(f"CreditApproach: {len(folds)} folds detected.")

        # 1) 폴드별 베이스 모델 학습
        for k in folds:
            self._train_fold(k)

        # 2) 검증 세트 예측 → 메타 데이터 생성 후 메타 모델 학습
        self._fit_meta_models()

    # ------------------------------------------------------------------ #
    #               폴드 학습 (베이스 모델만)                             #
    # ------------------------------------------------------------------ #
    def _train_fold(self, k):
        data = self.dataset.load_fold_data(k)
        X_tr, y_tr = data["X_train_aug"], data["y_train_aug"]

        # 공통 파라미터
        base_xgb = {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "objective": "multi:softprob", "num_class": 5,
            "eval_metric": "mlogloss",
            "random_state": 42 + k
        }
        base_lgb = {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "objective": "multiclass", "num_class": 5,
            "random_state": 42 + k, "verbosity": -1
        }

        # 튜닝 옵션
        if self.tune:
            base_xgb.update(tune_model(X_tr, y_tr, "xgb", self.n_trials))
            base_lgb.update(tune_model(X_tr, y_tr, "lgbm", self.n_trials))

        # 클래스 가중치 계산
        cw = compute_class_weight_dict(y_tr)
        sw = np.array([cw[yy] for yy in y_tr])

        # ----- no_weights ---------------------------------------------- #
        xgb = XGBClassifier(**base_xgb)
        lgb = LGBMClassifier(**base_lgb)
        xgb.fit(X_tr, y_tr)
        lgb.fit(X_tr, y_tr)
        self.fold_models[k]["no_weights"] = {"xgb": xgb, "lgb": lgb}

        # ----- with_weights -------------------------------------------- #
        xgb_w = XGBClassifier(**base_xgb)
        lgb_w = LGBMClassifier(**base_lgb)
        xgb_w.fit(X_tr, y_tr, sample_weight=sw)
        lgb_w.fit(X_tr, y_tr, sample_weight=sw)
        self.fold_models[k]["with_weights"] = {"xgb": xgb_w, "lgb": lgb_w}

        print(f"Fold {k:2d} ✔ base models trained")

    # ------------------------------------------------------------------ #
    #                 메타 모델 학습 (검증 세트)                          #
    # ------------------------------------------------------------------ #
    def _fit_meta_models(self):
        for wt in ["no_weights", "with_weights"]:
            meta_X, meta_y = [], []

            for k in self.fold_models:
                data = self.dataset.load_fold_data(k)
                X_val, y_val = data["X_val"], data["y_val"]

                mdl = self.fold_models[k][wt]
                prob_xgb = mdl["xgb"].predict_proba(X_val)
                prob_lgb = mdl["lgb"].predict_proba(X_val)
                meta_X.append((prob_xgb + prob_lgb) / 2)   # 평균 확률
                meta_y.append(y_val)

            meta_X = np.vstack(meta_X)
            meta_y = np.hstack(meta_y)

            meta_clf = LogisticRegression(max_iter=1000, solver="lbfgs",
                                          multi_class="ovr", random_state=7)
            meta_clf.fit(meta_X, meta_y)
            self.meta_models[wt] = meta_clf
            print(f"Meta model [{wt}] trained on {meta_X.shape[0]:,} samples")

    # ------------------------------------------------------------------ #
    #                    예측 / 평가 / 저장                               #
    # ------------------------------------------------------------------ #
    def _stack_pred(self, X, weight_type):
        """폴드 베이스 모델 예측 평균 → 메타 모델 예측"""
        probs = []

        for k in self.fold_models:
            mdl = self.fold_models[k][weight_type]
            p = (mdl["xgb"].predict_proba(X) + mdl["lgb"].predict_proba(X)) / 2
            probs.append(p)

        prob_avg = np.mean(probs, axis=0)
        y_hat = self.meta_models[weight_type].predict(prob_avg)
        return y_hat, prob_avg

    def evaluate(self, X_test=None, y_test=None):
        if X_test is None or y_test is None:
            X_test, y_test = self.dataset.load_test_data()

        results = {}
        for wt in self.meta_models:
            y_hat, _ = self._stack_pred(X_test, wt)
            acc = accuracy_score(y_test, y_hat)
            f1 = f1_score(y_test, y_hat, average='weighted')
            results[wt] = {'accuracy': acc, 'f1_weighted': f1}

            title = f"Credit Meta ({wt})"
            save_path = os.path.join(self.output_dir, f"conf_matrix_{wt}.png")
            plot_confusion_matrix(y_test, y_hat,
                                  ["A", "B", "C", "D", "E"],
                                  title, save_path)
            print(f"[{wt}]  acc={acc:.4f}  f1={f1:.4f}")
        return results
    def predict(self, X, weight_type="with_weights"):
        if weight_type not in self.meta_models:
            raise ValueError("Unknown weight_type")
        y_hat, _ = self._stack_pred(X, weight_type)
        return y_hat

    def predict_proba(self, X, weight_type="with_weights"):
        if weight_type not in self.meta_models:
            raise ValueError("Unknown weight_type")
        _, prob = self._stack_pred(X, weight_type)
        return prob

    # ------------------------------------------------------------------ #
    #                              저장                                  #
    # ------------------------------------------------------------------ #
    def save(self):
        os.makedirs(self.output_dir, exist_ok=True)
        # 베이스 모델
        for k, folds in self.fold_models.items():
            d = os.path.join(self.output_dir, f"fold_{k}")
            os.makedirs(d, exist_ok=True)
            for wt, mdl in folds.items():
                for name, model in mdl.items():
                    joblib.dump(model, os.path.join(d, f"{name}_{wt}.pkl"))
        # 메타 모델
        for wt, meta in self.meta_models.items():
            joblib.dump(meta, os.path.join(self.output_dir,
                                           f"meta_{wt}.pkl"))
        print(f"All models saved to {self.output_dir}")
