"""
라이프사이클 접근법 (A/B/C/D/E 5-class) - 소프트 보팅
"""
import os
import numpy as np
import joblib
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from CardClassification.utils import compute_class_weight_dict, plot_confusion_matrix
from CardClassification.train import tune_model
from CardClassification.dataset import AugmentedDataset


class LifecycleApproach:
    """라이프사이클 접근법 (A/B/C/D/E 5-class) - 소프트 보팅"""

    def __init__(self, tune=False, n_trials=50, output_dir="./results"):
        self.tune = tune
        self.n_trials = n_trials
        self.output_dir = os.path.join(output_dir, "lifecycle")
        os.makedirs(self.output_dir, exist_ok=True)
        self.models = {}

    def fit(self, X_train, y_train):
        # 클래스 가중치 적용 전
        self._fit_and_evaluate_no_weights(X_train, y_train)

        # 클래스 가중치 적용
        self._fit_and_evaluate_with_weights(X_train, y_train)

        # 튜닝 및 클래스 가중치 적용
        if self.tune:
            self._fit_and_evaluate_tuned_with_weights(X_train, y_train)

    def _fit_and_evaluate_no_weights(self, X, y):
        """가중치 없이 모델 학습 및 평가"""
        # 고정 파라미터
        rf_params = {"n_estimators": 200, "max_depth": 10, "random_state": 42}
        lgb_params = {
            "objective": "multiclass", "num_class": 5,
            "n_estimators": 300, "learning_rate": 0.05,
            "max_depth": 8, "num_leaves": 40, "min_child_samples": 20,
            "random_state": 42, 'verbosity': -1,
        }
        cat_params = {
            "iterations": 200, "depth": 8, "learning_rate": 0.05,
            "random_seed": 42, "verbose": 0, "task_type": "GPU"
        }

        # 모델 생성
        rf = RandomForestClassifier(**rf_params)
        lgb = LGBMClassifier(**lgb_params)
        cat = CatBoostClassifier(**cat_params)

        # 개별 모델 학습
        rf.fit(X, y)
        lgb.fit(X, y)
        cat.fit(X, y)

        # 소프트 보팅 앙상블
        model = VotingClassifier(
            estimators=[('rf', rf), ('lgb', lgb), ('cat', cat)],
            voting='soft'
        )

        # 모델 저장 (이미 학습된 모델들로 구성)
        model.fit(X, y)
        self.models['no_weights'] = model

    def _fit_and_evaluate_with_weights(self, X, y):
        """클래스 가중치 적용하여 모델 학습 및 평가"""
        # 고정 파라미터
        rf_params = {"n_estimators": 200, "max_depth": 10, "random_state": 42}
        lgb_params = {
            "objective": "multiclass", "num_class": 5,
            "n_estimators": 300, "learning_rate": 0.05,
            "max_depth": 8, "num_leaves": 40, "min_child_samples": 20,
            "random_state": 42, 'verbosity': -1,
        }
        cat_params = {
            "iterations": 200, "depth": 8, "learning_rate": 0.05,
            "random_seed": 42, "verbose": 0, "task_type": "GPU"
        }

        # 특정 클래스 가중치 생성
        sample_weights = np.ones(len(y))
        for i, yi in enumerate(y):
            if yi == 0:  # A 클래스
                sample_weights[i] = 10
            elif yi == 1:  # B 클래스
                sample_weights[i] = 5
            # C, D, E 클래스는 가중치 1 유지

        # 모델 생성
        rf = RandomForestClassifier(**rf_params)
        lgb = LGBMClassifier(**lgb_params)
        cat = CatBoostClassifier(**cat_params)

        # 각 모델 별도 학습 (가중치 적용)
        rf.fit(X, y, sample_weight=sample_weights)
        lgb.fit(X, y, sample_weight=sample_weights)
        cat.fit(X, y, sample_weight=sample_weights)

        # 소프트 보팅 앙상블
        model = VotingClassifier(
            estimators=[('rf', rf), ('lgb', lgb), ('cat', cat)],
            voting='soft'
        )

        # 학습 (이미 학습된 모델로 구성)
        model.fit(X, y)  # 실제로는 estimators가 이미 학습되어 있음
        self.models['with_weights'] = model

    def _fit_and_evaluate_tuned_with_weights(self, X, y):
        """튜닝 및 클래스 가중치 적용하여 모델 학습 및 평가"""
        # 파라미터 튜닝
        rf_params = tune_model(X, y, "rf", self.n_trials)
        lgb_params = tune_model(X, y, "lgbm", self.n_trials)

        # 기본 파라미터 추가
        rf_params["random_state"] = 42
        lgb_params.update({
            "objective": "multiclass", "num_class": 5,
            "random_state": 42, 'verbosity': -1,
        })

        # CatBoost 기본 파라미터
        cat_params = {
            "iterations": 200, "depth": 8, "learning_rate": 0.05,
            "random_seed": 42, "verbose": 0, "task_type": "GPU"
        }

        # 특정 클래스 가중치 생성
        sample_weights = np.ones(len(y))
        for i, yi in enumerate(y):
            if yi == 0:  # A 클래스
                sample_weights[i] = 10
            elif yi == 1:  # B 클래스
                sample_weights[i] = 5
            # C, D, E 클래스는 가중치 1 유지

        # 모델 생성
        rf = RandomForestClassifier(**rf_params)
        lgb = LGBMClassifier(**lgb_params)
        cat = CatBoostClassifier(**cat_params)

        # 각 모델 별도 학습 (가중치 적용)
        rf.fit(X, y, sample_weight=sample_weights)
        lgb.fit(X, y, sample_weight=sample_weights)
        cat.fit(X, y, sample_weight=sample_weights)

        # 소프트 보팅 앙상블
        model = VotingClassifier(
            estimators=[('rf', rf), ('lgb', lgb), ('cat', cat)],
            voting='soft'
        )

        # 학습 (이미 학습된 모델로 구성)
        model.fit(X, y)  # 실제로는 estimators가 이미 학습되어 있음
        self.models['tuned_with_weights'] = model

    def evaluate(self, X_test, y_test):
        """모델 평가 및 혼동행렬 시각화"""
        results = {}

        for name, model in self.models.items():
            # 예측
            y_pred = model.predict(X_test)

            # 성능 평가
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')

            results[name] = {
                'accuracy': acc,
                'f1_weighted': f1
            }

            # 혼동행렬 시각화
            title = f"Lifecycle Approach ({name})"
            save_path = os.path.join(self.output_dir, f"conf_matrix_{name}.png")
            plot_confusion_matrix(y_test, y_pred, ["A", "B", "C", "D", "E"], title, save_path)

        return results

    def predict(self, X, model_type='tuned_with_weights'):
        """예측 수행"""
        if model_type not in self.models:
            raise ValueError(f"모델 타입 '{model_type}'이 존재하지 않습니다.")

        return self.models[model_type].predict(X)

    def save_models(self):
        """모델 저장"""
        for name, model in self.models.items():
            path = os.path.join(self.output_dir, f"model_{name}.pkl")
            joblib.dump(model, path)