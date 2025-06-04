"""
포인트 접근법 (A/B/C/D/E 5-class) - 단일 모델
"""
import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from CardClassification.utils import compute_class_weight_dict, plot_confusion_matrix
from CardClassification.train import tune_model
from CardClassification.dataset import AugmentedDataset

class PointApproach:
    """포인트 접근법 (A/B/C/D/E 5-class) - 단일 모델"""

    def __init__(self, tune=False, n_trials=50, output_dir="./results"):
        self.tune = tune
        self.n_trials = n_trials
        self.output_dir = os.path.join(output_dir, "point")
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
        rf_params = {"n_estimators": 100, "random_state": 42}

        # 모델 생성
        model = RandomForestClassifier(**rf_params)

        # 학습
        model.fit(X, y)
        self.models['no_weights'] = model

    def _fit_and_evaluate_with_weights(self, X, y):
        """클래스 가중치 적용하여 모델 학습 및 평가"""
        # 고정 파라미터
        rf_params = {"n_estimators": 100, "class_weight": "balanced", "random_state": 42}

        # 모델 생성
        model = RandomForestClassifier(**rf_params)

        # 학습
        model.fit(X, y)
        self.models['with_weights'] = model

    def _fit_and_evaluate_tuned_with_weights(self, X, y):
        """튜닝 및 클래스 가중치 적용하여 모델 학습 및 평가"""
        # 파라미터 튜닝
        rf_params = tune_model(X, y, "rf", self.n_trials)

        # class_weight 추가
        rf_params["class_weight"] = "balanced"
        rf_params["random_state"] = 42

        # 모델 생성
        model = RandomForestClassifier(**rf_params)

        # 학습
        model.fit(X, y)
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
            title = f"Point Approach ({name})"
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