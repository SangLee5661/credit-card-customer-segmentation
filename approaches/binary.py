"""
바이너리 접근법 (E vs non-E) - 소프트 보팅 앙상블
10-Fold Cross Validation 사용
"""
import os
import numpy as np
import joblib
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from CardClassification.utils import compute_class_weight_dict, plot_confusion_matrix
from CardClassification.train import tune_model
from CardClassification.dataset import AugmentedDataset

class BinaryApproach:
    """바이너리 접근법 (E vs non-E) - 소프트 보팅 앙상블"""
    def __init__(self, e_class=4, tune=False, n_trials=50, output_dir="./results", n_folds=10):
        self.e_class = e_class
        self.tune = tune
        self.n_trials = n_trials
        self.output_dir = os.path.join(output_dir, "binary")
        self.n_folds = n_folds
        os.makedirs(self.output_dir, exist_ok=True)

        # 각 폴드별 모델 저장소
        self.fold_models = {}
        for i in range(1, n_folds+1):
            self.fold_models[i] = {}

        # 최종 모델 (테스트용)
        self.models = {}

    def fit(self, fold_dir):
        """10-fold 데이터에 대해 모델 학습"""
        # 데이터셋 로드
        self.dataset = AugmentedDataset(fold_dir=os.path.join(fold_dir, "binary"))
        available_folds = self.dataset.get_available_folds()

        print(f"바이너리 접근법: {len(available_folds)}개 폴드 학습 시작")

        # 각 폴드별 모델 학습
        for fold_idx in available_folds:
            print(f"\nFold {fold_idx} 학습 중...")
            fold_data = self.dataset.load_fold_data(fold_idx)

            # 증강된 훈련 데이터 사용
            X_train = fold_data['X_train_aug']
            y_train = fold_data['y_train_aug']
            X_val = fold_data['X_val']
            y_val = fold_data['y_val']

            # E vs non-E 변환
            y_train_binary = (y_train == self.e_class).astype(int)
            y_val_binary = (y_val == self.e_class).astype(int)

            # 클래스 가중치 적용 전
            self._fit_fold_no_weights(X_train, y_train_binary, fold_idx)

            # 클래스 가중치 적용
            self._fit_fold_with_weights(X_train, y_train_binary, fold_idx)

            # 튜닝 및 클래스 가중치 적용
            if self.tune:
                self._fit_fold_tuned_with_weights(X_train, y_train_binary, fold_idx)

            # 검증 데이터로 평가
            self._evaluate_fold(X_val, y_val_binary, fold_idx)

        # 테스트 데이터 전체를 사용하여 최종 모델 학습
        print("\n최종 모델 학습 중...")
        X_test, y_test = self.dataset.load_test_data()

        # E vs non-E 변환
        y_test_binary = (y_test == self.e_class).astype(int)

        # 클래스 가중치 적용 전
        self._fit_final_no_weights(X_test, y_test_binary)

        # 클래스 가중치 적용
        self._fit_final_with_weights(X_test, y_test_binary)

        # 튜닝 및 클래스 가중치 적용
        if self.tune:
            self._fit_final_tuned_with_weights(X_test, y_test_binary)

    def _fit_fold_no_weights(self, X, y, fold_idx):
        """가중치 없이 모델 학습 (폴드별)"""
        # 고정 파라미터
        xgb_params = {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42
        }
        lgb_params = {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42,
            'verbosity': -1,
        }

        # 모델 생성
        xgb = XGBClassifier(objective='binary:logistic', **xgb_params)
        lgb = LGBMClassifier(objective='binary', **lgb_params)

        # 각 모델 별도 학습
        xgb.fit(X, y)
        lgb.fit(X, y)

        # 소프트 보팅 앙상블
        ensemble = VotingClassifier(
            estimators=[('xgb', xgb), ('lgb', lgb)],
            voting='soft'
        )
        ensemble.fit(X, y)

        # 모델 저장
        self.fold_models[fold_idx]['no_weights'] = ensemble

    def _fit_fold_with_weights(self, X, y, fold_idx):
        """클래스 가중치 적용하여 모델 학습 (폴드별)"""
        # 고정 파라미터
        xgb_params = {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42
        }
        lgb_params = {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42
        }

        # 클래스 가중치 계산
        class_weights = compute_class_weight_dict(y)
        sample_weights = np.array([class_weights[yy] for yy in y])

        # 모델 생성
        xgb = XGBClassifier(objective='binary:logistic', **xgb_params)
        lgb = LGBMClassifier(objective='binary', **lgb_params)

        # 각 모델 별도 학습 (가중치 적용)
        xgb.fit(X, y, sample_weight=sample_weights)
        lgb.fit(X, y, sample_weight=sample_weights)

        # 소프트 보팅 앙상블
        ensemble = VotingClassifier(
            estimators=[('xgb', xgb), ('lgb', lgb)],
            voting='soft'
        )
        ensemble.fit(X, y)

        # 모델 저장
        self.fold_models[fold_idx]['with_weights'] = ensemble

    def _fit_fold_tuned_with_weights(self, X, y, fold_idx):
        """튜닝 및 클래스 가중치 적용하여 모델 학습 (폴드별)"""
        # 파라미터 튜닝
        xgb_params = tune_model(X, y, "xgb_binary", self.n_trials)
        lgb_params = tune_model(X, y, "lgbm_binary", self.n_trials)

        # 클래스 가중치 계산
        class_weights = compute_class_weight_dict(y)
        sample_weights = np.array([class_weights[yy] for yy in y])

        # 모델 생성
        xgb = XGBClassifier(objective='binary:logistic', **xgb_params)
        lgb = LGBMClassifier(objective='binary', **lgb_params)

        # 각 모델 별도 학습 (가중치 적용)
        xgb.fit(X, y, sample_weight=sample_weights)
        lgb.fit(X, y, sample_weight=sample_weights)

        # 소프트 보팅 앙상블
        ensemble = VotingClassifier(
            estimators=[('xgb', xgb), ('lgb', lgb)],
            voting='soft'
        )
        ensemble.fit(X, y)

        # 모델 저장
        self.fold_models[fold_idx]['tuned_with_weights'] = ensemble

    def _evaluate_fold(self, X_val, y_val, fold_idx):
        """폴드 모델 평가"""
        print(f"Fold {fold_idx} 평가 중...")

        for weight_type, model in self.fold_models[fold_idx].items():
            # 예측
            y_pred = model.predict(X_val)

            # 성능 평가
            acc = accuracy_score(y_val, y_pred)
            precision = precision_score(y_val, y_pred)
            recall = recall_score(y_val, y_pred)
            f1 = f1_score(y_val, y_pred)

            print(f"  {weight_type}: 정확도={acc:.4f}, 정밀도={precision:.4f}, 재현율={recall:.4f}, F1={f1:.4f}")

            # 혼동행렬 시각화
            title = f"Binary Approach - Fold {fold_idx} ({weight_type})"
            save_path = os.path.join(self.output_dir, f"fold_{fold_idx}_conf_matrix_{weight_type}.png")
            plot_confusion_matrix(y_val, y_pred, ["non-E", "E"], title, save_path)

    def _fit_final_no_weights(self, X, y):
        """가중치 없이 최종 모델 학습"""
        # 고정 파라미터
        xgb_params = {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42
        }
        lgb_params = {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42
        }

        # 모델 생성
        xgb = XGBClassifier(objective='binary:logistic', **xgb_params)
        lgb = LGBMClassifier(objective='binary', **lgb_params)

        # 각 모델 별도 학습
        xgb.fit(X, y)
        lgb.fit(X, y)

        # 소프트 보팅 앙상블
        ensemble = VotingClassifier(
            estimators=[('xgb', xgb), ('lgb', lgb)],
            voting='soft'
        )
        ensemble.fit(X, y)

        # 모델 저장
        self.models['no_weights'] = ensemble

    def _fit_final_with_weights(self, X, y):
        """클래스 가중치 적용하여 최종 모델 학습"""
        # 고정 파라미터
        xgb_params = {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42
        }
        lgb_params = {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42,
            'verbosity': -1,
        }

        # 클래스 가중치 계산
        class_weights = compute_class_weight_dict(y)
        sample_weights = np.array([class_weights[yy] for yy in y])

        # 모델 생성
        xgb = XGBClassifier(objective='binary:logistic', **xgb_params)
        lgb = LGBMClassifier(objective='binary', **lgb_params)

        # 각 모델 별도 학습 (가중치 적용)
        xgb.fit(X, y, sample_weight=sample_weights)
        lgb.fit(X, y, sample_weight=sample_weights)

        # 소프트 보팅 앙상블
        ensemble = VotingClassifier(
            estimators=[('xgb', xgb), ('lgb', lgb)],
            voting='soft'
        )
        ensemble.fit(X, y)

        # 모델 저장
        self.models['with_weights'] = ensemble

    def _fit_final_tuned_with_weights(self, X, y):
        """튜닝 및 클래스 가중치 적용하여 최종 모델 학습"""
        # 파라미터 튜닝
        xgb_params = tune_model(X, y, "xgb_binary", self.n_trials)
        lgb_params = tune_model(X, y, "lgbm_binary", self.n_trials)

        # 클래스 가중치 계산
        class_weights = compute_class_weight_dict(y)
        sample_weights = np.array([class_weights[yy] for yy in y])

        # 모델 생성
        xgb = XGBClassifier(objective='binary:logistic', **xgb_params)
        lgb = LGBMClassifier(objective='binary', **lgb_params)

        # 각 모델 별도 학습 (가중치 적용)
        xgb.fit(X, y, sample_weight=sample_weights)
        lgb.fit(X, y, sample_weight=sample_weights)

        # 소프트 보팅 앙상블
        ensemble = VotingClassifier(
            estimators=[('xgb', xgb), ('lgb', lgb)],
            voting='soft'
        )
        ensemble.fit(X, y)

        # 모델 저장
        self.models['tuned_with_weights'] = ensemble

    def evaluate(self, X_test, y_test):
        """최종 모델 평가"""
        # E vs non-E 변환
        y_test_binary = (y_test == self.e_class).astype(int)

        results = {}

        for name, model in self.models.items():
            # 예측
            y_pred = model.predict(X_test)

            # 성능 평가
            acc = accuracy_score(y_test_binary, y_pred)
            precision = precision_score(y_test_binary, y_pred)
            recall = recall_score(y_test_binary, y_pred)
            f1 = f1_score(y_test_binary, y_pred)

            results[name] = {
                'accuracy': acc,
                'precision': precision,
                'recall': recall,
                'f1_weighted': f1  # 다른 접근법과 일관성을 위해 'f1_weighted'로 저장
            }

            # 혼동행렬 시각화
            title = f"Binary Approach ({name})"
            save_path = os.path.join(self.output_dir, f"conf_matrix_{name}.png")
            plot_confusion_matrix(y_test_binary, y_pred, ["non-E", "E"], title, save_path)

        return results

    def predict(self, X, threshold=0.5, model_type='tuned_with_weights'):
        """예측 수행"""
        if model_type not in self.models:
            raise ValueError(f"모델 타입 '{model_type}'이 존재하지 않습니다.")

        # 확률 예측
        proba = self.models[model_type].predict_proba(X)[:, 1]

        # 임계값 적용
        y_pred = (proba > threshold).astype(int)

        return y_pred

    def predict_proba(self, X, model_type='tuned_with_weights'):
        """확률 예측 수행"""
        if model_type not in self.models:
            raise ValueError(f"모델 타입 '{model_type}'이 존재하지 않습니다.")

        return self.models[model_type].predict_proba(X)[:, 1]

    def save_models(self):
        """모델 저장"""
        # 각 폴드별 모델 저장
        for fold_idx, fold_models in self.fold_models.items():
            fold_dir = os.path.join(self.output_dir, f"fold_{fold_idx}")
            os.makedirs(fold_dir, exist_ok=True)

            for weight_type, model in fold_models.items():
                path = os.path.join(fold_dir, f"model_{weight_type}.pkl")
                joblib.dump(model, path)

        # 최종 모델 저장
        for name, model in self.models.items():
            path = os.path.join(self.output_dir, f"model_{name}.pkl")
            joblib.dump(model, path)