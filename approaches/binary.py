"""
바이너리 접근법 (E vs non-E) - 소프트 보팅 앙상블
10-Fold Cross Validation 사용 - 데이터 리키지 수정 버전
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
from CardClassification.data import AugmentedDataset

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

        # 각 폴드별 성능 저장소
        self.fold_performances = {}

        # 최종 모델 (전체 훈련 데이터로 학습)
        self.models = {}

    def fit(self, fold_dir):
        """10-fold 데이터에 대해 모델 학습"""
        # 데이터셋 로드
        self.dataset = AugmentedDataset(fold_dir=os.path.join(fold_dir, "binary"))
        available_folds = self.dataset.get_available_folds()

        print(f"바이너리 접근법: {len(available_folds)}개 폴드 학습 시작")

        # 각 폴드별 모델 학습 및 평가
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

            # 폴드 평가 (검증 데이터 사용)
            performance = self._evaluate_fold(X_val, y_val_binary, fold_idx)
            self.fold_performances[fold_idx] = performance

        # 최종 모델 학습 (전체 훈련 데이터 사용)
        self._train_final_models()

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
        """폴드 평가 (검증 데이터 사용)"""
        print(f"Fold {fold_idx} 평가 중...")

        fold_performance = {}

        for weight_type, model in self.fold_models[fold_idx].items():
            # 예측
            y_pred = model.predict(X_val)

            # 성능 평가
            acc = accuracy_score(y_val, y_pred)
            precision = precision_score(y_val, y_pred)
            recall = recall_score(y_val, y_pred)
            f1 = f1_score(y_val, y_pred)

            print(f"  {weight_type}: 정확도={acc:.4f}, 정밀도={precision:.4f}, 재현율={recall:.4f}, F1={f1:.4f}")

            fold_performance[weight_type] = {
                'accuracy': acc,
                'precision': precision,
                'recall': recall,
                'f1_weighted': f1,
                'predictions': y_pred,
                'true_labels': y_val
            }

            # 혼동행렬 시각화
            title = f"Binary Approach - Fold {fold_idx} ({weight_type})"
            save_path = os.path.join(self.output_dir, f"fold_{fold_idx}_conf_matrix_{weight_type}.png")
            plot_confusion_matrix(y_val, y_pred, ["non-E", "E"], title, save_path)

        return fold_performance

    def _train_final_models(self):
        """최종 모델 학습 (전체 훈련 데이터 사용)"""
        print("\n최종 모델 학습 중...")

        # 모든 폴드의 훈련 데이터 수집
        all_X_train = []
        all_y_train = []

        available_folds = list(self.fold_models.keys())

        for fold_idx in available_folds:
            fold_data = self.dataset.load_fold_data(fold_idx)
            all_X_train.append(fold_data['X_train_aug'])
            all_y_train.append(fold_data['y_train_aug'])

        # 데이터 병합
        X_train = np.vstack(all_X_train)
        y_train = np.hstack(all_y_train)

        # E vs non-E 변환
        y_train_binary = (y_train == self.e_class).astype(int)

        # 클래스 가중치 적용 전
        self._fit_final_no_weights(X_train, y_train_binary)

        # 클래스 가중치 적용
        self._fit_final_with_weights(X_train, y_train_binary)

        # 튜닝 및 클래스 가중치 적용
        if self.tune:
            self._fit_final_tuned_with_weights(X_train, y_train_binary)

    def _fit_final_no_weights(self, X, y):
        """가중치 없이 최종 모델 학습"""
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

    def evaluate(self):
        """Cross-Validation 결과 종합 평가"""
        print("\nCross-Validation 결과 종합...")

        results = {}

        for weight_type in ['no_weights', 'with_weights'] + (['tuned_with_weights'] if self.tune else []):
            fold_accuracies = []
            fold_precisions = []
            fold_recalls = []
            fold_f1_scores = []

            all_true_labels = []
            all_predictions = []

            for fold_idx, fold_performance in self.fold_performances.items():
                if weight_type in fold_performance:
                    perf = fold_performance[weight_type]
                    fold_accuracies.append(perf['accuracy'])
                    fold_precisions.append(perf['precision'])
                    fold_recalls.append(perf['recall'])
                    fold_f1_scores.append(perf['f1_weighted'])

                    all_true_labels.extend(perf['true_labels'])
                    all_predictions.extend(perf['predictions'])

            if fold_accuracies:  # 해당 weight_type의 결과가 있는 경우만
                # 평균 및 표준편차 계산
                mean_acc = np.mean(fold_accuracies)
                std_acc = np.std(fold_accuracies)
                mean_precision = np.mean(fold_precisions)
                std_precision = np.std(fold_precisions)
                mean_recall = np.mean(fold_recalls)
                std_recall = np.std(fold_recalls)
                mean_f1 = np.mean(fold_f1_scores)
                std_f1 = np.std(fold_f1_scores)

                print(f"\n{weight_type} 결과:")
                print(f"  평균 정확도: {mean_acc:.4f} ± {std_acc:.4f}")
                print(f"  평균 정밀도: {mean_precision:.4f} ± {std_precision:.4f}")
                print(f"  평균 재현율: {mean_recall:.4f} ± {std_recall:.4f}")
                print(f"  평균 F1 점수: {mean_f1:.4f} ± {std_f1:.4f}")

                results[weight_type] = {
                    'accuracy': mean_acc,
                    'precision': mean_precision,
                    'recall': mean_recall,
                    'f1_weighted': mean_f1,
                    'cv_accuracy_mean': mean_acc,
                    'cv_accuracy_std': std_acc,
                    'cv_precision_mean': mean_precision,
                    'cv_precision_std': std_precision,
                    'cv_recall_mean': mean_recall,
                    'cv_recall_std': std_recall,
                    'cv_f1_mean': mean_f1,
                    'cv_f1_std': std_f1
                }

                # 전체 혼동행렬 시각화
                title = f"Binary Approach - CV Results ({weight_type})"
                save_path = os.path.join(self.output_dir, f"cv_conf_matrix_{weight_type}.png")
                plot_confusion_matrix(
                    np.array(all_true_labels),
                    np.array(all_predictions),
                    ["non-E", "E"],
                    title,
                    save_path
                )

        return results

    def predict_on_test(self, X_test, model_type='tuned_with_weights', threshold=0.5):
        """테스트 데이터에 대한 예측 (리키지 없는 최종 예측)"""
        if model_type not in self.models:
            raise ValueError(f"모델 타입 '{model_type}'이 존재하지 않습니다.")

        # 확률 예측
        proba = self.models[model_type].predict_proba(X_test)[:, 1]

        # 임계값 적용
        y_pred = (proba > threshold).astype(int)

        return y_pred

    def predict(self, X, threshold=0.5, model_type='tuned_with_weights'):
        """일반적인 예측 메서드 (하위 호환성)"""
        return self.predict_on_test(X, model_type, threshold)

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

        # 최종 모델 저장 (전체 훈련 데이터로 학습된 모델)
        for name, model in self.models.items():
            path = os.path.join(self.output_dir, f"final_model_{name}.pkl")
            joblib.dump(model, path)

        # CV 결과 저장
        import json
        cv_results = self.evaluate()
        with open(os.path.join(self.output_dir, "cv_results.json"), 'w') as f:
            # numpy 타입을 JSON 직렬화 가능하도록 변환
            serializable_results = {}
            for weight_type, result in cv_results.items():
                serializable_results[weight_type] = {
                    k: float(v) for k, v in result.items()
                }

            json.dump(serializable_results, f, indent=2)