"""
Two-Stage 앙상블 (E vs non-E → A/B/C/D)
10-Fold Cross Validation 사용 - 데이터 리키지 수정 버전
"""
import os
import numpy as np
import joblib
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from CardClassification.utils import compute_class_weight_dict, plot_confusion_matrix
from CardClassification.train import tune_model
from CardClassification.data import AugmentedDataset

class TwoStageEnsemble:
    """Two-Stage 앙상블 (E vs non-E → A/B/C/D)"""
    def __init__(self, e_class=4, tune=False, n_trials=50, output_dir="./results"):
        self.e_class = e_class
        self.tune = tune
        self.n_trials = n_trials
        self.output_dir = os.path.join(output_dir, "two_stage")
        os.makedirs(self.output_dir, exist_ok=True)

        # 각 폴드별 모델 저장소
        self.fold_binary_models = {}
        self.fold_multi_models = {}

        # 각 폴드별 성능 저장소
        self.fold_performances = {}

        # 최종 모델 (전체 훈련 데이터로 학습)
        self.binary_model = None
        self.multi_model = None

        self.threshold = 0.4  # E 클래스 판별 임계값

        # 데이터셋
        self.binary_dataset = None
        self.timeseries_dataset = None

    def fit(self, fold_dir):
        """10-fold 데이터에 대해 모델 학습"""
        # 데이터셋 로드
        self.binary_dataset = AugmentedDataset(fold_dir=os.path.join(fold_dir, "binary"))
        self.timeseries_dataset = AugmentedDataset(fold_dir=os.path.join(fold_dir, "timeseries"))

        binary_folds = self.binary_dataset.get_available_folds()
        timeseries_folds = self.timeseries_dataset.get_available_folds()

        # 공통 폴드만 사용
        available_folds = list(set(binary_folds) & set(timeseries_folds))

        print(f"Two-Stage 앙상블: {len(available_folds)}개 폴드 학습 시작")

        # 각 폴드별 모델 학습 및 평가
        for fold_idx in available_folds:
            print(f"\nFold {fold_idx} 학습 중...")

            # 바이너리 모델 학습 (E vs non-E)
            self._train_binary_fold(fold_idx)

            # 멀티클래스 모델 학습 (A/B/C/D)
            self._train_multi_fold(fold_idx)

            # 폴드 평가 (검증 데이터 사용)
            performance = self._evaluate_fold(fold_idx)
            self.fold_performances[fold_idx] = performance

        # 최종 모델 학습 (전체 훈련 데이터 사용)
        self._train_final_models()

    def _train_binary_fold(self, fold_idx):
        """바이너리 모델 학습 (폴드별)"""
        print(f"  바이너리 모델 학습 (E vs non-E)...")

        # 폴드 데이터 로드
        fold_data = self.binary_dataset.load_fold_data(fold_idx)

        # 훈련 데이터
        X_train = fold_data['X_train_aug']
        y_train = fold_data['y_train_aug']

        # E vs non-E로 변환
        y_binary = (y_train == self.e_class).astype(int)

        if self.tune:
            # 최적 파라미터
            xgb_params = {
                "n_estimators": 285, "max_depth": 8, "learning_rate": 0.18405678131825243,
                "subsample": 0.8382222211510186, "colsample_bytree": 0.7251844692130086,
                "reg_alpha": 0.7006303649547846, "reg_lambda": 0.12512208092101154,
                "random_state": 42
            }
            lgb_params = {
                "n_estimators": 414, "max_depth": 7, "learning_rate": 0.18871623896111128,
                "num_leaves": 30, "feature_fraction": 0.8529234025698952,
                "bagging_fraction": 0.8861231094501665, "random_state": 42,
                'verbosity': -1,
            }
        else:
            # 기본 파라미터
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
        class_weights = compute_class_weight_dict(y_binary)
        sample_weights = np.array([class_weights[yy] for yy in y_binary])

        # 모델 생성
        xgb = XGBClassifier(objective='binary:logistic', **xgb_params)
        lgb = LGBMClassifier(objective='binary', **lgb_params)

        # 각 모델 별도 학습 (가중치 적용)
        xgb.fit(X_train, y_binary, sample_weight=sample_weights)
        lgb.fit(X_train, y_binary, sample_weight=sample_weights)

        # 모델 저장
        self.fold_binary_models[fold_idx] = {
            'xgb': xgb,
            'lgb': lgb
        }

    def _train_multi_fold(self, fold_idx):
        """멀티클래스 모델 학습 (폴드별)"""
        print(f"  멀티클래스 모델 학습 (A/B/C/D)...")

        # 폴드 데이터 로드
        fold_data = self.timeseries_dataset.load_fold_data(fold_idx)

        # 훈련 데이터
        X_train = fold_data['X_train_aug']
        y_train = fold_data['y_train_aug']

        # E 클래스 제외
        mask = (y_train != self.e_class)
        X_train_filtered = X_train[mask]
        y_train_filtered = y_train[mask]

        if self.tune:
            # 파라미터 튜닝
            xgb_params = tune_model(X_train_filtered, y_train_filtered, "xgb", self.n_trials)
            lgb_params = tune_model(X_train_filtered, y_train_filtered, "lgbm", self.n_trials)
        else:
            # 기본 파라미터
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
        class_weights = compute_class_weight_dict(y_train_filtered)
        sample_weights = np.array([class_weights[yy] for yy in y_train_filtered])

        # 모델 생성
        xgb = XGBClassifier(objective='multi:softprob', **xgb_params)
        lgb = LGBMClassifier(objective='multiclass', **lgb_params)

        # 각 모델 별도 학습 (가중치 적용)
        xgb.fit(X_train_filtered, y_train_filtered, sample_weight=sample_weights)
        lgb.fit(X_train_filtered, y_train_filtered, sample_weight=sample_weights)

        # 모델 저장
        self.fold_multi_models[fold_idx] = {
            'xgb': xgb,
            'lgb': lgb
        }

    def _evaluate_fold(self, fold_idx):
        """폴드 평가 (검증 데이터 사용)"""
        print(f"  Fold {fold_idx} 평가 중...")

        # 검증 데이터 로드
        binary_data = self.binary_dataset.load_fold_data(fold_idx)
        timeseries_data = self.timeseries_dataset.load_fold_data(fold_idx)

        X_val_binary = binary_data['X_val']
        X_val_ts = timeseries_data['X_val']
        y_val = binary_data['y_val']  # 원래 레이블

        # 바이너리 모델로 E vs non-E 예측
        binary_models = self.fold_binary_models[fold_idx]
        xgb_pred = binary_models['xgb'].predict_proba(X_val_binary)[:, 1]
        lgb_pred = binary_models['lgb'].predict_proba(X_val_binary)[:, 1]

        # 평균 확률
        bin_proba = (xgb_pred + lgb_pred) / 2
        is_e = bin_proba > self.threshold

        # 결과 초기화 (기본값 E)
        y_pred = np.full(len(X_val_binary), self.e_class)

        # non-E인 경우 멀티클래스 모델로 예측
        if np.any(~is_e):
            multi_models = self.fold_multi_models[fold_idx]

            # XGBoost와 LightGBM 예측
            xgb_multi_pred = multi_models['xgb'].predict_proba(X_val_ts[~is_e])
            lgb_multi_pred = multi_models['lgb'].predict_proba(X_val_ts[~is_e])

            # 평균 확률
            multi_proba = (xgb_multi_pred + lgb_multi_pred) / 2
            multi_pred = np.argmax(multi_proba, axis=1)

            # 결과 업데이트
            y_pred[~is_e] = multi_pred

        # 성능 평가
        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred, average='weighted')

        print(f"    정확도={acc:.4f}, F1={f1:.4f}")

        # 혼동행렬 시각화
        title = f"Two-Stage Ensemble - Fold {fold_idx}"
        save_path = os.path.join(self.output_dir, f"fold_{fold_idx}_conf_matrix.png")
        plot_confusion_matrix(y_val, y_pred, ["A", "B", "C", "D", "E"], title, save_path)

        return {
            'accuracy': acc,
            'f1_weighted': f1,
            'predictions': y_pred,
            'true_labels': y_val
        }

    def _train_final_models(self):
        """최종 모델 학습 (전체 훈련 데이터 사용)"""
        print("\n최종 모델 학습 중...")

        # 모든 폴드의 훈련 데이터 수집
        all_X_train_binary = []
        all_y_train_binary = []
        all_X_train_ts = []
        all_y_train_ts = []

        available_folds = list(self.fold_binary_models.keys())

        for fold_idx in available_folds:
            # 바이너리 데이터
            binary_data = self.binary_dataset.load_fold_data(fold_idx)
            all_X_train_binary.append(binary_data['X_train_aug'])
            all_y_train_binary.append(binary_data['y_train_aug'])

            # 타임시리즈 데이터
            ts_data = self.timeseries_dataset.load_fold_data(fold_idx)
            all_X_train_ts.append(ts_data['X_train_aug'])
            all_y_train_ts.append(ts_data['y_train_aug'])

        # 데이터 병합
        X_train_binary = np.vstack(all_X_train_binary)
        y_train_binary = np.hstack(all_y_train_binary)
        X_train_ts = np.vstack(all_X_train_ts)
        y_train_ts = np.hstack(all_y_train_ts)

        # 바이너리 모델 학습 (E vs non-E)
        print("  최종 바이너리 모델 학습 (E vs non-E)...")

        y_binary = (y_train_binary == self.e_class).astype(int)

        if self.tune:
            # 최적 파라미터
            xgb_params = {
                "n_estimators": 285, "max_depth": 8, "learning_rate": 0.18405678131825243,
                "subsample": 0.8382222211510186, "colsample_bytree": 0.7251844692130086,
                "reg_alpha": 0.7006303649547846, "reg_lambda": 0.12512208092101154,
                "random_state": 42
            }
            lgb_params = {
                "n_estimators": 414, "max_depth": 7, "learning_rate": 0.18871623896111128,
                "num_leaves": 30, "feature_fraction": 0.8529234025698952,
                "bagging_fraction": 0.8861231094501665, "random_state": 42,
                'verbosity': -1,
            }
        else:
            # 기본 파라미터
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
        class_weights = compute_class_weight_dict(y_binary)
        sample_weights = np.array([class_weights[yy] for yy in y_binary])

        # 모델 생성
        xgb_bin = XGBClassifier(objective='binary:logistic', **xgb_params)
        lgb_bin = LGBMClassifier(objective='binary', **lgb_params)

        # 각 모델 별도 학습 (가중치 적용)
        xgb_bin.fit(X_train_binary, y_binary, sample_weight=sample_weights)
        lgb_bin.fit(X_train_binary, y_binary, sample_weight=sample_weights)

        # 소프트 보팅 앙상블
        self.binary_model = VotingClassifier(
            estimators=[('xgb', xgb_bin), ('lgb', lgb_bin)],
            voting='soft'
        )
        self.binary_model.fit(X_train_binary, y_binary)

        # 멀티클래스 모델 학습 (A/B/C/D)
        print("  최종 멀티클래스 모델 학습 (A/B/C/D)...")

        # E 클래스 제외
        mask = (y_train_ts != self.e_class)
        X_train_ts_filtered = X_train_ts[mask]
        y_train_ts_filtered = y_train_ts[mask]

        if self.tune:
            # 파라미터 튜닝
            xgb_params = tune_model(X_train_ts_filtered, y_train_ts_filtered, "xgb", self.n_trials)
            lgb_params = tune_model(X_train_ts_filtered, y_train_ts_filtered, "lgbm", self.n_trials)
        else:
            # 기본 파라미터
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
        class_weights = compute_class_weight_dict(y_train_ts_filtered)
        sample_weights = np.array([class_weights[yy] for yy in y_train_ts_filtered])

        # 모델 생성
        xgb_multi = XGBClassifier(objective='multi:softprob', **xgb_params)
        lgb_multi = LGBMClassifier(objective='multiclass', **lgb_params)

        # 각 모델 별도 학습 (가중치 적용)
        xgb_multi.fit(X_train_ts_filtered, y_train_ts_filtered, sample_weight=sample_weights)
        lgb_multi.fit(X_train_ts_filtered, y_train_ts_filtered, sample_weight=sample_weights)

        # 소프트 보팅 앙상블
        self.multi_model = VotingClassifier(
            estimators=[('xgb', xgb_multi), ('lgb', lgb_multi)],
            voting='soft'
        )
        self.multi_model.fit(X_train_ts_filtered, y_train_ts_filtered)

    def evaluate(self):
        """Cross-Validation 결과 종합 평가"""
        print("\nCross-Validation 결과 종합...")

        fold_accuracies = []
        fold_f1_scores = []

        for fold_idx, performance in self.fold_performances.items():
            fold_accuracies.append(performance['accuracy'])
            fold_f1_scores.append(performance['f1_weighted'])

        # 평균 및 표준편차 계산
        mean_acc = np.mean(fold_accuracies)
        std_acc = np.std(fold_accuracies)
        mean_f1 = np.mean(fold_f1_scores)
        std_f1 = np.std(fold_f1_scores)

        print(f"  평균 정확도: {mean_acc:.4f} ± {std_acc:.4f}")
        print(f"  평균 F1 점수: {mean_f1:.4f} ± {std_f1:.4f}")

        # 전체 CV 결과를 합쳐서 혼동행렬 생성
        all_true_labels = []
        all_predictions = []

        for performance in self.fold_performances.values():
            all_true_labels.extend(performance['true_labels'])
            all_predictions.extend(performance['predictions'])

        # 전체 혼동행렬 시각화
        title = "Two-Stage Ensemble - Cross Validation Results"
        save_path = os.path.join(self.output_dir, "cv_conf_matrix.png")
        plot_confusion_matrix(
            np.array(all_true_labels),
            np.array(all_predictions),
            ["A", "B", "C", "D", "E"],
            title,
            save_path
        )

        return {
            'cv_accuracy_mean': mean_acc,
            'cv_accuracy_std': std_acc,
            'cv_f1_mean': mean_f1,
            'cv_f1_std': std_f1,
            'fold_results': self.fold_performances
        }

    def predict_on_test(self, X_bin_test, X_ts_test):
        """테스트 데이터에 대한 예측 (리키지 없는 최종 예측)"""
        if self.binary_model is None or self.multi_model is None:
            raise ValueError("모델이 학습되지 않았습니다. fit() 메서드를 먼저 실행하세요.")

        # 바이너리 예측 (E vs non-E)
        bin_proba = self.binary_model.predict_proba(X_bin_test)[:, 1]
        is_e = bin_proba > self.threshold

        # 결과 초기화 (기본값 E)
        results = np.full(len(X_bin_test), self.e_class)

        # non-E인 경우 멀티클래스 모델로 예측
        if np.any(~is_e):
            multi_pred = self.multi_model.predict(X_ts_test[~is_e])
            results[~is_e] = multi_pred

        return results

    def predict(self, X_bin, X_ts):
        """일반적인 예측 메서드 (하위 호환성)"""
        return self.predict_on_test(X_bin, X_ts)

    def save_models(self):
        """모델 저장"""
        # 각 폴드별 모델 저장
        for fold_idx, models in self.fold_binary_models.items():
            fold_dir = os.path.join(self.output_dir, f"fold_{fold_idx}")
            os.makedirs(fold_dir, exist_ok=True)

            for model_name, model in models.items():
                path = os.path.join(fold_dir, f"binary_{model_name}.pkl")
                joblib.dump(model, path)

        for fold_idx, models in self.fold_multi_models.items():
            fold_dir = os.path.join(self.output_dir, f"fold_{fold_idx}")
            os.makedirs(fold_dir, exist_ok=True)

            for model_name, model in models.items():
                path = os.path.join(fold_dir, f"multi_{model_name}.pkl")
                joblib.dump(model, path)

        # 최종 모델 저장 (전체 훈련 데이터로 학습된 모델)
        if self.binary_model is not None:
            joblib.dump(self.binary_model, os.path.join(self.output_dir, "final_binary_model.pkl"))
        if self.multi_model is not None:
            joblib.dump(self.multi_model, os.path.join(self.output_dir, "final_multi_model.pkl"))

        # CV 결과 저장
        import json
        cv_results = self.evaluate()
        with open(os.path.join(self.output_dir, "cv_results.json"), 'w') as f:
            # numpy 타입을 JSON 직렬화 가능하도록 변환
            serializable_results = {}
            for key, value in cv_results.items():
                if key == 'fold_results':
                    serializable_results[key] = {
                        str(fold): {
                            'accuracy': float(perf['accuracy']),
                            'f1_weighted': float(perf['f1_weighted'])
                        }
                        for fold, perf in value.items()
                    }
                else:
                    serializable_results[key] = float(value)

            json.dump(serializable_results, f, indent=2)