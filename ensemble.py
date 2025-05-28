import os
import sys
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    VotingClassifier, AdaBoostClassifier, BaggingClassifier,
    StackingClassifier, ExtraTreesClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import classification_report, f1_score, accuracy_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from CardClassification.utils import set_seed, compute_class_weight_dict
from CardClassification.data import Dataset, AugmentedDataset
from collections import Counter
import warnings

warnings.filterwarnings('ignore')


def parse_args():
    parser = argparse.ArgumentParser(description='Complete Ensemble Methods Comparison')

    # 데이터 설정
    parser.add_argument('--use_augmented', action='store_true', default=True,
                        help='Use augmented test data')
    parser.add_argument('--csv_path', type=str,
                        default="CardClassification/dataset/final_train.csv",
                        help='Path to original CSV file')
    parser.add_argument('--fold_dir', type=str,
                        default="./CardClassification/fold_datasets",
                        help='Path to augmented fold datasets')

    # 모델 설정
    parser.add_argument('--model_dir', type=str, default="./outputs",
                        help='Directory containing trained models')
    parser.add_argument('--n_folds', type=int, default=10,
                        help='Number of folds used in training')
    parser.add_argument('--models', nargs='+',
                        default=["xgb", "lgbm", "cat"],
                        help='Model types to ensemble')

    # 앙상블 기법 선택
    parser.add_argument('--ensemble_methods', nargs='+',
                        default=["soft_voting", "hard_voting", "stacking", "adaboost", "bagging", "weighted_voting"],
                        help='Ensemble methods to compare')

    # 출력 설정
    parser.add_argument('--save_results', action='store_true', default=True,
                        help='Save detailed results to CSV')
    parser.add_argument('--save_models', action='store_true', default=True,
                        help='Save newly trained ensemble models')
    parser.add_argument('--output_dir', type=str, default="./ensemble_results",
                        help='Output directory for results and models')

    return parser.parse_args()


class ComprehensiveEnsemble:
    """포괄적인 앙상블 기법 구현 클래스"""

    def __init__(self, fold_dir, model_dir, model_types, n_folds):
        self.fold_dir = fold_dir
        self.model_dir = model_dir
        self.model_types = model_types
        self.n_folds = n_folds
        self.ads = AugmentedDataset(fold_dir=fold_dir)
        self.results = {}
        self.trained_models = {}  # 새로 학습한 모델들 저장

    def load_pretrained_models(self):
        """사전 훈련된 모델들 로드"""
        print("📦 사전 훈련된 모델 로드 중...")

        estimators = []
        missing_models = []

        for model_type in self.model_types:
            for fold in range(1, self.n_folds + 1):
                model_path = os.path.join(self.model_dir, f"{model_type}_fold{fold}.pkl")

                if os.path.exists(model_path):
                    try:
                        model = joblib.load(model_path)
                        estimators.append((f"{model_type}_fold{fold}", model))
                    except Exception as e:
                        print(f"❌ {model_type}_fold{fold} 로드 실패: {e}")
                        missing_models.append(model_path)
                else:
                    missing_models.append(model_path)

        print(f"✅ {len(estimators)}개 모델 로드 완료")
        if missing_models:
            print(f"⚠️ {len(missing_models)}개 모델 누락")

        return estimators, missing_models

    def soft_voting_ensemble(self, X_test, y_test):
        """소프트 보팅 앙상블"""
        print("\n🔮 Soft Voting Ensemble")

        estimators, _ = self.load_pretrained_models()
        if not estimators:
            return None

        probas = []
        for name, model in estimators:
            try:
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X_test)
                    probas.append(proba)
            except Exception as e:
                print(f"❌ {name} 예측 실패: {e}")

        if not probas:
            return None

        avg_proba = np.mean(probas, axis=0)
        y_pred = np.argmax(avg_proba, axis=1)

        return self._evaluate_predictions(y_test, y_pred, "Soft Voting")

    def hard_voting_ensemble(self, X_test, y_test):
        """하드 보팅 앙상블"""
        print("\n🗳️ Hard Voting Ensemble")

        estimators, _ = self.load_pretrained_models()
        if not estimators:
            return None

        predictions = []
        for name, model in estimators:
            try:
                pred = model.predict(X_test)
                predictions.append(pred)
            except Exception as e:
                print(f"❌ {name} 예측 실패: {e}")

        if not predictions:
            return None

        predictions = np.array(predictions)
        y_pred = np.apply_along_axis(
            lambda x: np.bincount(x).argmax(), axis=0, arr=predictions
        )

        return self._evaluate_predictions(y_test, y_pred, "Hard Voting")

    def weighted_voting_ensemble(self, X_test, y_test):
        """가중치 기반 보팅 앙상블"""
        print("\n⚖️ Weighted Voting Ensemble")

        estimators, _ = self.load_pretrained_models()
        if not estimators:
            return None

        # 각 모델의 개별 성능 기반 가중치 계산
        weights = self._calculate_model_weights(X_test, y_test, estimators)

        probas = []
        valid_weights = []

        for i, (name, model) in enumerate(estimators):
            try:
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X_test)
                    probas.append(proba)
                    valid_weights.append(weights[i])
            except Exception as e:
                print(f"❌ {name} 예측 실패: {e}")

        if not probas:
            return None

        # 가중치 정규화
        valid_weights = np.array(valid_weights)
        valid_weights = valid_weights / np.sum(valid_weights)

        # 가중 평균 계산
        weighted_proba = np.average(probas, axis=0, weights=valid_weights)
        y_pred = np.argmax(weighted_proba, axis=1)

        print(f"📊 모델 가중치: {dict(zip([name for name, _ in estimators[:len(valid_weights)]], valid_weights))}")

        return self._evaluate_predictions(y_test, y_pred, "Weighted Voting")

    def stacking_ensemble(self, fold_num=1):
        """스태킹 앙상블 - 메타 모델 학습"""
        print("\n🏗️ Stacking Ensemble")

        # 폴드 데이터 로드
        fold_data = self.ads.load_fold_data(fold_num)
        X_train = fold_data['X_train_aug']
        y_train = fold_data['y_train_aug']
        X_val = fold_data['X_val']
        y_val = fold_data['y_val']

        # 테스트 데이터 로드
        X_test, y_test = self.ads.load_test_data()

        # 베이스 모델들 정의
        base_models = [
            ('xgb', XGBClassifier(
                n_estimators=100, max_depth=5, learning_rate=0.1,
                objective="multi:softprob", eval_metric="mlogloss",
                use_label_encoder=False, random_state=42
            )),
            ('lgbm', LGBMClassifier(
                n_estimators=100, max_depth=5, learning_rate=0.1,
                random_state=42
            )),
            ('cat', CatBoostClassifier(
                iterations=100, depth=5, learning_rate=0.1,
                loss_function="MultiClass", verbose=False, random_state=42
            ))
        ]

        # 메타 모델 정의
        meta_model = LogisticRegression(random_state=42, max_iter=1000)

        # 스태킹 분류기 생성
        stacking_clf = StackingClassifier(
            estimators=base_models,
            final_estimator=meta_model,
            cv=3,
            stack_method='predict_proba',
            n_jobs=-1
        )

        # 학습
        print("🔄 스태킹 모델 학습 중...")
        stacking_clf.fit(X_train, y_train)

        # 모델 저장
        self.trained_models['stacking'] = stacking_clf

        # 예측
        y_pred = stacking_clf.predict(X_test)

        return self._evaluate_predictions(y_test, y_pred, "Stacking")

    def adaboost_ensemble(self, fold_num=1):
        """AdaBoost 앙상블"""
        print("\n🚀 AdaBoost Ensemble")

        # 폴드 데이터 로드
        fold_data = self.ads.load_fold_data(fold_num)
        X_train = fold_data['X_train_aug']
        y_train = fold_data['y_train_aug']

        # 테스트 데이터 로드
        X_test, y_test = self.ads.load_test_data()

        # 클래스 가중치 계산
        class_weights = compute_class_weight_dict(y_train)

        # AdaBoost 분류기 (다중 클래스용 SAMME 알고리즘 사용)
        ada_clf = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3, random_state=42),
            n_estimators=100,
            learning_rate=1.0,
            algorithm='SAMME',
            random_state=42
        )

        # 학습
        print("🔄 AdaBoost 모델 학습 중...")

        # 샘플 가중치 적용
        sample_weights = np.array([class_weights[y_] for y_ in y_train])
        ada_clf.fit(X_train, y_train, sample_weight=sample_weights)

        # 모델 저장
        self.trained_models['adaboost'] = ada_clf

        # 예측
        y_pred = ada_clf.predict(X_test)

        return self._evaluate_predictions(y_test, y_pred, "AdaBoost")

    def bagging_ensemble(self, fold_num=1):
        """배깅 앙상블"""
        print("\n🛍️ Bagging Ensemble")

        # 폴드 데이터 로드
        fold_data = self.ads.load_fold_data(fold_num)
        X_train = fold_data['X_train_aug']
        y_train = fold_data['y_train_aug']

        # 테스트 데이터 로드
        X_test, y_test = self.ads.load_test_data()

        # 배깅 분류기 (XGBoost 베이스)
        bagging_clf = BaggingClassifier(
            estimator=XGBClassifier(
                max_depth=5, learning_rate=0.1, n_estimators=50,
                objective="multi:softprob", eval_metric="mlogloss",
                use_label_encoder=False, random_state=42
            ),
            n_estimators=10,
            random_state=42,
            n_jobs=-1
        )

        # 학습
        print("🔄 Bagging 모델 학습 중...")
        bagging_clf.fit(X_train, y_train)

        # 모델 저장
        self.trained_models['bagging'] = bagging_clf

        # 예측
        y_pred = bagging_clf.predict(X_test)

        return self._evaluate_predictions(y_test, y_pred, "Bagging")

    def extra_trees_ensemble(self, fold_num=1):
        """Extra Trees 앙상블"""
        print("\n🌲 Extra Trees Ensemble")

        # 폴드 데이터 로드
        fold_data = self.ads.load_fold_data(fold_num)
        X_train = fold_data['X_train_aug']
        y_train = fold_data['y_train_aug']

        # 테스트 데이터 로드
        X_test, y_test = self.ads.load_test_data()

        # 클래스 가중치 계산
        class_weights = compute_class_weight_dict(y_train)

        # Extra Trees 분류기
        extra_trees_clf = ExtraTreesClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight=class_weights,
            random_state=42,
            n_jobs=-1
        )

        # 학습
        print("🔄 Extra Trees 모델 학습 중...")
        extra_trees_clf.fit(X_train, y_train)

        # 모델 저장
        self.trained_models['extra_trees'] = extra_trees_clf

        # 예측
        y_pred = extra_trees_clf.predict(X_test)

        return self._evaluate_predictions(y_test, y_pred, "Extra Trees")

    def dynamic_ensemble(self, X_test, y_test):
        """동적 앙상블 - 성능 기반 모델 선택"""
        print("\n🎯 Dynamic Ensemble")

        estimators, _ = self.load_pretrained_models()
        if not estimators:
            return None

        # 각 모델의 성능 평가 (일부 데이터로)
        sample_size = min(1000, len(X_test))
        sample_indices = np.random.choice(len(X_test), sample_size, replace=False)
        X_sample = X_test[sample_indices]
        y_sample = y_test[sample_indices]

        model_performances = {}

        for name, model in estimators:
            try:
                y_pred_sample = model.predict(X_sample)
                f1 = f1_score(y_sample, y_pred_sample, average='macro')
                model_performances[name] = f1
            except Exception as e:
                print(f"❌ {name} 성능 평가 실패: {e}")
                model_performances[name] = 0.0

        # 상위 성능 모델들만 선택 (상위 70%)
        sorted_models = sorted(model_performances.items(), key=lambda x: x[1], reverse=True)
        top_models_count = max(1, int(len(sorted_models) * 0.7))
        selected_models = sorted_models[:top_models_count]

        print(f"📊 선택된 모델: {len(selected_models)}개")
        for name, score in selected_models[:5]:
            print(f"   {name}: {score:.4f}")

        # 선택된 모델들로 소프트 보팅
        probas = []
        weights = []

        for name, score in selected_models:
            model = next(model for model_name, model in estimators if model_name == name)
            try:
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X_test)
                    probas.append(proba)
                    weights.append(score)
            except Exception as e:
                print(f"❌ {name} 예측 실패: {e}")

        if not probas:
            return None

        # 성능 가중 평균
        weights = np.array(weights)
        weights = weights / np.sum(weights)

        weighted_proba = np.average(probas, axis=0, weights=weights)
        y_pred = np.argmax(weighted_proba, axis=1)

        return self._evaluate_predictions(y_test, y_pred, "Dynamic Ensemble")

    def _calculate_model_weights(self, X_test, y_test, estimators):
        """모델별 가중치 계산 (일부 데이터로 성능 평가)"""
        sample_size = min(500, len(X_test))
        sample_indices = np.random.choice(len(X_test), sample_size, replace=False)
        X_sample = X_test[sample_indices]
        y_sample = y_test[sample_indices]

        weights = []
        for name, model in estimators:
            try:
                y_pred = model.predict(X_sample)
                f1 = f1_score(y_sample, y_pred, average='macro')
                weights.append(max(f1, 0.1))  # 최소 가중치 0.1
            except:
                weights.append(0.1)

        return weights

    def _evaluate_predictions(self, y_true, y_pred, method_name):
        """예측 결과 평가"""
        acc = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro')
        f1_weighted = f1_score(y_true, y_pred, average='weighted')

        result = {
            'method': method_name,
            'accuracy': acc,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'y_true': y_true,
            'y_pred': y_pred
        }

        print(f"✅ {method_name} 결과:")
        print(f"   Accuracy: {acc:.4f}")
        print(f"   F1 (macro): {f1_macro:.4f}")
        print(f"   F1 (weighted): {f1_weighted:.4f}")

        return result

    def compare_all_methods(self, ensemble_methods):
        """모든 앙상블 기법 비교"""
        print("\n" + "=" * 80)
        print("🏆 COMPREHENSIVE ENSEMBLE COMPARISON")
        print("=" * 80)

        # 테스트 데이터 로드
        X_test, y_test = self.ads.load_test_data()

        results = {}

        for method in ensemble_methods:
            print(f"\n{'=' * 20} {method.upper()} {'=' * 20}")

            try:
                if method == "soft_voting":
                    result = self.soft_voting_ensemble(X_test, y_test)
                elif method == "hard_voting":
                    result = self.hard_voting_ensemble(X_test, y_test)
                elif method == "weighted_voting":
                    result = self.weighted_voting_ensemble(X_test, y_test)
                elif method == "stacking":
                    result = self.stacking_ensemble()
                elif method == "adaboost":
                    result = self.adaboost_ensemble()
                elif method == "bagging":
                    result = self.bagging_ensemble()
                elif method == "extra_trees":
                    result = self.extra_trees_ensemble()
                elif method == "dynamic":
                    result = self.dynamic_ensemble(X_test, y_test)
                else:
                    print(f"❌ 지원하지 않는 방법: {method}")
                    continue

                if result:
                    results[method] = result
                    self.results[method] = result

            except Exception as e:
                print(f"❌ {method} 실행 중 오류: {e}")
                continue

        # 결과 요약
        self._print_comparison_summary(results)

        return results

    def _print_comparison_summary(self, results):
        """비교 결과 요약 출력"""
        if not results:
            print("❌ 비교할 결과가 없습니다.")
            return

        print("\n" + "=" * 80)
        print("📊 ENSEMBLE METHODS COMPARISON SUMMARY")
        print("=" * 80)

        # 결과 테이블 생성
        comparison_data = []
        for method, result in results.items():
            comparison_data.append({
                'Method': method.replace('_', ' ').title(),
                'Accuracy': f"{result['accuracy']:.4f}",
                'F1 (Macro)': f"{result['f1_macro']:.4f}",
                'F1 (Weighted)': f"{result['f1_weighted']:.4f}"
            })

        df_comparison = pd.DataFrame(comparison_data)
        print(df_comparison.to_string(index=False))

        # 최고 성능 방법 찾기
        best_accuracy = max(results.items(), key=lambda x: x[1]['accuracy'])
        best_f1_macro = max(results.items(), key=lambda x: x[1]['f1_macro'])
        best_f1_weighted = max(results.items(), key=lambda x: x[1]['f1_weighted'])

        print("\n🏆 BEST PERFORMANCE:")
        print(f"   Accuracy: {best_accuracy[0]} ({best_accuracy[1]['accuracy']:.4f})")
        print(f"   F1 (Macro): {best_f1_macro[0]} ({best_f1_macro[1]['f1_macro']:.4f})")
        print(f"   F1 (Weighted): {best_f1_weighted[0]} ({best_f1_weighted[1]['f1_weighted']:.4f})")

        return df_comparison

    def save_trained_models(self, output_dir="./ensemble_models"):
        """새로 학습한 앙상블 모델들 저장"""
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n💾 새로 학습한 앙상블 모델 저장 중... ({output_dir})")

        saved_models = []
        for model_name, model in self.trained_models.items():
            try:
                model_path = os.path.join(output_dir, f"{model_name}_ensemble.pkl")
                joblib.dump(model, model_path)
                saved_models.append(model_name)
                print(f"✅ {model_name} 모델 저장: {model_path}")
            except Exception as e:
                print(f"❌ {model_name} 모델 저장 실패: {e}")

        # 모델 정보 메타데이터 저장
        model_info = {
            'saved_models': saved_models,
            'model_types': list(self.trained_models.keys()),
            'save_time': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'fold_dir': self.fold_dir,
            'n_folds': self.n_folds
        }

        info_path = os.path.join(output_dir, 'ensemble_models_info.pkl')
        with open(info_path, 'wb') as f:
            joblib.dump(model_info, f)

        print(f"📋 모델 정보 저장: {info_path}")
        print(f"✅ 총 {len(saved_models)}개 앙상블 모델 저장 완료")

        return saved_models

    def load_trained_models(self, model_dir="./ensemble_models"):
        """저장된 앙상블 모델들 로드"""
        print(f"\n📦 저장된 앙상블 모델 로드 중... ({model_dir})")

        if not os.path.exists(model_dir):
            print(f"❌ 모델 디렉토리가 존재하지 않습니다: {model_dir}")
            return {}

        # 모델 정보 로드
        info_path = os.path.join(model_dir, 'ensemble_models_info.pkl')
        if os.path.exists(info_path):
            with open(info_path, 'rb') as f:
                model_info = joblib.load(f)
                print(f"📋 모델 정보 로드: {model_info['save_time']}")
        else:
            print("⚠️ 모델 정보 파일을 찾을 수 없습니다.")
            model_info = {'saved_models': []}

        loaded_models = {}

        # 각 모델 로드
        for model_name in model_info.get('saved_models', []):
            model_path = os.path.join(model_dir, f"{model_name}_ensemble.pkl")
            if os.path.exists(model_path):
                try:
                    model = joblib.load(model_path)
                    loaded_models[model_name] = model
                    print(f"✅ {model_name} 모델 로드: {model_path}")
                except Exception as e:
                    print(f"❌ {model_name} 모델 로드 실패: {e}")
            else:
                print(f"❌ 모델 파일 없음: {model_path}")

        print(f"✅ 총 {len(loaded_models)}개 앙상블 모델 로드 완료")

        return loaded_models

    def predict_with_saved_models(self, X_test, model_dir="./ensemble_models"):
        """저장된 모델들로 예측"""
        loaded_models = self.load_trained_models(model_dir)

        if not loaded_models:
            print("❌ 로드된 모델이 없습니다.")
            return {}

        predictions = {}

        for model_name, model in loaded_models.items():
            try:
                y_pred = model.predict(X_test)
                predictions[model_name] = y_pred
                print(f"✅ {model_name} 예측 완료")
            except Exception as e:
                print(f"❌ {model_name} 예측 실패: {e}")

        return predictions

    def save_detailed_results(self, output_dir="./ensemble_results"):
        """상세 결과 및 모델 저장"""
        os.makedirs(output_dir, exist_ok=True)

        # 전체 비교 결과
        comparison_data = []
        prediction_data = []

        for method, result in self.results.items():
            comparison_data.append({
                'method': method,
                'accuracy': result['accuracy'],
                'f1_macro': result['f1_macro'],
                'f1_weighted': result['f1_weighted']
            })

            # 예측 결과
            for i, (true_val, pred_val) in enumerate(zip(result['y_true'], result['y_pred'])):
                prediction_data.append({
                    'sample_id': i,
                    'method': method,
                    'y_true': true_val,
                    'y_pred': pred_val,
                    'correct': true_val == pred_val
                })

        # CSV 저장
        pd.DataFrame(comparison_data).to_csv(
            os.path.join(output_dir, 'ensemble_comparison.csv'), index=False
        )

        pd.DataFrame(prediction_data).to_csv(
            os.path.join(output_dir, 'ensemble_predictions.csv'), index=False
        )

        # 새로 학습한 모델들 저장
        if self.trained_models:
            model_dir = os.path.join(output_dir, 'trained_models')
            saved_models = self.save_trained_models(model_dir)

            print(f"💾 {len(saved_models)}개 새로 학습한 모델 저장 완료")
        else:
            print("⚠️ 저장할 새로 학습된 모델이 없습니다.")

        print(f"\n💾 상세 결과 저장 완료: {output_dir}")

        return output_dir
        """상세 결과 저장"""
        os.makedirs(output_dir, exist_ok=True)

        # 전체 비교 결과
        comparison_data = []
        prediction_data = []

        for method, result in self.results.items():
            comparison_data.append({
                'method': method,
                'accuracy': result['accuracy'],
                'f1_macro': result['f1_macro'],
                'f1_weighted': result['f1_weighted']
            })

            # 예측 결과
            for i, (true_val, pred_val) in enumerate(zip(result['y_true'], result['y_pred'])):
                prediction_data.append({
                    'sample_id': i,
                    'method': method,
                    'y_true': true_val,
                    'y_pred': pred_val,
                    'correct': true_val == pred_val
                })

        # CSV 저장
        pd.DataFrame(comparison_data).to_csv(
            os.path.join(output_dir, 'ensemble_comparison.csv'), index=False
        )

        pd.DataFrame(prediction_data).to_csv(
            os.path.join(output_dir, 'ensemble_predictions.csv'), index=False
        )

        print(f"\n💾 상세 결과 저장 완료: {output_dir}")


def main():
    args = parse_args()
    set_seed(42)

    print("🚀 Comprehensive Ensemble Methods Comparison")
    print(f"📊 Use Augmented Data: {args.use_augmented}")
    print(f"🤖 Models: {args.models}")
    print(f"🔧 Ensemble Methods: {args.ensemble_methods}")
    print(f"📁 Model Directory: {args.model_dir}")

    try:
        # 앙상블 객체 생성
        ensemble = ComprehensiveEnsemble(
            fold_dir=args.fold_dir,
            model_dir=args.model_dir,
            model_types=args.models,
            n_folds=args.n_folds
        )

        # 모든 앙상블 기법 비교
        results = ensemble.compare_all_methods(args.ensemble_methods)

        # 결과 저장
        if args.save_results or args.save_models:
            output_path = ensemble.save_detailed_results(args.output_dir)
            print(f"\n📁 모든 결과가 저장되었습니다: {output_path}")

            if args.save_models and ensemble.trained_models:
                print(f"🎯 새로 학습된 모델: {list(ensemble.trained_models.keys())}")

        print("\n✅ 앙상블 비교 완료!")

        return results

    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        raise


def demo_saved_models():
    """저장된 모델 사용 예시"""
    print("=" * 80)
    print("🎯 저장된 앙상블 모델 사용 예시")
    print("=" * 80)

    # 예시: 저장된 모델들로 새로운 데이터 예측
    try:
        ensemble = ComprehensiveEnsemble(
            fold_dir="./CardClassification/fold_datasets",
            model_dir="./outputs",
            model_types=["xgb", "lgbm", "cat"],
            n_folds=10
        )

        # 테스트 데이터 로드
        X_test, y_test = ensemble.ads.load_test_data()

        # 저장된 모델들로 예측
        predictions = ensemble.predict_with_saved_models(
            X_test,
            model_dir="./ensemble_results/trained_models"
        )

        # 예측 결과 평가
        for model_name, y_pred in predictions.items():
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='macro')
            print(f"📊 {model_name}: Accuracy={acc:.4f}, F1={f1:.4f}")

    except Exception as e:
        print(f"⚠️ 예시 실행 실패: {e}")
        print("💡 먼저 앙상블 모델들을 학습하고 저장해주세요.")


if __name__ == "__main__":
    set_seed(42)
    results = main()

    # 저장된 모델 사용 예시 (선택적)
    print("\n" + "=" * 50)
    print("💡 저장된 모델 사용 예시를 보려면 demo_saved_models()를 호출하세요.")
    print("=" * 50)