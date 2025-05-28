import os
import sys
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score
from CardClassification.utils import set_seed
from CardClassification.data import Dataset, AugmentedDataset


def parse_args():
    parser = argparse.ArgumentParser(description='Ensemble Model Prediction')

    # 데이터 설정
    parser.add_argument('--use_augmented', action='store_true', default=True,
                        help='Use augmented test data')
    parser.add_argument('--csv_path', type=str,
                        default="CardClassification/dataset/final_train.csv",
                        help='Path to original CSV file')
    parser.add_argument('--fold_dir', type=str,
                        default="./CardClassification/fold_datasets",
                        help='Path to augmented fold datasets')

    # 앙상블 설정
    parser.add_argument('--model_dir', type=str, default="./outputs",
                        help='Directory containing trained models')
    parser.add_argument('--n_folds', type=int, default=10,
                        help='Number of folds used in training')
    parser.add_argument('--voting', type=str, default="soft",
                        choices=["hard", "soft"],
                        help='Voting method for ensemble')

    # 모델 선택
    parser.add_argument('--models', nargs='+',
                        default=["xgb", "lgbm", "cat"],
                        help='Model types to ensemble')

    return parser.parse_args()


def load_models(model_dir, model_types, n_folds):
    """모델 로드 함수"""
    estimators = []
    missing_models = []

    print(f"📦 모델 로드 중... ({model_dir})")

    for model_type in model_types:
        for fold in range(1, n_folds + 1):
            model_path = os.path.join(model_dir, f"{model_type}_fold{fold}.pkl")

            if os.path.exists(model_path):
                try:
                    model = joblib.load(model_path)
                    estimators.append((f"{model_type}_fold{fold}", model))
                    print(f"  ✅ {model_type}_fold{fold}")
                except Exception as e:
                    print(f"  ❌ {model_type}_fold{fold}: {e}")
                    missing_models.append(model_path)
            else:
                print(f"  ❌ Missing: {model_path}")
                missing_models.append(model_path)

    print(f"\n📊 모델 로드 결과:")
    print(f"  성공: {len(estimators)}개")
    print(f"  실패: {len(missing_models)}개")

    if missing_models:
        print(f"\n⚠️ 누락된 모델들:")
        for model in missing_models[:5]:  # 처음 5개만 표시
            print(f"    - {model}")
        if len(missing_models) > 5:
            print(f"    ... 외 {len(missing_models) - 5}개 더")

    return estimators, missing_models


def ensemble_predict_original(csv_path, model_dir, model_types, n_folds, voting):
    """원본 데이터를 사용한 앙상블 예측"""
    print("🎯 Original Dataset Mode")

    # 데이터 로드
    ds = Dataset(csv_path=csv_path, target_column="Segment")
    X_test = ds.X_test
    y_test = ds.y_test

    print(f"✅ Test data loaded: {X_test.shape}")
    print(f"✅ Test distribution: {dict(pd.Series(y_test).value_counts().sort_index())}")

    # 모델 로드
    estimators, missing_models = load_models(model_dir, model_types, n_folds)

    if not estimators:
        raise ValueError("❌ 로드된 모델이 없습니다!")

    # 직접 앙상블 예측 구현 (VotingClassifier 대신)
    print(f"\n🤖 앙상블 예측 ({voting} voting)")

    if voting == "soft":
        # Soft voting: 확률 평균
        print("🔮 Soft voting 예측 수행 중...")
        probas = []

        for name, model in estimators:
            try:
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X_test)
                    probas.append(proba)
                else:
                    print(f"⚠️ {name}: predict_proba 미지원")
            except Exception as e:
                print(f"❌ {name} 예측 실패: {e}")

        if not probas:
            raise ValueError("❌ 예측 가능한 모델이 없습니다!")

        # 평균 확률 계산
        avg_proba = np.mean(probas, axis=0)
        y_pred = np.argmax(avg_proba, axis=1)

    else:
        # Hard voting: 다수결
        print("🔮 Hard voting 예측 수행 중...")
        predictions = []

        for name, model in estimators:
            try:
                pred = model.predict(X_test)
                predictions.append(pred)
            except Exception as e:
                print(f"❌ {name} 예측 실패: {e}")

        if not predictions:
            raise ValueError("❌ 예측 가능한 모델이 없습니다!")

        # 다수결 투표
        predictions = np.array(predictions)
        y_pred = np.apply_along_axis(
            lambda x: np.bincount(x).argmax(),
            axis=0,
            arr=predictions
        )

    # 평가
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')

    print("\n" + "=" * 60)
    print("📊 앙상블 성능 평가 결과")
    print("=" * 60)
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score (macro): {f1_macro:.4f}")
    print(f"F1 Score (weighted): {f1_weighted:.4f}")
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred))

    return {
        'accuracy': acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'y_true': y_test,
        'y_pred': y_pred
    }


def ensemble_predict_augmented(fold_dir, model_dir, model_types, n_folds, voting):
    """증강된 데이터를 사용한 앙상블 예측"""
    print("🎯 Augmented Dataset Mode")

    # 증강된 데이터셋 로드
    ads = AugmentedDataset(fold_dir=fold_dir)

    # 테스트 데이터 로드
    X_test, y_test = ads.load_test_data()

    print(f"✅ Test data loaded: {X_test.shape}")
    print(f"✅ Test distribution: {dict(pd.Series(y_test).value_counts().sort_index())}")

    # 모델 로드
    estimators, missing_models = load_models(model_dir, model_types, n_folds)

    if not estimators:
        raise ValueError("❌ 로드된 모델이 없습니다!")

    # 앙상블 구성 및 예측
    print(f"\n🤖 앙상블 구성 ({voting} voting)")

    if voting == "soft":
        # Soft voting: 확률 평균
        print("🔮 Soft voting 예측 수행 중...")
        probas = []
        failed_models = []

        for name, model in estimators:
            try:
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X_test)
                    probas.append(proba)
                else:
                    print(f"⚠️ {name}: predict_proba 미지원")
                    failed_models.append(name)
            except Exception as e:
                print(f"❌ {name} 예측 실패: {e}")
                failed_models.append(name)

        if not probas:
            raise ValueError("❌ 예측 가능한 모델이 없습니다!")

        print(f"✅ {len(probas)}개 모델로 예측 완료 (실패: {len(failed_models)}개)")

        # 평균 확률 계산
        avg_proba = np.mean(probas, axis=0)
        y_pred = np.argmax(avg_proba, axis=1)

    else:
        # Hard voting: 예측값 다수결
        print("🔮 Hard voting 예측 수행 중...")
        predictions = []
        failed_models = []

        for name, model in estimators:
            try:
                pred = model.predict(X_test)
                predictions.append(pred)
            except Exception as e:
                print(f"❌ {name} 예측 실패: {e}")
                failed_models.append(name)

        if not predictions:
            raise ValueError("❌ 예측 가능한 모델이 없습니다!")

        print(f"✅ {len(predictions)}개 모델로 예측 완료 (실패: {len(failed_models)}개)")

        # 다수결 투표
        predictions = np.array(predictions)
        y_pred = np.apply_along_axis(
            lambda x: np.bincount(x).argmax(),
            axis=0,
            arr=predictions
        )

    # 평가
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')

    print("\n" + "=" * 60)
    print("📊 앙상블 성능 평가 결과")
    print("=" * 60)
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score (macro): {f1_macro:.4f}")
    print(f"F1 Score (weighted): {f1_weighted:.4f}")
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred))

    return {
        'accuracy': acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'y_true': y_test,
        'y_pred': y_pred
    }


def analyze_model_contributions(fold_dir, model_dir, model_types, n_folds):
    """모델별 기여도 분석"""
    print("\n" + "=" * 60)
    print("🔍 모델별 성능 분석")
    print("=" * 60)

    # 증강된 데이터셋 로드
    ads = AugmentedDataset(fold_dir=fold_dir)
    X_test, y_test = ads.load_test_data()

    model_performances = {}

    for model_type in model_types:
        print(f"\n📊 {model_type.upper()} 모델 분석:")

        fold_scores = []
        for fold in range(1, n_folds + 1):
            model_path = os.path.join(model_dir, f"{model_type}_fold{fold}.pkl")

            if os.path.exists(model_path):
                try:
                    model = joblib.load(model_path)
                    y_pred = model.predict(X_test)
                    f1 = f1_score(y_test, y_pred, average='macro')
                    acc = accuracy_score(y_test, y_pred)

                    fold_scores.append({'fold': fold, 'f1': f1, 'acc': acc})
                    print(f"  Fold {fold}: F1={f1:.4f}, Acc={acc:.4f}")

                except Exception as e:
                    print(f"  Fold {fold}: ❌ {e}")
            else:
                print(f"  Fold {fold}: ❌ 모델 없음")

        if fold_scores:
            f1_mean = np.mean([s['f1'] for s in fold_scores])
            f1_std = np.std([s['f1'] for s in fold_scores])
            acc_mean = np.mean([s['acc'] for s in fold_scores])
            acc_std = np.std([s['acc'] for s in fold_scores])

            model_performances[model_type] = {
                'f1_mean': f1_mean,
                'f1_std': f1_std,
                'acc_mean': acc_mean,
                'acc_std': acc_std,
                'n_folds': len(fold_scores)
            }

            print(f"  📈 평균: F1={f1_mean:.4f}±{f1_std:.4f}, Acc={acc_mean:.4f}±{acc_std:.4f}")
        else:
            print(f"  ❌ 유효한 모델 없음")

    # 최고 성능 모델
    if model_performances:
        best_model = max(model_performances.items(), key=lambda x: x[1]['f1_mean'])
        print(f"\n🏆 최고 성능: {best_model[0].upper()} (F1={best_model[1]['f1_mean']:.4f})")

    return model_performances


def main():
    args = parse_args()
    set_seed(42)

    print("🚀 Ensemble Model Evaluation")
    print(f"📊 Use Augmented Data: {args.use_augmented}")
    print(f"🤖 Models: {args.models}")
    print(f"🗳️ Voting: {args.voting}")
    print(f"📁 Model Directory: {args.model_dir}")

    try:
        if args.use_augmented:
            # 증강된 데이터 사용
            result = ensemble_predict_augmented(
                args.fold_dir, args.model_dir, args.models,
                args.n_folds, args.voting
            )

            # 모델별 기여도 분석
            if args.fold_dir:
                model_performances = analyze_model_contributions(
                    args.fold_dir, args.model_dir, args.models, args.n_folds
                )
        else:
            # 원본 데이터 사용
            result = ensemble_predict_original(
                args.csv_path, args.model_dir, args.models,
                args.n_folds, args.voting
            )

        # 결과 저장
        results_df = pd.DataFrame({
            'y_true': result['y_true'],
            'y_pred': result['y_pred']
        })
        results_df.to_csv('./ensemble_results.csv', index=False)

        print(f"\n💾 결과 저장: ./ensemble_results.csv")
        print("✅ 앙상블 평가 완료!")

    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        raise


if __name__ == "__main__":
    main()