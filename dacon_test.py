import os
import sys
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from CardClassification.utils import set_seed
from CardClassification.data import Dataset, AugmentedDataset


def parse_args():
    parser = argparse.ArgumentParser(description='Dacon Test Data Prediction')

    # 데이터 설정
    parser.add_argument('--use_augmented', action='store_true', default=True,
                        help='Use augmented dataset for reference')
    parser.add_argument('--csv_path', type=str,
                        default="CardClassification/dataset/final_train.csv",
                        help='Path to original training CSV file')
    parser.add_argument('--fold_dir', type=str,
                        default="./CardClassification/fold_datasets",
                        help='Path to augmented fold datasets')

    # 테스트 데이터 설정
    parser.add_argument('--test_path', type=str,
                        default="CardClassification/dataset/card_test_remove.csv",
                        help='Path to test data')
    parser.add_argument('--submission_format', type=str,
                        default="CardClassification/dataset/card_test_submission.csv",
                        help='Path to submission format file')

    # 모델 설정
    parser.add_argument('--model_dir', type=str, default="./outputs",
                        help='Directory containing trained models')
    parser.add_argument('--n_folds', type=int, default=10,
                        help='Number of folds used in training')
    parser.add_argument('--models', nargs='+',
                        default=["xgb", "lgbm", "cat"],
                        help='Model types to use for prediction')

    # 출력 설정
    parser.add_argument('--output_path', type=str, default="./test_submit.csv",
                        help='Output submission file path')

    return parser.parse_args()


def load_training_reference(use_augmented, csv_path, fold_dir):
    """훈련 데이터 참조 정보 로드"""
    print("=" * 60)
    print("📋 훈련 데이터 참조 정보 로드")
    print("=" * 60)

    if use_augmented:
        print("🎯 Augmented Dataset Mode")
        try:
            ads = AugmentedDataset(fold_dir=fold_dir)

            # 첫 번째 폴드에서 특성 정보 가져오기
            fold_data = ads.load_fold_data(1)
            n_features = fold_data['X_train_aug'].shape[1]

            # 원본 훈련 데이터에서 특성 이름 가져오기
            train_df = pd.read_csv(csv_path)
            feature_cols = [col for col in train_df.columns if col != "Segment"]

            # 타겟 정보
            target_values = train_df["Segment"].unique()

            # 스케일러 로드
            scaler_path = os.path.join(fold_dir, 'scaler.pkl')
            if os.path.exists(scaler_path):
                with open(scaler_path, 'rb') as f:
                    import pickle
                    scaler = pickle.load(f)
                print(f"✅ 스케일러 로드: {scaler_path}")
            else:
                print(f"⚠️ 스케일러 파일 없음: {scaler_path}")
                scaler = None

            print(f"✅ 증강된 데이터셋 참조 완료")
            print(f"   특성 수: {n_features}")
            print(f"   타겟 클래스: {sorted(target_values)}")

            return {
                'feature_cols': feature_cols,
                'target_values': target_values,
                'n_features': n_features,
                'scaler': scaler,
                'train_df': train_df
            }

        except Exception as e:
            print(f"❌ 증강된 데이터셋 로드 실패: {e}")
            print("📦 원본 데이터셋으로 대체...")
            use_augmented = False

    if not use_augmented:
        print("🎯 Original Dataset Mode")
        train_df = pd.read_csv(csv_path)
        feature_cols = [col for col in train_df.columns if col != "Segment"]
        target_values = train_df["Segment"].unique()

        # 기존 스케일러 로드 시도
        scaler_path = "scaler.pkl"
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            print(f"✅ 스케일러 로드: {scaler_path}")
        else:
            print(f"⚠️ 스케일러 파일 없음: {scaler_path}")
            scaler = None

        print(f"✅ 원본 데이터셋 참조 완료")
        print(f"   데이터 크기: {train_df.shape}")
        print(f"   특성 수: {len(feature_cols)}")
        print(f"   타겟 분포:\n{train_df['Segment'].value_counts()}")

        return {
            'feature_cols': feature_cols,
            'target_values': target_values,
            'n_features': len(feature_cols),
            'scaler': scaler,
            'train_df': train_df
        }


def load_test_data(test_path, submission_format_path):
    """테스트 데이터 로드"""
    print("\n" + "=" * 60)
    print("📥 테스트 데이터 로드")
    print("=" * 60)

    if not os.path.exists(test_path):
        raise FileNotFoundError(f"❌ 테스트 파일을 찾을 수 없습니다: {test_path}")

    test_data = pd.read_csv(test_path)
    print(f"✅ 테스트 데이터 크기: {test_data.shape}")

    # ID 컬럼 확인
    if "ID" not in test_data.columns:
        raise ValueError("❌ ID 컬럼이 없습니다.")

    ids = test_data["ID"].copy()
    print(f"✅ 총 ID 수: {len(ids)}")

    # 제출 형식 확인
    if os.path.exists(submission_format_path):
        submission_format = pd.read_csv(submission_format_path)
        print(f"✅ 제출 형식 파일 로드: {submission_format.shape}")
        print(f"✅ 제출 형식 컬럼: {list(submission_format.columns)}")
    else:
        print(f"⚠️ 제출 형식 파일 없음: {submission_format_path}")
        submission_format = None

    return test_data, ids, submission_format


def match_features(test_data, reference_info):
    """특성 매칭 및 전처리"""
    print("\n" + "=" * 60)
    print("🎯 특성 매칭 및 전처리")
    print("=" * 60)

    train_df = reference_info['train_df']
    feature_cols = reference_info['feature_cols']

    # 테스트 데이터 특성 추출
    test_feature_cols = [col for col in test_data.columns if col != "ID"]
    train_features = set(feature_cols)
    test_features = set(test_feature_cols)

    # 특성 매칭 분석
    matched_cols = train_features & test_features
    missing_cols = train_features - test_features
    extra_cols = test_features - train_features

    print(f"✅ 훈련 데이터 특성: {len(train_features)}개")
    print(f"✅ 테스트 데이터 특성: {len(test_features)}개")
    print(f"✅ 매칭된 컬럼: {len(matched_cols)}개")
    print(f"⚠️ 누락된 컬럼: {len(missing_cols)}개")
    print(f"ℹ️ 추가 컬럼: {len(extra_cols)}개")

    if missing_cols:
        print(f"\n누락된 컬럼 (처음 10개):")
        for col in list(missing_cols)[:10]:
            print(f"  - {col}")
        if len(missing_cols) > 10:
            print(f"  ... 외 {len(missing_cols) - 10}개 더")

    if extra_cols:
        print(f"\n추가 컬럼 (처음 10개):")
        for col in list(extra_cols)[:10]:
            print(f"  - {col}")
        if len(extra_cols) > 10:
            print(f"  ... 외 {len(extra_cols) - 10}개 더")

    # 데이터 준비
    if len(matched_cols) == len(train_features):
        print(f"\n✅ 완전 매칭! 훈련 데이터와 동일한 {len(feature_cols)}개 컬럼 사용")
        X_test = test_data[feature_cols].copy()
    else:
        print(f"\n⚠️ 부분 매칭: {len(matched_cols)}개 컬럼만 사용")
        matched_feature_list = [col for col in feature_cols if col in matched_cols]
        X_test = test_data[matched_feature_list].copy()

        # 누락된 컬럼은 0으로 채움
        for col in missing_cols:
            X_test[col] = 0
            print(f"  - {col}: 0으로 채움")

        # 훈련 데이터 순서로 재정렬
        X_test = X_test[feature_cols]

    return X_test


def preprocess_test_data(X_test, reference_info):
    """테스트 데이터 전처리"""
    print("\n" + "=" * 60)
    print("🔄 테스트 데이터 전처리")
    print("=" * 60)

    train_df = reference_info['train_df']
    feature_cols = reference_info['feature_cols']
    n_features = reference_info['n_features']  # 폴드 데이터의 특성 수

    print(f"✅ 원본 테스트 데이터 shape: {X_test.shape}")

    # 1. '연령' 컬럼 레이블 인코딩 처리
    if '연령' in X_test.columns:
        print(f"🔄 '연령' 컬럼 레이블 인코딩 처리")
        le_age = LabelEncoder()
        X_test['연령'] = le_age.fit_transform(X_test['연령'].astype(str))

    # 2. Object 타입 컬럼 식별 및 처리
    object_cols = X_test.select_dtypes(include='object').columns.tolist()
    if '연령' in object_cols:
        object_cols.remove('연령')  # '연령'은 이미 처리했으므로 제외

    # 나머지 object 타입 컬럼 삭제
    if object_cols:
        print(f"🔄 Object 타입 컬럼 {len(object_cols)}개 삭제: {object_cols}")
        X_test = X_test.drop(columns=object_cols)

    # 결측치 처리 (중앙값 사용)
    X_test = X_test.fillna(X_test.median(numeric_only=True))

    print(f"✅ 전처리 후 테스트 데이터 shape: {X_test.shape}")

    # 3. 폴드 데이터 컬럼 수와 일치하는지 확인
    if X_test.shape[1] != n_features:
        print(f"⚠️ 컬럼 수 불일치! 테스트: {X_test.shape[1]}, 폴드 데이터: {n_features}")

        if X_test.shape[1] > n_features:
            print(f"🔧 컬럼 수가 많아 조정합니다: {X_test.shape[1]} → {n_features}")
            # 중요도가 낮은 컬럼부터 제거 (간단한 방법으로 뒤쪽 컬럼부터 제거)
            excess_cols = X_test.columns[n_features:]
            X_test = X_test.drop(columns=excess_cols)
        else:
            print(f"🔧 컬럼 수가 부족하여 0으로 채웁니다: {X_test.shape[1]} → {n_features}")
            # 부족한 컬럼 수만큼 0으로 채운 컬럼 추가
            missing_cols = n_features - X_test.shape[1]
            for i in range(missing_cols):
                X_test[f'added_col_{i}'] = 0

        print(f"🔧 조정 후 X_test shape: {X_test.shape}")
    else:
        print(f"✅ 컬럼 수 일치: {X_test.shape[1]} = {n_features}")

    # 스케일링 적용
    scaler = reference_info['scaler']
    if scaler is not None:
        print(f"\n🧪 스케일링 적용")

        # pandas DataFrame을 numpy array로 변환
        if hasattr(X_test, 'values'):
            X_test_array = X_test.values
        else:
            X_test_array = np.array(X_test)

        # 스케일러 적용
        X_test = scaler.transform(X_test_array)
        print("✅ StandardScaler 적용 완료")
    else:
        print("\n⚠️ 스케일러가 없어 스케일링을 건너뜁니다.")
        # DataFrame을 numpy array로 변환
        if hasattr(X_test, 'values'):
            X_test = X_test.values
        else:
            X_test = np.array(X_test)

    print(f"\n✅ 최종 테스트 데이터 크기: {X_test.shape}")

    return X_test

def ensemble_predict(X_test, model_dir, model_types, n_folds):
    """앙상블 예측"""
    print("\n" + "=" * 60)
    print("🤖 앙상블 예측")
    print("=" * 60)

    estimators = []
    missing_models = []

    # 모델 로드
    for model_type in model_types:
        for fold in range(1, n_folds + 1):
            model_path = os.path.join(model_dir, f"{model_type}_fold{fold}.pkl")
            if os.path.exists(model_path):
                try:
                    model = joblib.load(model_path)
                    estimators.append((f"{model_type}_{fold}", model))
                except Exception as e:
                    print(f"❌ {model_type}_fold{fold} 로드 실패: {e}")
                    missing_models.append(model_path)
            else:
                print(f"❌ {model_path} not found")
                missing_models.append(model_path)

    if not estimators:
        raise ValueError("❌ 로드된 모델이 없습니다.")

    print(f"✅ {len(estimators)}개 모델 로드 완료")
    if missing_models:
        print(f"⚠️ {len(missing_models)}개 모델 누락")

    # 소프트 보팅 예측
    probas = []
    failed_models = []

    for name, model in estimators:
        try:
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_test)
                probas.append(proba)
            else:
                print(f"⚠️ {name}: predict_proba 미지원")
                # predict 사용하여 one-hot 변환
                pred = model.predict(X_test)
                n_classes = len(np.unique(pred))
                proba = np.zeros((len(pred), n_classes))
                proba[np.arange(len(pred)), pred] = 1.0
                probas.append(proba)
        except Exception as e:
            print(f"❌ {name} 예측 실패: {str(e)}")
            failed_models.append(name)

    if not probas:
        raise ValueError("❌ 예측 가능한 모델이 없습니다.")

    print(f"✅ {len(probas)}개 모델로 예측 완료 (실패: {len(failed_models)}개)")

    # 평균 확률 및 최종 예측
    avg_proba = np.mean(probas, axis=0)
    y_pred = np.argmax(avg_proba, axis=1)

    return y_pred, avg_proba


def create_submission(ids, y_pred, reference_info, output_path):
    """제출 파일 생성"""
    print("\n" + "=" * 60)
    print("📄 제출 파일 생성")
    print("=" * 60)

    # 타겟 레이블 역변환
    target_values = reference_info['target_values']

    # 레이블 인코더 생성 (훈련 데이터 기준)
    le_target = LabelEncoder()
    le_target.fit(target_values)
    y_pred_labels = le_target.inverse_transform(y_pred)

    # ID별 결과 생성
    test_result = pd.DataFrame({"ID": ids, "pred_label": y_pred_labels})

    # 중복 ID 처리 (다수결 투표)
    if len(set(ids)) < len(ids):
        print(f"ℹ️ 중복 ID 발견: {len(ids)}개 → {len(set(ids))}개 고유 ID")
        submission = test_result.groupby("ID")["pred_label"] \
            .agg(lambda x: x.value_counts().idxmax()).reset_index()
    else:
        submission = test_result.copy()

    submission.columns = ["ID", "Segment"]

    # 결과 저장
    submission.to_csv(output_path, index=False)

    print("=" * 60)
    print("📦 최종 결과")
    print("=" * 60)
    print(f"• 파일명: {output_path}")
    print(f"• 총 ID 수: {len(submission)}")
    print(f"• 예측 라벨 분포:")
    print(submission["Segment"].value_counts().sort_index())
    print(f"\n• 샘플 결과:")
    print(submission.head(10))

    return submission


def main():
    args = parse_args()
    set_seed(42)

    print("🚀 Dacon Test Data Prediction")
    print(f"📊 Use Augmented Reference: {args.use_augmented}")
    print(f"📁 Test Data: {args.test_path}")
    print(f"🤖 Models: {args.models}")

    try:
        # 1. 훈련 데이터 참조 정보 로드
        reference_info = load_training_reference(
            args.use_augmented, args.csv_path, args.fold_dir
        )

        # 2. 테스트 데이터 로드
        test_data, ids, submission_format = load_test_data(
            args.test_path, args.submission_format
        )

        # 3. 특성 매칭
        X_test = match_features(test_data, reference_info)

        # 4. 전처리
        X_test = preprocess_test_data(X_test, reference_info)

        # 5. 앙상블 예측
        y_pred, avg_proba = ensemble_predict(
            X_test, args.model_dir, args.models, args.n_folds
        )

        # 6. 제출 파일 생성
        submission = create_submission(ids, y_pred, reference_info, args.output_path)

        # 7. 예측 확률 저장 (선택적)
        proba_df = pd.DataFrame(avg_proba, columns=[f'prob_class_{i}' for i in range(avg_proba.shape[1])])
        proba_df['ID'] = ids
        proba_df.to_csv(args.output_path.replace('.csv', '_probabilities.csv'), index=False)

        print(f"\n💾 예측 확률 저장: {args.output_path.replace('.csv', '_probabilities.csv')}")
        print("✅ 예측 완료!")

        return submission

    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        raise


if __name__ == "__main__":
    result = main()