import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from CardClassification.utils import set_seed

# 경로 설정
sys.path.append("C:/Users/tjdwn/GitHub/CreditCardCustomerSegmentation")


def predict_with_teacher_test_data():
    """강사가 제공한 전처리된 테스트 데이터로 예측"""

    set_seed(42)

    # === 1. 훈련 데이터 분석 ===
    print("=" * 60)
    print("📋 훈련 데이터 분석")
    print("=" * 60)

    train = pd.read_csv("CardClassification/dataset/final_train.csv")
    final_feature_cols = [col for col in train.columns if col != "Segment"]

    print(f"✅ 훈련 데이터 크기: {train.shape}")
    print(f"✅ 피처 컬럼 수: {len(final_feature_cols)}")
    print(f"✅ 타겟 분포:\n{train['Segment'].value_counts()}")

    # 타겟 인코더 준비
    le_target = LabelEncoder()
    le_target.fit(train["Segment"])

    # === 2. 강사 제공 테스트 데이터 로드 ===
    print("\n" + "=" * 60)
    print("📥 강사 제공 테스트 데이터 로드")
    print("=" * 60)

    test_path = "CardClassification/dataset/card_test_remove.csv"
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"❗ {test_path} 파일을 찾을 수 없습니다.")

    test_data = pd.read_csv(test_path)
    print(f"✅ 테스트 데이터 크기: {test_data.shape}")

    # ID 컬럼 확인
    if "ID" not in test_data.columns:
        raise ValueError("❗ ID 컬럼이 없습니다.")

    ids = test_data["ID"].copy()
    print(f"✅ 총 ID 수: {len(ids)}")

    # === 3. 컬럼 매칭 확인 ===
    print("\n" + "=" * 60)
    print("🎯 컬럼 매칭 확인")
    print("=" * 60)

    test_feature_cols = [col for col in test_data.columns if col != "ID"]
    train_features = set(final_feature_cols)
    test_features = set(test_feature_cols)

    matched_cols = train_features & test_features
    missing_cols = train_features - test_features
    extra_cols = test_features - train_features

    print(f"✅ 훈련 데이터 피처: {len(train_features)}개")
    print(f"✅ 테스트 데이터 피처: {len(test_features)}개")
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

    # === 4. 데이터 준비 ===
    if len(matched_cols) == len(train_features):
        # 완전 매칭: 훈련 데이터 순서대로 사용
        print(f"\n✅ 완전 매칭! 훈련 데이터와 동일한 {len(final_feature_cols)}개 컬럼 사용")
        X_test = test_data[final_feature_cols].copy()
    else:
        # 부분 매칭: 매칭되는 컬럼만 사용
        print(f"\n⚠️ 부분 매칭: {len(matched_cols)}개 컬럼만 사용")
        matched_feature_list = [col for col in final_feature_cols if col in matched_cols]
        X_test = test_data[matched_feature_list].copy()

        # 누락된 컬럼은 0으로 채움
        for col in missing_cols:
            X_test[col] = 0
            print(f"  - {col}: 0으로 채움")

        # 훈련 데이터 순서로 재정렬
        X_test = X_test[final_feature_cols]

    # === 5. 데이터 전처리 ===
    print("\n" + "=" * 60)
    print("🔄 데이터 전처리")
    print("=" * 60)

    # Object 컬럼 처리
    train_obj_cols = train[final_feature_cols].select_dtypes(include='object').columns
    test_obj_cols = X_test.select_dtypes(include='object').columns

    print(f"✅ 훈련 데이터 Object 컬럼: {len(train_obj_cols)}개")
    print(f"✅ 테스트 데이터 Object 컬럼: {len(test_obj_cols)}개")

    # 인코더 준비
    feature_encoders = {}
    for col in train_obj_cols:
        le = LabelEncoder()
        le.fit(train[col].astype(str))
        feature_encoders[col] = le

    # 테스트 데이터 인코딩
    unknown_stats = []
    for col in test_obj_cols:
        if col in feature_encoders:
            # 훈련 시 사용한 인코더로 변환
            test_values = X_test[col].astype(str)
            known_values = set(feature_encoders[col].classes_)
            unknown_mask = ~test_values.isin(known_values)

            if unknown_mask.any():
                most_common = feature_encoders[col].classes_[0]
                test_values.loc[unknown_mask] = most_common
                unknown_stats.append({
                    'column': col,
                    'unknown_count': unknown_mask.sum(),
                    'replace_value': most_common
                })

            X_test[col] = feature_encoders[col].transform(test_values)
        else:
            # 새로운 인코더로 처리
            le = LabelEncoder()
            X_test[col] = le.fit_transform(X_test[col].astype(str))
            print(f"ℹ️ {col}: 새로운 인코더로 변환")

    # Unknown 값 처리 요약
    if unknown_stats:
        print(f"\n⚠️ Unknown 값 처리 요약:")
        for stat in unknown_stats:
            print(f"  - {stat['column']}: {stat['unknown_count']:,}개 → '{stat['replace_value']}'")
    else:
        print("✅ 모든 값이 훈련 데이터와 일치!")

    print(f"\n✅ 최종 테스트 데이터 크기: {X_test.shape}")

    # === 5.5 스케일러 적용 ===
    print("\n" + "=" * 60)
    print("🧪 스케일러 적용")
    print("=" * 60)

    scaler_path = "scaler.pkl"
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        X_test = scaler.transform(X_test)
        print("✅ StandardScaler 적용 완료")
    else:
        print("❗ scaler.pkl 파일을 찾을 수 없습니다. 훈련 시 저장했는지 확인하세요.")

    # === 6. 앙상블 예측 ===
    print("\n" + "=" * 60)
    print("🤖 앙상블 예측")
    print("=" * 60)

    model_types = ["xgb", "lgbm", "cat"]
    folds = 10
    estimators = []

    for model_type in model_types:
        for fold in range(1, folds + 1):
            path = f"./outputs/{model_type}_fold{fold}.pkl"
            if os.path.exists(path):
                model = joblib.load(path)
                estimators.append((f"{model_type}_{fold}", model))
            else:
                print(f"❗ {path} not found")

    if not estimators:
        raise ValueError("❗ 로드된 모델이 없습니다.")

    print(f"✅ {len(estimators)}개 모델 로드 완료")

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
        except Exception as e:
            print(f"❗ {name} 예측 실패: {str(e)}")
            failed_models.append(name)

    if not probas:
        raise ValueError("❗ 예측 가능한 모델이 없습니다.")

    print(f"✅ {len(probas)}개 모델로 예측 완료 (실패: {len(failed_models)}개)")

    # 평균 확률 및 최종 예측
    avg_proba = np.mean(probas, axis=0)
    y_pred = np.argmax(avg_proba, axis=1)
    y_pred_labels = le_target.inverse_transform(y_pred)

    # === 7. 제출 파일 생성 ===
    print("\n" + "=" * 60)
    print("📄 제출 파일 생성")
    print("=" * 60)

    # 제출 형식 확인
    submission_format_path = "CardClassification/dataset/card_test_submission.csv"
    if os.path.exists(submission_format_path):
        submission_format = pd.read_csv(submission_format_path)
        print(f"✅ 제출 형식 파일 로드: {submission_format.shape}")
        print(f"✅ 제출 형식 컬럼: {list(submission_format.columns)}")

    # ID별 다수결 투표 (중복 ID가 있을 경우)
    test_result = pd.DataFrame({"ID": ids, "pred_label": y_pred_labels})

    if len(set(ids)) < len(ids):
        # 중복 ID가 있는 경우
        print(f"ℹ️ 중복 ID 발견: {len(ids)}개 → {len(set(ids))}개 고유 ID")
        submission = test_result.groupby("ID")["pred_label"] \
            .agg(lambda x: x.value_counts().idxmax()).reset_index()
    else:
        # 중복 ID가 없는 경우
        submission = test_result.copy()

    submission.columns = ["ID", "Segment"]

    # 결과 저장
    submission.to_csv("./test_submit.csv", index=False)

    print("=" * 60)
    print("📦 최종 결과")
    print("=" * 60)
    print(f"• 파일명: test_submit.csv")
    print(f"• 총 ID 수: {len(submission)}")
    print(f"• 예측 라벨 분포:")
    print(submission["Segment"].value_counts().sort_index())
    print(f"\n• 샘플 결과:")
    print(submission.head(10))

    return submission


if __name__ == "__main__":
    result = predict_with_teacher_test_data()
