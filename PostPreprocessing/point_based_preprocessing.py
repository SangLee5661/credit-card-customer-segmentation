import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
import warnings

warnings.filterwarnings('ignore')


def load_data(train_path, test_path=None):
    """데이터 로드"""
    print("데이터 로드 중...")
    train_df = pd.read_csv(train_path)
    test_df = None

    if test_path and os.path.exists(test_path):
        test_df = pd.read_csv(test_path)
        print(f"학습 데이터 shape: {train_df.shape}")
        print(f"테스트 데이터 shape: {test_df.shape}")
    else:
        print(f"학습 데이터 shape: {train_df.shape}")

    return train_df, test_df


def extract_benefit_features(df):
    """혜택 관련 피처 추출"""
    print("혜택 관련 피처 추출 중...")

    # 주요 변수 및 추가 변수
    benefit_cols = [
        '포인트_적립포인트_R3M', '포인트_이용포인트_R3M', '포인트_잔여포인트_B0M',
        '마일_적립포인트_R3M', '마일_이용포인트_R3M', '마일_잔여포인트_B0M',
        '할인건수_R3M', '할인금액_R3M', '혜택수혜금액_R3M', '혜택수혜율_R3M',
        '포인트_마일리지_환산_B0M'
    ]

    add_cols = [
        '청구금액_R3M', '이용금액_R3M_신용', '이용건수_신용_R3M',
        '잔액_신판평균한도소진율_r3m', '연체건수_R3M'
    ]

    # 존재하는 컬럼만 필터링
    existing_benefit_cols = [col for col in benefit_cols if col in df.columns]
    existing_add_cols = [col for col in add_cols if col in df.columns]

    print(f"혜택 관련 컬럼 수: {len(existing_benefit_cols)}")
    print(f"추가 컬럼 수: {len(existing_add_cols)}")

    return existing_benefit_cols, existing_add_cols


def preprocess_benefit_features(df, benefit_cols, add_cols):
    """혜택 관련 피처 전처리"""
    print("혜택 관련 피처 전처리 중...")

    # 결측치 처리
    all_cols = benefit_cols + add_cols
    df[all_cols] = df[all_cols].fillna(0)

    # 할인건수 처리
    if '할인건수_R3M' in df.columns:
        df['할인건수_R3M'] = df['할인건수_R3M'].replace('1회 이상', 1)
        df['할인건수_R3M'] = pd.to_numeric(df['할인건수_R3M'], errors='coerce').fillna(0)

    return df


def create_derived_features(df, benefit_cols, add_cols):
    """파생 변수 생성"""
    print("파생 변수 생성 중...")

    # 포인트 사용률
    if all(col in df.columns for col in ['포인트_적립포인트_R3M', '포인트_이용포인트_R3M']):
        df['포인트_사용률'] = np.where(
            df['포인트_적립포인트_R3M'] > 0,
            df['포인트_이용포인트_R3M'] / df['포인트_적립포인트_R3M'],
            0
        )

    # 마일리지 사용률
    if all(col in df.columns for col in ['마일_적립포인트_R3M', '마일_이용포인트_R3M']):
        df['마일리지_사용률'] = np.where(
            df['마일_적립포인트_R3M'] > 0,
            df['마일_이용포인트_R3M'] / df['마일_적립포인트_R3M'],
            0
        )

    # 혜택 총합
    benefit_sum_cols = [col for col in ['포인트_이용포인트_R3M', '마일_이용포인트_R3M', '할인금액_R3M']
                        if col in df.columns]

    if benefit_sum_cols:
        df['혜택_총합'] = df[benefit_sum_cols].sum(axis=1)

    # 혜택 활용률
    if all(col in df.columns for col in ['혜택_총합', '청구금액_R3M']):
        df['혜택_활용률'] = np.where(
            df['청구금액_R3M'] > 0,
            df['혜택_총합'] / df['청구금액_R3M'],
            0
        )

    # 잔여 포인트 비율
    if all(col in df.columns for col in ['포인트_적립포인트_R3M', '마일_적립포인트_R3M',
                                         '포인트_잔여포인트_B0M', '마일_잔여포인트_B0M']):
        df['잔여_포인트_비율'] = np.where(
            (df['포인트_적립포인트_R3M'] + df['마일_적립포인트_R3M']) > 0,
            (df['포인트_잔여포인트_B0M'] + df['마일_잔여포인트_B0M']) /
            (df['포인트_적립포인트_R3M'] + df['마일_적립포인트_R3M']),
            0
        )

    return df


def get_feature_columns(df, benefit_cols, add_cols):
    """최종 피처 컬럼 선택"""
    # 파생 변수 목록
    derived_cols = [
        '포인트_사용률', '마일리지_사용률', '혜택_총합', '혜택_활용률', '잔여_포인트_비율'
    ]

    # 존재하는 파생 컬럼만 필터링
    existing_derived_cols = [col for col in derived_cols if col in df.columns]

    # 최종 피처 컬럼
    feature_cols = benefit_cols + existing_derived_cols + add_cols

    print(f"최종 피처 컬럼 수: {len(feature_cols)}")

    return feature_cols


def encode_target(df, target_col='Segment'):
    """타겟 변수 인코딩"""
    if target_col not in df.columns:
        print(f"경고: {target_col} 컬럼이 데이터에 없습니다.")
        return df, None

    le = LabelEncoder()
    target_encoded = le.fit_transform(df[target_col])
    df[f'{target_col}_encoded'] = target_encoded

    # 클래스 맵핑 출력
    class_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(f"{target_col} 클래스 맵핑: {class_mapping}")

    return df, le


def main(train_path, test_path=None, output_dir="../dataset"):
    # 1. 데이터 로드
    train_df, test_df = load_data(train_path, test_path)

    # 2. 필요한 컬럼만 선택
    print("필요한 컬럼만 선택 중...")

    # 혜택 관련 컬럼 정의
    benefit_cols = [
        '포인트_적립포인트_R3M', '포인트_이용포인트_R3M', '포인트_잔여포인트_B0M',
        '마일_적립포인트_R3M', '마일_이용포인트_R3M', '마일_잔여포인트_B0M',
        '할인건수_R3M', '할인금액_R3M', '혜택수혜금액_R3M', '혜택수혜율_R3M',
        '포인트_마일리지_환산_B0M'
    ]

    # 추가 필요 컬럼
    add_cols = [
        '청구금액_R3M', '이용금액_R3M_신용', '이용건수_신용_R3M',
        '잔액_신판평균한도소진율_r3m', '연체건수_R3M', 'Segment'
    ]

    # 포인트, 마일리지, 할인, 혜택 관련 추가 컬럼
    keyword_cols = [col for col in train_df.columns if any(kw in col.lower() for kw in
                                                           ['포인트', '마일', '할인', '혜택', '적립', '이용포인트'])]

    # 훈련 데이터: 필요한 모든 컬럼 합치기 (ID 제외)
    needed_cols = list(set(benefit_cols + add_cols + keyword_cols))  # 중복 제거
    existing_cols = [col for col in needed_cols if col in train_df.columns and col != 'ID']  # ID 제외
    train_df = train_df[existing_cols].copy()

    # 테스트 데이터: 필요한 모든 컬럼 합치기 (Segment 제외, ID 포함)
    if test_df is not None:
        test_needed_cols = [col for col in needed_cols if col != 'Segment']  # Segment 제외
        if 'ID' in test_df.columns:
            test_needed_cols.append('ID')  # ID 추가
        test_needed_cols = list(set(test_needed_cols))  # 중복 제거
        test_existing_cols = [col for col in test_needed_cols if col in test_df.columns]
        test_df = test_df[test_existing_cols].copy()

    print(f"훈련 데이터 선택된 컬럼 수: {len(existing_cols)}")
    print(f"필터링 후 학습 데이터 shape: {train_df.shape}")
    if test_df is not None:
        print(f"테스트 데이터 선택된 컬럼 수: {len(test_existing_cols)}")
        print(f"필터링 후 테스트 데이터 shape: {test_df.shape}")

    # 3. 혜택 관련 피처 추출 (실제 존재하는 컬럼만)
    existing_benefit_cols, existing_add_cols = extract_benefit_features(train_df)

    # 4. 혜택 관련 피처 전처리
    train_df = preprocess_benefit_features(train_df, existing_benefit_cols, existing_add_cols)
    if test_df is not None:
        test_df = preprocess_benefit_features(test_df, existing_benefit_cols, existing_add_cols)

    # 5. 파생 변수 생성
    train_df = create_derived_features(train_df, existing_benefit_cols, existing_add_cols)
    if test_df is not None:
        test_df = create_derived_features(test_df, existing_benefit_cols, existing_add_cols)

    # 6. 최종 피처 컬럼 선택
    feature_cols = get_feature_columns(train_df, existing_benefit_cols, existing_add_cols)

    # 7. 타겟 변수 인코딩
    train_df, le = encode_target(train_df)

    # 8. 최종 데이터 저장
    os.makedirs(output_dir, exist_ok=True)
    train_output_path = os.path.join(output_dir, "point_preprocessed_train.csv")

    # 세그먼트 컬럼과 피처 컬럼만 선택하여 저장
    columns_to_save = feature_cols.copy()
    if 'Segment' in train_df.columns:
        columns_to_save.append('Segment')
    if 'ID' in train_df.columns:
        columns_to_save.append('ID')

    train_df[columns_to_save].to_csv(train_output_path, index=False)
    print(f"학습 데이터 전처리 완료. 파일 저장됨: {train_output_path}")

    if test_df is not None:
        test_output_path = os.path.join(output_dir, "point_preprocessed_test.csv")
        test_save_cols = [col for col in feature_cols if col in test_df.columns]
        if 'ID' in test_df.columns:
            test_save_cols.append('ID')
        test_df[test_save_cols].to_csv(test_output_path, index=False)
        print(f"테스트 데이터 전처리 완료. 파일 저장됨: {test_output_path}")

    return train_df, test_df, feature_cols


if __name__ == "__main__":
    train_path = "../dataset/card_train.csv"
    test_path = "../dataset/card_test.csv"  # 테스트 데이터가 없으면 None
    output_dir = "../dataset"
    main(train_path, test_path, output_dir)