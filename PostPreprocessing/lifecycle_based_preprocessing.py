import re

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os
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


def convert_amount_columns(train_df, test_df=None):
    """이용금액 컬럼들을 숫자형으로 변환"""
    print("이용금액 컬럼 숫자형 변환 중...")
    amount_cols = [c for c in train_df.columns if '이용금액' in c]

    for col in amount_cols:
        train_df[col] = pd.to_numeric(train_df[col], errors='coerce')
        if test_df is not None and col in test_df.columns:
            test_df[col] = pd.to_numeric(test_df[col], errors='coerce')

    return train_df, test_df, amount_cols


def add_time_features(df, amount_cols=None):
    """시계열(기간별) 파생 피처 생성 (R12M, R6M, R3M, B0M 등)"""
    print("시계열 파생 피처 생성 중...")
    df = df.copy()

    for base in ['일시불', '할부', 'CA', '체크', '카드론']:
        try:
            r12 = f'이용금액_{base}_R12M'
            r6 = f'이용금액_{base}_R6M'
            r3 = f'이용금액_{base}_R3M'
            b0 = f'이용금액_{base}_B0M'

            if all(x in df.columns for x in [r12, r6, r3, b0]):
                df[f'{base}_3M12M_비율'] = df[r3] / (df[r12] + 1e-5)
                df[f'{base}_3M6M_비율'] = df[r3] / (df[r6] + 1e-5)
                df[f'{base}_B0M3M_비율'] = df[b0] / (df[r3] + 1e-5)
                df[f'{base}_3M_증감'] = df[r3] - df[r6]
                df[f'{base}_12M_월평균'] = df[r12] / 12
        except Exception as e:
            print(f"  경고: {base} 파생변수 생성 중 오류 - {str(e)}")

    return df


def add_category_features(df, amount_cols=None):
    """카테고리별 파생 피처 생성"""
    print("카테고리별 파생 피처 생성 중...")
    df = df.copy()

    if amount_cols is None:
        amount_cols = [c for c in df.columns if '이용금액' in c]

    # 홈케어 관련 컬럼
    homecare_cols = [c for c in ['납부_관리비이용금액', '납부_가스전기료이용금액', '납부_보험료이용금액']
                     if c in df.columns]

    if homecare_cols:
        df['홈케어_합계'] = df[homecare_cols].sum(axis=1)

    # 카테고리별 합계
    for cat in ['쇼핑', '교통', '여유', '납부']:
        cols = [c for c in amount_cols if c.startswith(f'{cat}_') and c in df.columns]
        if cols:
            df[f'{cat}_합계'] = df[cols].sum(axis=1)

    # 총 이용금액
    df['총_이용금액'] = df[[c for c in amount_cols if c in df.columns]].sum(axis=1)

    # 카테고리별 비율
    for cat in ['쇼핑', '교통', '여유', '납부', '홈케어']:
        col_sum = f'{cat}_합계'
        if col_sum in df.columns:
            df[f'{cat}_비율'] = df[col_sum] / (df['총_이용금액'] + 1e-5)
            df[f'{cat}_비율_log'] = np.log1p(df[f'{cat}_비율'])
            df[f'{cat}_비율_sq'] = df[f'{cat}_비율'] ** 2

    # 연령 관련 처리
    if '연령' in df.columns:
        df['연령'] = pd.to_numeric(df['연령'], errors='coerce')
        df['연령대'] = (df['연령'].fillna(0) // 10) * 10

    # 고액결제 비율
    df['고액결제비율'] = (df[amount_cols] > 100000).sum(axis=1) / len(amount_cols)

    # 연령과 카테고리 결합 피처
    if '쇼핑_비율' in df.columns and '연령대' in df.columns:
        df['연령x쇼핑'] = df['연령대'] * df['쇼핑_비율']

    if '여유_비율' in df.columns and '연령대' in df.columns:
        df['연령x여유'] = df['연령대'] * df['여유_비율']

    if '쇼핑_비율' in df.columns and '교통_비율' in df.columns:
        df['쇼핑/교통'] = df['쇼핑_비율'] / (df['교통_비율'] + 1e-5)

    return df


def prepare_lifestyle_features(train_df, test_df=None):
    """라이프스타일 관련 피처 추출 및 전처리"""
    print("라이프스타일 피처 준비 중...")

    # 기본 컬럼 및 파생 컬럼 지정
    base_cols = ['연령', '남녀구분코드', '거주시도명', '직장시도명', 'Life_Stage']
    add_cols = [
        '쇼핑_합계', '교통_합계', '여유_합계', '납부_합계', '홈케어_합계', '총_이용금액',
        '쇼핑_비율', '교통_비율', '여유_비율', '납부_비율', '홈케어_비율', '연령대', '고액결제비율',
        '연령x쇼핑', '연령x여유', '쇼핑/교통'
    ]

    # 시계열 파생 피처 자동 포함
    time_cols = [c for c in train_df.columns if any(x in c for x in
                                                    ['3M12M_비율', '3M6M_비율', 'B0M3M_비율',
                                                     '3M_증감', '12M_월평균'])]

    # 테스트 데이터가 있으면 공통 컬럼만 선택
    if test_df is not None:
        lifestyle_cols = [col for col in (base_cols + add_cols + time_cols)
                          if col in train_df.columns and col in test_df.columns]
    else:
        lifestyle_cols = [col for col in (base_cols + add_cols + time_cols)
                          if col in train_df.columns]

    print(f"라이프스타일 피처 수: {len(lifestyle_cols)}")

    return lifestyle_cols


def preprocess_features(train_df, test_df=None, lifestyle_cols=None):
    """결측치 처리, 인코딩, 스케일링"""
    print("피처 전처리 중...")

    if lifestyle_cols is None:
        # 모든 컬럼 사용
        lifestyle_cols = train_df.columns.tolist()
        if 'Segment' in lifestyle_cols:
            lifestyle_cols.remove('Segment')
        if 'Segment.1' in lifestyle_cols:
            lifestyle_cols.remove('Segment.1')
        if 'ID' in lifestyle_cols:
            lifestyle_cols.remove('ID')

    # 결측치 처리
    for col in lifestyle_cols:
        if col in train_df.columns:
            if train_df[col].dtype == 'O':
                train_df[col] = train_df[col].fillna('미상')
                if test_df is not None and col in test_df.columns:
                    test_df[col] = test_df[col].fillna('미상')
            else:
                median = train_df[col].median()
                train_df[col] = train_df[col].fillna(median)
                if test_df is not None and col in test_df.columns:
                    test_df[col] = test_df[col].fillna(median)

    # 범주형 컬럼 인코딩
    cat_cols = [col for col in ['남녀구분코드', '거주시도명', '직장시도명', 'Life_Stage', '연령대']
                if col in lifestyle_cols]

    for col in cat_cols:
        if col in train_df.columns:
            le = LabelEncoder()
            train_df[col] = le.fit_transform(train_df[col].astype(str))
            if test_df is not None and col in test_df.columns:
                test_df[col] = le.transform(test_df[col].astype(str))

    # 수치형 컬럼 처리
    num_cols = [col for col in lifestyle_cols if col not in cat_cols and col != '연령']

    for col in num_cols:
        if col in train_df.columns:
            # 음수 클리핑
            train_df[col] = train_df[col].clip(lower=0)
            if test_df is not None and col in test_df.columns:
                test_df[col] = test_df[col].clip(lower=0)

    # 로그 변환
    for col in num_cols:
        if col in train_df.columns:
            train_df[col] = np.log1p(train_df[col])
            if test_df is not None and col in test_df.columns:
                test_df[col] = np.log1p(test_df[col])

    # 이상치 처리
    for col in num_cols:
        if col in train_df.columns:
            median = train_df[col].median()
            train_df[col] = train_df[col].replace([np.inf, -np.inf], np.nan).fillna(median)
            if test_df is not None and col in test_df.columns:
                test_df[col] = test_df[col].replace([np.inf, -np.inf], np.nan).fillna(median)

    # 스케일링
    if '연령' in train_df.columns and '연령' in lifestyle_cols:
        num_with_age = num_cols + ['연령']
    else:
        num_with_age = num_cols

    if len(num_with_age) > 0:
        scaler = StandardScaler()
        train_df[num_with_age] = scaler.fit_transform(train_df[num_with_age])
        if test_df is not None:
            test_cols = [col for col in num_with_age if col in test_df.columns]
            if len(test_cols) > 0:
                test_df[test_cols] = scaler.transform(test_df[test_cols])

    return train_df, test_df


def main(train_path, test_path=None, output_dir="../dataset"):
    # 1. 데이터 로드
    train_df, test_df = load_data(train_path, test_path)

    # 2. 이용금액 컬럼 변환
    train_df, test_df, amount_cols = convert_amount_columns(train_df, test_df)

    # 3. 필요한 컬럼만 선택
    print("필요한 컬럼만 선택 중...")

    # 기본 컬럼 정의
    base_cols = ['연령', '남녀구분코드', '거주시도명', '직장시도명', 'Life_Stage', 'Segment']

    # 이용금액 컬럼 (시계열 데이터)
    time_pattern = r'(R3M|R6M|R12M|B0M|B1M|B2M|B5M|3M|6M|24M)$'
    time_cols = [col for col in train_df.columns if re.search(time_pattern, col) and '이용금액' in col]

    # 카테고리별 컬럼
    category_cols = [col for col in train_df.columns if
                     any(cat in col for cat in ['쇼핑', '교통', '여유', '납부', '관리비', '가스전기료', '보험료'])]

    # 훈련 데이터: 필요한 모든 컬럼 합치기 (ID 제외)
    needed_cols = base_cols + amount_cols + time_cols + category_cols
    needed_cols = list(set(needed_cols))  # 중복 제거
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
    # 이후 기존 처리 계속
    # 4. 시계열 파생 피처 생성
    train_df = add_time_features(train_df)
    if test_df is not None:
        test_df = add_time_features(test_df)

    # 5. 카테고리별 파생 피처 생성
    train_df = add_category_features(train_df, amount_cols)
    if test_df is not None:
        test_df = add_category_features(test_df, amount_cols)

    # 6. 라이프스타일 피처 준비
    lifestyle_cols = prepare_lifestyle_features(train_df, test_df)

    # 7. 피처 전처리
    train_df, test_df = preprocess_features(train_df, test_df, lifestyle_cols)

    # 8. 최종 데이터 저장
    os.makedirs(output_dir, exist_ok=True)
    train_output_path = os.path.join(output_dir, "lifecycle_preprocessed_train.csv")
    train_df.to_csv(train_output_path, index=False)
    print(f"학습 데이터 전처리 완료. 파일 저장됨: {train_output_path}")

    if test_df is not None:
        test_output_path = os.path.join(output_dir, "lifecycle_preprocessed_test.csv")
        test_df.to_csv(test_output_path, index=False)
        print(f"테스트 데이터 전처리 완료. 파일 저장됨: {test_output_path}")

    return train_df, test_df

if __name__ == "__main__":
    train_path = "../dataset/card_train.csv"
    test_path = "../dataset/card_test.csv"  # 테스트 데이터가 없으면 None
    output_dir = "../dataset"
    main(train_path, test_path, output_dir)