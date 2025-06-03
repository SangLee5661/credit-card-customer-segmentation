# credit_risk_preprocessing.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
import os

class CreditRiskPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.imputer = SimpleImputer(strategy='median')
        self.scaler = StandardScaler()
        self.feature_selector = None
        self.selected_columns = None

    # binary_based_preprocess.py 수정 사항

    def enhanced_feature_engineering(self, df):
        """신용 도메인 특화 피처 엔지니어링 추가 - 극값 처리 강화"""
        X = df.copy()

        # ❌ 문제: 무한대만 처리하고 매우 큰 값은 처리하지 않음
        # X = X.replace([np.inf, -np.inf], 0).fillna(0)  # 기존 코드

        # ✅ 수정: 단계별 극값 처리
        print("  극값 처리 시작...")

        # 1단계: 무한대 처리
        X = X.replace([np.inf, -np.inf], np.nan)

        # 2단계: 매우 큰/작은 값 클리핑
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            # 극값 클리핑 (1e8 기준)
            if X[col].abs().max() > 1e8:
                print(f"    {col}: 극값 클리핑 적용")
                X[col] = X[col].clip(-1e8, 1e8)

        # 3단계: NaN 처리
        X = X.fillna(0)

        # 신용카드 도메인 특화 피처 생성
        numeric_cols = X.select_dtypes(include=[np.number]).columns

        #  문제: 사용률 계산에서 극값 처리 부족
        usage_keywords = ['사용', '이용', 'usage', 'used', '잔액']
        limit_keywords = ['한도', '승인', 'limit', 'approved', '크레딧']

        usage_cols = [col for col in numeric_cols if any(keyword in col.lower() for keyword in usage_keywords)]
        limit_cols = [col for col in numeric_cols if any(keyword in col.lower() for keyword in limit_keywords)]

        for i, (usage_col, limit_col) in enumerate(zip(usage_cols[:5], limit_cols[:5])):
            #  수정: 더 안전한 비율 계산
            safe_limit = np.maximum(X[limit_col], 1e-6)  # 너무 작은 값 방지

            usage_ratio = X[usage_col] / safe_limit
            usage_ratio = np.clip(usage_ratio, 0, 10)  # 비율 상한 설정
            X[f'usage_ratio_{i}'] = usage_ratio

            remaining_ratio = (X[limit_col] - X[usage_col]) / safe_limit
            remaining_ratio = np.clip(remaining_ratio, -1, 1)  # 비율 범위 제한
            X[f'remaining_ratio_{i}'] = remaining_ratio

            X[f'over_limit_{i}'] = (X[usage_col] > X[limit_col]).astype(int)

        #  문제: 로그 변환에서 극값 처리 부족
        amount_cols = [col for col in numeric_cols if any(x in col.lower() for x in ['금액', 'amount', '원', 'won'])]
        for col in amount_cols[:3]:
            if X[col].std() > 0:
                # ✅ 수정: 안전한 로그 변환
                safe_values = np.maximum(X[col], 0)
                safe_values = np.minimum(safe_values, 1e12)  # 상한 설정

                log_values = np.log1p(safe_values)
                # 로그 변환 후에도 극값 확인
                if np.isfinite(log_values).all():
                    X[f'{col}_log'] = log_values
                else:
                    print(f"    경고: {col}_log 변환에서 비정상 값 발견, 0으로 대체")
                    X[f'{col}_log'] = 0

                sqrt_values = np.sqrt(safe_values)
                X[f'{col}_sqrt'] = sqrt_values

        # 통계 집계 피처 - 안전성 강화
        selected_cols = list(numeric_cols)[:10]
        if len(selected_cols) > 0:
            feature_matrix = X[selected_cols].values

            # NaN/Inf 확인
            feature_matrix = np.nan_to_num(feature_matrix, nan=0.0, posinf=1e6, neginf=-1e6)

            X['row_mean'] = np.mean(feature_matrix, axis=1)
            X['row_std'] = np.std(feature_matrix, axis=1)
            X['row_max'] = np.max(feature_matrix, axis=1)
            X['row_min'] = np.min(feature_matrix, axis=1)
            X['row_range'] = X['row_max'] - X['row_min']

        # 상호작용 피처 - 안전성 강화
        if len(selected_cols) >= 2:
            interaction = X[selected_cols[0]] * X[selected_cols[1]]
            X['interaction_1'] = np.clip(interaction, -1e10, 1e10)

            # 안전한 나눗셈
            denominator = np.maximum(np.abs(X[selected_cols[1]]), 1e-6)
            ratio = X[selected_cols[0]] / denominator
            X['ratio_1'] = np.clip(ratio, -1e6, 1e6)

        #  최종 안전성 검사
        print("  최종 극값 검사...")
        for col in X.select_dtypes(include=[np.number]).columns:
            if np.isinf(X[col]).any():
                print(f"    {col}: 남은 무한대 값 0으로 대체")
                X[col] = X[col].replace([np.inf, -np.inf], 0)

            if X[col].isna().any():
                print(f"    {col}: 남은 NaN 값 0으로 대체")
                X[col] = X[col].fillna(0)

        return X

    def preprocess(self, df, is_training=True, target_column='Segment'):
        df = df.copy()

        # 먼저 ID와 타겟 백업
        id_col = df['ID'].copy() if 'ID' in df.columns else None
        y = df[target_column].copy() if is_training and target_column in df.columns else None

        # 그 다음 불필요한 컬럼 제거
        drop_cols = ['Unnamed: 0.1', 'Unnamed: 0', 'Segment.1']
        df = df.drop(columns=[col for col in drop_cols if col in df.columns], errors='ignore')

        # ID, Segment 컬럼 처리
        id_col = df['ID'] if 'ID' in df.columns else None
        if is_training:
            y = df[target_column].copy()
        else:
            y = None
        df = df.drop(columns=['ID', target_column], errors='ignore')

        # 범주형 처리
        for col in df.select_dtypes(include='object').columns:
            if is_training:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le:
                    df[col] = df[col].astype(str)
                    mask = df[col].isin(le.classes_)
                    df.loc[mask, col] = le.transform(df.loc[mask, col])
                    df.loc[~mask, col] = 0

        # 결측치
        if is_training:
            df = pd.DataFrame(self.imputer.fit_transform(df), columns=df.columns)
        else:
            df = pd.DataFrame(self.imputer.transform(df), columns=df.columns)

        # 기존 파생변수 생성 (사용률 관련 피처)
        usage_cols = [col for col in df.columns if '이용금액' in col or '사용금액' in col]
        limit_cols = [col for col in df.columns if '한도' in col]
        for i, (u, l) in enumerate(zip(usage_cols[:3], limit_cols[:3])):
            safe_limit = np.where(df[l] <= 0, 1, df[l])
            df[f'usage_ratio_{i}'] = np.clip(df[u] / safe_limit, 0, 2)

        # 추가 피처 엔지니어링 호출
        df = self.enhanced_feature_engineering(df)

        # 정규화
        if is_training:
            df = pd.DataFrame(self.scaler.fit_transform(df), columns=df.columns)
        else:
            df = pd.DataFrame(self.scaler.transform(df), columns=df.columns)

        # 피처 선택
        if is_training:
            self.feature_selector = SelectKBest(score_func=f_classif, k=min(100, df.shape[1]))
            df = pd.DataFrame(self.feature_selector.fit_transform(df, y), index=df.index)
            self.selected_columns = self.feature_selector.get_support(indices=True)
        else:
            df = pd.DataFrame(self.feature_selector.transform(df), index=df.index)

        return df, y, id_col

def save_preprocessed_data(train_df, test_df, output_dir="../dataset"):
    preprocessor = CreditRiskPreprocessor()
    X_train, y_train, _ = preprocessor.preprocess(train_df, is_training=True)
    X_test, _, test_ids = preprocessor.preprocess(test_df, is_training=False)

    os.makedirs(output_dir, exist_ok=True)

    # 학습 데이터 저장 (Segment 유지, ID 제거)
    X_train['Segment'] = y_train
    X_train.to_csv(os.path.join(output_dir, "binary_preprocessed_train.csv"), index=False)

    # 테스트 데이터 저장 (ID 유지, Segment 제거)
    if test_ids is not None:
        X_test.insert(0, 'ID', test_ids.values)
    X_test.to_csv(os.path.join(output_dir, "binary_preprocessed_test.csv"), index=False)

def main(train_path, test_path, output_dir):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    save_preprocessed_data(train_df, test_df, output_dir)

    # 전처리 결과 다시 로딩해서 반환
    train_df_out = pd.read_csv(os.path.join(output_dir, "binary_preprocessed_train.csv"))
    test_df_out = pd.read_csv(os.path.join(output_dir, "binary_preprocessed_test.csv"))
    return train_df_out, test_df_out

if __name__ == "__main__":
    train_path = "../dataset/card_train.csv"
    test_path = "../dataset/card_test.csv"
    output_dir = "../dataset"

    main(train_path, test_path, output_dir)