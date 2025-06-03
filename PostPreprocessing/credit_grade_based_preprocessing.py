import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import zscore
import warnings
import os
from datetime import datetime

class Config:
    """전처리 설정을 한 곳에서 관리"""
    # 전처리 임계값
    Z_SCORE_THRESHOLD = 3
    CORRELATION_THRESHOLD = 0.95
    VARIANCE_THRESHOLD = 0.01
    MIN_SAMPLES_AFTER_OUTLIER = 100

    # 시각화 설정
    FIGURE_SIZE_LARGE = (15, 10)
    FIGURE_SIZE_MEDIUM = (12, 8)

    # 타겟 컬럼
    TARGET_COLUMN = 'Segment'

    # 선택할 컬럼
    SELECTED_COLUMNS = [
        '연체건수_R6M', '연체건수_R3M', '연체잔액_B0M', '연체일수_B1M', '연체원금_B1M',
        '최종연체회차', '연체일수_최근', '연체원금_최근', 'RV_평균잔액_R6M', 'RV_최대잔액_R6M',
        'CA이자율_할인전', 'CL이자율_할인전', 'RV일시불이자율_할인전', 'RV현금서비스이자율_할인전',
        '카드론이용금액_누적', '카드론이용건수_누적', '카드론이용월수_누적', '최초카드론이용경과월',
        '카드이용한도금액', '한도증액금액_R12M', '한도증액횟수_R12M', '상향가능한도금액',
        '상향가능CA한도금액', '일시상환론한도금액', '월상환론한도금액', '한도심사요청건수',
        '한도요청거절건수', '카드론동의여부', '회원여부_연체', '회원여부_이용가능_카드론',
        '이용거절여부_카드론', 'Segment', '카드이용한도금액_B1M', '카드이용한도금액_B2M',
        '연체감액여부_R3M', '시장단기연체여부_R6M', 'rv최초시작후경과일', 'RV약정청구율',
        'RV최소결제비율'
    ]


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

class CardDefaultPreprocessor:
    """신용카드 연체 예측 전처리"""

    def __init__(self, config=None):
        self.config = config or Config()
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.variance_selector = None

        # 전처리 정보 저장
        self.median_values = {}
        self.removed_features = []
        self.final_features = []

    def preprocess_data(self, df):
        """전체 전처리 과정"""
        print(" 전처리 시작")
        print(f" 원본 데이터: {df.shape}")

        df = df.copy()

        # 1. 컬럼 선택
        df = self._select_columns(df)

        # 2. 이진 값 변환
        df = self._convert_binary_values(df)

        # 3. 문자형 컬럼 제거 (타겟 제외)
        df = self._remove_non_numeric_columns(df)

        # 4. 이상치 표기값 처리
        df = self._handle_outlier_values(df)

        # 5. 결측치 처리
        df = self._handle_missing_values(df)

        # 6. 파생 변수 생성
        df = self._create_derived_features(df)

        # 7. Z-score 이상치 제거
        df = self._remove_zscore_outliers(df)

        # 8. 타겟 분리 및 인코딩
        X, y = self._separate_and_encode_target(df)

        # 9. 높은 상관관계 변수 제거
        X = self._remove_high_correlation_features(X)

        # 10. 낮은 분산 변수 제거
        X = self._remove_low_variance_features(X)

        print(f" 전처리 완료: {X.shape}")
        return X, y

    def _select_columns(self, df):
        """컬럼 선택"""
        available_cols = [col for col in self.config.SELECTED_COLUMNS if col in df.columns]
        missing_cols = [col for col in self.config.SELECTED_COLUMNS if col not in df.columns]

        if missing_cols:
            print(f" 누락된 컬럼 ({len(missing_cols)}개): {missing_cols[:5]}...")

        return df[available_cols].copy()

    def _convert_binary_values(self, df):
        """이진 문자값 변환"""
        binary_map = {'Y': 1, 'N': 0, '있음': 1, '없음': 0}
        return df.replace(binary_map)

    def _remove_non_numeric_columns(self, df):
        """문자형 컬럼 제거 (타겟 제외)"""
        non_numeric_cols = df.select_dtypes(exclude=["int", "float"]).columns.tolist()
        if self.config.TARGET_COLUMN in non_numeric_cols:
            non_numeric_cols.remove(self.config.TARGET_COLUMN)

        if non_numeric_cols:
            df = df.drop(columns=non_numeric_cols)
            self.removed_features.extend(non_numeric_cols)
            print(f" 문자형 컬럼 제거: {len(non_numeric_cols)}개")

        return df

    def _handle_outlier_values(self, df):
        """이상치 표기값 처리"""
        outlier_values = [-999999, 99999999, -99]
        numeric_cols = df.select_dtypes(include=["int", "float"]).columns
        numeric_cols = numeric_cols.drop(self.config.TARGET_COLUMN, errors='ignore')

        before_nulls = df[numeric_cols].isnull().sum().sum()
        df[numeric_cols] = df[numeric_cols].replace(outlier_values, np.nan)
        after_nulls = df[numeric_cols].isnull().sum().sum()

        print(f"🔧 이상치 표기값 처리: {after_nulls - before_nulls}개 값을 결측치로 변환")
        return df

    def _handle_missing_values(self, df):
        """결측치 처리"""
        numeric_cols = df.select_dtypes(include=["int", "float"]).columns
        numeric_cols = numeric_cols.drop(self.config.TARGET_COLUMN, errors='ignore')

        total_nulls = df[numeric_cols].isnull().sum().sum()

        for col in numeric_cols:
            null_count = df[col].isnull().sum()
            if null_count > 0:
                median_val = df[col].median()
                self.median_values[col] = median_val
                df[col] = df[col].fillna(median_val)

        print(f"🔧 결측치 처리: {total_nulls}개를 median으로 대체")
        return df

    def _create_derived_features(self, df):
        """파생 변수 생성"""
        created_features = []

        # 연체율
        if all(col in df.columns for col in ['연체잔액_B0M', 'RV_최대잔액_R6M']):
            df['연체율'] = df['연체잔액_B0M'] / (df['RV_최대잔액_R6M'] + 1)
            created_features.append('연체율')

        # 한도사용률
        if all(col in df.columns for col in ['RV_최대잔액_R6M', '카드이용한도금액']):
            df['한도사용률'] = df['RV_최대잔액_R6M'] / (df['카드이용한도금액'] + 1)
            created_features.append('한도사용률')

        # 카드론사용률
        if all(col in df.columns for col in ['카드론이용금액_누적', '카드이용한도금액']):
            df['카드론사용률'] = df['카드론이용금액_누적'] / (df['카드이용한도금액'] + 1)
            created_features.append('카드론사용률')

        # 한도대비연체율
        if all(col in df.columns for col in ['연체원금_B1M', '카드이용한도금액']):
            df['한도대비연체율'] = df['연체원금_B1M'] / (df['카드이용한도금액'] + 1)
            created_features.append('한도대비연체율')

        if created_features:
            print(f" 파생 변수 생성: {len(created_features)}개 ({created_features})")

        return df

    def _remove_zscore_outliers(self, df):
        """Z-score 기반 이상치 제거"""
        numeric_cols = df.select_dtypes(include='number').columns
        numeric_cols = numeric_cols.drop(self.config.TARGET_COLUMN, errors='ignore')

        if len(numeric_cols) > 0:
            z_scores = np.abs(zscore(df[numeric_cols], nan_policy='omit'))
            mask = (z_scores < self.config.Z_SCORE_THRESHOLD).all(axis=1)

            if mask.sum() >= self.config.MIN_SAMPLES_AFTER_OUTLIER:
                outliers_removed = len(df) - mask.sum()
                df = df.loc[mask].reset_index(drop=True)
                print(f" Z-score 이상치 제거: {outliers_removed}개 행 제거")
            else:
                print(f"️ Z-score 이상치 제거 건너뜀")

        return df

    def _separate_and_encode_target(self, df):
        """타겟 분리 및 인코딩"""
        X = df.drop(columns=[self.config.TARGET_COLUMN])
        y_original = df[self.config.TARGET_COLUMN]

        # 타겟 인코딩
        y = self.label_encoder.fit_transform(y_original)

        # 클래스 분포 출력
        class_counts = pd.Series(y_original).value_counts().sort_index()
        print(f" 타겟 클래스 분포:")
        for class_val, count in class_counts.items():
            percentage = (count / len(y_original)) * 100
            print(f"   {class_val}: {count:,}개 ({percentage:.1f}%)")

        return X, y

    def _remove_high_correlation_features(self, X):
        """높은 상관관계 변수 제거"""
        if len(X.columns) <= 1:
            return X

        corr_matrix = X.corr().abs()
        upper_triangle = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )

        high_corr_features = []
        for column in upper_triangle.columns:
            high_corr_cols = upper_triangle.index[
                upper_triangle[column] > self.config.CORRELATION_THRESHOLD
            ].tolist()
            high_corr_features.extend(high_corr_cols)

        high_corr_features = list(set(high_corr_features))

        if high_corr_features:
            X = X.drop(columns=high_corr_features)
            self.removed_features.extend(high_corr_features)
            print(f" 높은 상관관계 변수 제거: {len(high_corr_features)}개")

        return X

    def _remove_low_variance_features(self, X):
        """낮은 분산 변수 제거"""
        if len(X.columns) == 0:
            return X

        self.variance_selector = VarianceThreshold(threshold=self.config.VARIANCE_THRESHOLD)

        columns_before = X.columns.tolist()
        X_filtered = self.variance_selector.fit_transform(X)
        selected_columns = X.columns[self.variance_selector.get_support()].tolist()

        removed_var_features = [col for col in columns_before if col not in selected_columns]

        if removed_var_features:
            self.removed_features.extend(removed_var_features)
            print(f" 낮은 분산 변수 제거: {len(removed_var_features)}개")

        X = pd.DataFrame(X_filtered, columns=selected_columns)
        self.final_features = X.columns.tolist()

        return X


    def scale_features(self, X_train, X_test=None):
        """특성 스케일링"""
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=X_train.columns
        )

        if X_test is not None:
            X_test_scaled = pd.DataFrame(
                self.scaler.transform(X_test),
                columns=X_test.columns
            )
            return X_train_scaled, X_test_scaled

        return X_train_scaled

def main(train_path, test_path=None, output_dir="../dataset"):
    # 1. 데이터 로드
    train_df, test_df = load_data(train_path, test_path)

    # 2. 전처리 클래스 초기화 및 학습 데이터 전처리
    preprocessor = CardDefaultPreprocessor()
    X_train, y_train = preprocessor.preprocess_data(train_df)

    # 3. 테스트 데이터 전처리
    if test_df is not None:
        print("테스트 데이터 전처리 중...")
        test_df = test_df.copy()

        test_ids = test_df['ID'].copy() if 'ID' in test_df.columns else None

        test_df = preprocessor._select_columns(test_df)
        test_df = preprocessor._convert_binary_values(test_df)
        test_df = preprocessor._remove_non_numeric_columns(test_df)
        test_df = preprocessor._handle_outlier_values(test_df)

        for col in test_df.columns:
            if col in preprocessor.median_values:
                test_df[col] = test_df[col].fillna(preprocessor.median_values[col])

        test_df = preprocessor._create_derived_features(test_df)
        test_df = test_df[preprocessor.final_features] if preprocessor.final_features else test_df


    # 4. 스케일링
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, test_df if test_df is not None else None)

    # 5. 최종 저장
    os.makedirs(output_dir, exist_ok=True)

    # 학습 데이터: Segment 유지, ID 제거
    train_out_path = os.path.join(output_dir, "credit_preprocessed_train.csv")
    X_train_scaled['Segment'] = y_train
    if 'ID' in X_train_scaled.columns:
        X_train_scaled = X_train_scaled.drop(columns=['ID'])
    X_train_scaled.to_csv(train_out_path, index=False)
    print(f"학습 데이터 저장 완료: {train_out_path}")

    # 테스트 데이터: ID 유지, Segment 제거
    # 테스트 데이터: ID 유지, Segment 제거
    if test_df is not None:
        test_out_path = os.path.join(output_dir, "credit_preprocessed_test.csv")

        if test_ids is not None:
            X_test_scaled.insert(0, 'ID', test_ids.values)

        if 'Segment' in X_test_scaled.columns:
            X_test_scaled = X_test_scaled.drop(columns=['Segment'])

        X_test_scaled.to_csv(test_out_path, index=False)
        print(f"테스트 데이터 저장 완료: {test_out_path}")

    return X_train_scaled, X_test_scaled if test_df is not None else None

if __name__ == "__main__":
    train_path = "../dataset/card_train.csv"
    test_path = "../dataset/card_test.csv"
    output_dir = "../dataset"
    main(train_path, test_path, output_dir)