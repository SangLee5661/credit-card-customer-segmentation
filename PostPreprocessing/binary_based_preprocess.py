import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
import os
import warnings

warnings.filterwarnings('ignore')


class CreditRiskPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.imputer = SimpleImputer(strategy='median')
        self.scaler = StandardScaler()
        self.feature_selector = None

    def enhanced_feature_engineering(self, df, is_training=True):
        """개선된 피처 엔지니어링 - 신용 도메인 특화"""
        X = df.copy()

        # 불필요한 컬럼 제거
        drop_cols = ['ID', 'Unnamed: 0.1', 'Segment.1', 'Unnamed: 0', 'Segment']
        X = X.drop(columns=[col for col in drop_cols if col in X.columns], errors='ignore')

        # 범주형 변수 처리
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if is_training:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                self.label_encoders[col] = le
            else:
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    X[col] = X[col].astype(str)
                    mask = X[col].isin(le.classes_)
                    X.loc[mask, col] = le.transform(X.loc[mask, col])
                    X.loc[~mask, col] = 0

        # 결측치 처리
        if is_training:
            self.imputer = SimpleImputer(strategy='median')
            X_imputed = self.imputer.fit_transform(X)
        else:
            X_imputed = self.imputer.transform(X)

        X = pd.DataFrame(X_imputed, columns=X.columns, index=X.index)

        # 신용카드 도메인 특화 피처 생성
        numeric_cols = X.select_dtypes(include=[np.number]).columns

        # 사용률/한도 관련 피처
        usage_keywords = ['사용', '이용', 'usage', 'used', '잔액']
        limit_keywords = ['한도', '승인', 'limit', 'approved', '크레딧']

        usage_cols = [col for col in numeric_cols if any(keyword in col.lower() for keyword in usage_keywords)]
        limit_cols = [col for col in numeric_cols if any(keyword in col.lower() for keyword in limit_keywords)]

        for i, (usage_col, limit_col) in enumerate(zip(usage_cols[:5], limit_cols[:5])):
            safe_limit = np.where(X[limit_col] <= 0, 1, X[limit_col])
            X[f'usage_ratio_{i}'] = np.clip(X[usage_col] / safe_limit, 0, 2)
            X[f'remaining_ratio_{i}'] = np.clip((X[limit_col] - X[usage_col]) / safe_limit, 0, 1)
            X[f'over_limit_{i}'] = (X[usage_col] > X[limit_col]).astype(int)

        # 금액 규모별 그룹화
        amount_cols = [col for col in numeric_cols if any(x in col.lower() for x in ['금액', 'amount', '원', 'won'])]
        for col in amount_cols[:3]:
            if X[col].std() > 0:
                X[f'{col}_log'] = np.log1p(np.maximum(0, X[col]))
                X[f'{col}_sqrt'] = np.sqrt(np.maximum(0, X[col]))

        # 통계 집계 피처
        selected_cols = list(numeric_cols)[:10]
        feature_matrix = X[selected_cols].values

        X['row_mean'] = np.mean(feature_matrix, axis=1)
        X['row_std'] = np.std(feature_matrix, axis=1)
        X['row_max'] = np.max(feature_matrix, axis=1)
        X['row_min'] = np.min(feature_matrix, axis=1)
        X['row_range'] = X['row_max'] - X['row_min']

        # 상호작용 피처
        if len(selected_cols) >= 2:
            X['interaction_1'] = X[selected_cols[0]] * X[selected_cols[1]]
            X['ratio_1'] = X[selected_cols[0]] / (X[selected_cols[1]] + 1)

        # 무한값/결측값 처리
        X = X.replace([np.inf, -np.inf], 0)
        X = X.fillna(0)

        return X

    def preprocess(self, df, is_training=True, target_column='Segment'):
        """전체 전처리 파이프라인"""
        # 데이터 복사 및 ID/타겟 백업
        X = df.copy()
        id_col = X['ID'].copy() if 'ID' in X.columns else None
        y = X[target_column].copy() if is_training and target_column in X.columns else None

        # 피처 엔지니어링 적용
        print(" 피처 엔지니어링 적용...")
        X = self.enhanced_feature_engineering(X, is_training)
        print(f" 피처 수: {X.shape[1]}")

        # 스케일링 적용
        print(" 스케일링 적용...")
        if is_training:
            X = pd.DataFrame(self.scaler.fit_transform(X), columns=X.columns, index=X.index)
        else:
            X = pd.DataFrame(self.scaler.transform(X), columns=X.columns, index=X.index)

        # 피처 선택
        if is_training and y is not None:
            print(" 주요 피처 선택...")
            n_features = min(100, X.shape[1])
            self.feature_selector = SelectKBest(score_func=f_classif, k=n_features)
            X_selected = self.feature_selector.fit_transform(X, y)
            print(f" 선택된 피처 수: {X_selected.shape[1]}")

            # 선택된 피처로 DataFrame 재구성
            selected_indices = self.feature_selector.get_support(indices=True)
            selected_feature_names = X.columns[selected_indices]
            X = pd.DataFrame(X_selected, index=X.index, columns=selected_feature_names)
        elif self.feature_selector is not None:
            X_selected = self.feature_selector.transform(X)
            selected_indices = self.feature_selector.get_support(indices=True)
            selected_feature_names = X.columns[selected_indices]
            X = pd.DataFrame(X_selected, index=X.index, columns=selected_feature_names)

        return X, y, id_col


def save_preprocessed_data(train_df, test_df, output_dir="../dataset"):
    """전처리된 데이터 저장"""
    print(" 전처리된 데이터 저장 중...")

    preprocessor = CreditRiskPreprocessor()

    # 학습 데이터 전처리
    X_train, y_train, _ = preprocessor.preprocess(train_df, is_training=True)

    # 테스트 데이터 전처리
    X_test, _, test_ids = preprocessor.preprocess(test_df, is_training=False)

    # 출력 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)

    # 학습 데이터 저장 (Segment 추가)
    train_output = X_train.copy()
    if y_train is not None:
        train_output['Segment'] = y_train
    train_output.to_csv(os.path.join(output_dir, "preprocessed_train.csv"), index=False)
    print(f"  학습 데이터 저장 완료: {train_output.shape}")

    # 테스트 데이터 저장 (ID 추가)
    test_output = X_test.copy()
    if test_ids is not None:
        test_output.insert(0, 'ID', test_ids.values)
    test_output.to_csv(os.path.join(output_dir, "preprocessed_test.csv"), index=False)
    print(f"  테스트 데이터 저장 완료: {test_output.shape}")

    return train_output, test_output


def main(train_path, test_path, output_dir):
    """메인 실행 함수"""
    print(" 신용위험도 분류를 위한 데이터 전처리 시스템 🏦")

    # 데이터 로드
    print(f" 데이터 로드 중: {train_path}, {test_path}")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    print(f"  학습 데이터: {train_df.shape}")
    print(f"  테스트 데이터: {test_df.shape}")

    if 'Segment' in train_df.columns:
        print(f"  타겟 분포:\n{train_df['Segment'].value_counts()}")

    # 전처리 및 저장
    train_df_processed, test_df_processed = save_preprocessed_data(train_df, test_df, output_dir)

    print(" 처리 완료!")
    return train_df_processed, test_df_processed


if __name__ == "__main__":
    train_path = "../dataset/card_train.csv"
    test_path = "../dataset/card_test.csv"
    output_dir = "../dataset"

    main(train_path, test_path, output_dir)