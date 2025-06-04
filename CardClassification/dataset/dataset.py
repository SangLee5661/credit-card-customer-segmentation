"""
CardClassification 데이터셋 클래스
"""

import os
import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


class Dataset:
    """
    일반 데이터셋 클래스
    CSV 파일을 로드하고 전처리하는 기능 제공
    """

    def __init__(self, csv_path, target_column, test_size=0.2, random_state=42,
                 scale=True, encode_labels=True, use_existing_split=False,
                 fold_dir=None, fold_num=None):
        self.csv_path = csv_path
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        self.scale = scale
        self.encode_labels = encode_labels
        self.use_existing_split = use_existing_split
        self.fold_dir = fold_dir
        self.fold_num = fold_num

        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

        if use_existing_split and fold_dir and fold_num:
            self.load_existing_split()
        else:
            self.load_and_prepare()

    def load_existing_split(self):
        """이미 분할된 데이터 로드"""
        print(f" Loading existing split from: {self.fold_dir}")

        try:
            fold_dir = os.path.join(self.fold_dir, f'fold_{self.fold_num}')

            # 폴드 데이터 로드
            self.X_train = np.load(os.path.join(fold_dir, 'X_train_orig.npy'))
            self.y_train = np.load(os.path.join(fold_dir, 'y_train_orig.npy'))
            self.X_val = np.load(os.path.join(fold_dir, 'X_val.npy'))
            self.y_val = np.load(os.path.join(fold_dir, 'y_val.npy'))

            # 테스트 데이터 로드
            self.X_test = np.load(os.path.join(self.fold_dir, 'X_test.npy'))
            self.y_test = np.load(os.path.join(self.fold_dir, 'y_test.npy'))

            # 전체 데이터 구성 (선택적)
            self.X = np.vstack([self.X_train, self.X_val, self.X_test])
            self.y = np.concatenate([self.y_train, self.y_val, self.y_test])

            print(f" Existing split loaded successfully")
            print(f"   Train: {self.X_train.shape}")
            print(f"   Val: {self.X_val.shape}")
            print(f"   Test: {self.X_test.shape}")

        except Exception as e:
            raise RuntimeError(f"Error loading existing split: {e}")

    def load_and_prepare(self):
        """CSV 파일을 로드하고 전처리"""
        print(f" Loading data from: {self.csv_path}")

        # CSV 파일 로드
        df = pd.read_csv(self.csv_path)

        # 타겟 분리
        if self.target_column in df.columns:
            X = df.drop(columns=[self.target_column])
            y = df[self.target_column]

            # 레이블 인코딩
            if self.encode_labels and y.dtype == 'object':
                y = self.label_encoder.fit_transform(y)
        else:
            X = df
            y = None
            print(f" Warning: Target column '{self.target_column}' not found in the data")

        # ID 컬럼 제거 (있는 경우)
        if 'ID' in X.columns:
            X = X.drop(columns=['ID'])

        # 기타 object 타입 컬럼 처리
        for col in X.select_dtypes(include=['object']).columns:
            try:
                X[col] = pd.to_numeric(X[col], errors='coerce')
            except:
                if self.encode_labels:
                    le = LabelEncoder()
                    X[col] = le.fit_transform(X[col].astype(str))

        # 결측치 처리
        X = X.fillna(X.median())

        # 훈련/테스트 분할
        if y is not None:
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
            )
        else:
            self.X_train, self.X_test = train_test_split(
                X, test_size=self.test_size, random_state=self.random_state
            )
            self.y_train = self.y_test = None

        # 스케일링
        if self.scale:
            self.X_train = pd.DataFrame(
                self.scaler.fit_transform(self.X_train),
                columns=self.X_train.columns
            )
            self.X_test = pd.DataFrame(
                self.scaler.transform(self.X_test),
                columns=self.X_test.columns
            )

        self.X = X
        self.y = y

        print(f" Data loaded and prepared successfully")
        print(f"   Full data: {X.shape}")
        print(f"   Train: {self.X_train.shape}")
        print(f"   Test: {self.X_test.shape}")

    def get_data(self):
        """전처리된 데이터 반환"""
        return {
            'X_train': self.X_train,
            'y_train': self.y_train,
            'X_test': self.X_test,
            'y_test': self.y_test,
            'X': self.X,
            'y': self.y
        }


class AugmentedDataset:
    """
    증강된 폴드 데이터를 다루는 클래스
    """

    def __init__(self, fold_dir="./fold_datasets"):
        self.fold_dir = fold_dir
        self.summary = None
        self.scaler = None

        self.load_summary()
        self.load_scaler()

    def load_summary(self):
        """데이터셋 요약 정보 로드"""
        summary_path = os.path.join(self.fold_dir, 'dataset_summary.pkl')

        if not os.path.exists(summary_path):
            raise FileNotFoundError(f"Dataset summary not found: {summary_path}")

        with open(summary_path, 'rb') as f:
            self.summary = pickle.load(f)

        print(f"   Dataset Summary Loaded:")
        print(f"   Total samples: {self.summary['total_samples']:,}")
        print(f"   Features: {self.summary['features']}")
        print(f"   Folds: {self.summary['n_splits']}")
        print(f"   Test shape: {self.summary['test_shape']}")

    def load_scaler(self):
        """스케일러 로드"""
        scaler_path = os.path.join(self.fold_dir, 'scaler.pkl')

        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler not found: {scaler_path}")

        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)

    def load_fold_data(self, fold_num):
        """특정 폴드 데이터 로드"""
        fold_dir = os.path.join(self.fold_dir, f'fold_{fold_num}')

        if not os.path.exists(fold_dir):
            raise FileNotFoundError(f"Fold directory not found: {fold_dir}")

        try:
            data = {
                'X_train_aug': np.load(os.path.join(fold_dir, 'X_train_aug.npy')),
                'y_train_aug': np.load(os.path.join(fold_dir, 'y_train_aug.npy')),
                'X_train_orig': np.load(os.path.join(fold_dir, 'X_train_orig.npy')),
                'y_train_orig': np.load(os.path.join(fold_dir, 'y_train_orig.npy')),
                'X_val': np.load(os.path.join(fold_dir, 'X_val.npy')),
                'y_val': np.load(os.path.join(fold_dir, 'y_val.npy'))
            }

            print(f"   Fold {fold_num} data loaded successfully")
            print(f"   Train (Aug): {data['X_train_aug'].shape}")
            print(f"   Train (Orig): {data['X_train_orig'].shape}")
            print(f"   Validation: {data['X_val'].shape}")

            return data

        except Exception as e:
            raise RuntimeError(f"Error loading fold {fold_num} data: {e}")

    def load_test_data(self):
        """테스트 데이터 로드"""
        try:
            X_test = np.load(os.path.join(self.fold_dir, 'X_test.npy'))
            y_test = np.load(os.path.join(self.fold_dir, 'y_test.npy'))

            print(f" Test data loaded: {X_test.shape}")

            return X_test, y_test

        except Exception as e:
            raise RuntimeError(f"Error loading test data: {e}")

    def get_fold_info(self, fold_num=None):
        """폴드 정보 반환"""
        if fold_num is None:
            return self.summary['fold_info']
        else:
            fold_info = [info for info in self.summary['fold_info'] if info['fold'] == fold_num]
            return fold_info[0] if fold_info else None

    def compare_original_vs_augmented(self, fold_num):
        """원본 vs 증강 데이터 비교"""
        fold_data = self.load_fold_data(fold_num)
        fold_info = self.get_fold_info(fold_num)

        print(f"\n Fold {fold_num} - Original vs Augmented Comparison")
        print("=" * 50)

        print(" Sample Counts:")
        print(f"   Original Train: {fold_data['X_train_orig'].shape[0]:,}")
        print(f"   Augmented Train: {fold_data['X_train_aug'].shape[0]:,}")
        print(f"   Validation: {fold_data['X_val'].shape[0]:,}")

        print("\n Class Distributions:")
        print("   Original Train:", fold_info['train_orig_dist'])
        print("   Augmented Train:", fold_info['train_aug_dist'])
        print("   Validation:", fold_info['val_dist'])

        # 증강 비율 계산
        aug_ratio = fold_data['X_train_aug'].shape[0] / fold_data['X_train_orig'].shape[0]
        print(f"\n Augmentation Ratio: {aug_ratio:.2f}x")

        return fold_data, fold_info

    def get_available_folds(self):
        """사용 가능한 폴드 목록 반환"""
        available_folds = []

        for i in range(1, self.summary['n_splits'] + 1):
            fold_dir = os.path.join(self.fold_dir, f'fold_{i}')
            if os.path.exists(fold_dir):
                available_folds.append(i)

        return available_folds

    def validate_dataset(self):
        """데이터셋 유효성 검증"""
        print(" Validating dataset...")

        issues = []

        # 1. 요약 파일 확인
        if self.summary is None:
            issues.append("Dataset summary not loaded")

        # 2. 스케일러 확인
        if self.scaler is None:
            issues.append("Scaler not loaded")

        # 3. 테스트 데이터 확인
        try:
            X_test, y_test = self.load_test_data()
            if X_test.shape[0] == 0:
                issues.append("Empty test dataset")
        except Exception as e:
            issues.append(f"Test data issue: {e}")

        # 4. 폴드 데이터 확인
        available_folds = self.get_available_folds()
        expected_folds = list(range(1, self.summary['n_splits'] + 1))

        missing_folds = set(expected_folds) - set(available_folds)
        if missing_folds:
            issues.append(f"Missing folds: {missing_folds}")

        # 5. 각 폴드 데이터 완성도 확인
        for fold in available_folds[:3]:  # 처음 3개 폴드만 확인
            try:
                fold_data = self.load_fold_data(fold)
                required_keys = ['X_train_aug', 'y_train_aug', 'X_train_orig', 'y_train_orig', 'X_val', 'y_val']

                for key in required_keys:
                    if key not in fold_data or fold_data[key].shape[0] == 0:
                        issues.append(f"Fold {fold}: Missing or empty {key}")

            except Exception as e:
                issues.append(f"Fold {fold}: {e}")

        # 결과 출력
        if issues:
            print(" Validation Issues Found:")
            for issue in issues:
                print(f"   - {issue}")
            return False
        else:
            print("    Dataset validation passed!")
            print(f"   Available folds: {available_folds}")
            return True


# 테스트 함수
def test_augmented_dataset(fold_dir):
    """AugmentedDataset 테스트 함수"""
    try:
        print(" Testing AugmentedDataset...")

        # 1. 데이터셋 로드
        ads = AugmentedDataset(fold_dir)

        # 2. 유효성 검증
        ads.validate_dataset()

        # 3. 첫 번째 폴드 데이터 로드 테스트
        fold_data = ads.load_fold_data(1)

        # 4. 비교 분석
        ads.compare_original_vs_augmented(1)

        # 5. 테스트 데이터 로드
        X_test, y_test = ads.load_test_data()

        print(" AugmentedDataset test completed successfully!")

    except Exception as e:
        print(f" AugmentedDataset test failed: {e}")


if __name__ == "__main__":
    # 테스트 실행
    test_augmented_dataset("./fold_datasets")