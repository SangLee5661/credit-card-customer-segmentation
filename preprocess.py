import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, train_test_split
from imblearn.over_sampling import BorderlineSMOTE, SMOTE
from collections import Counter
import pickle
import warnings
import re
from CardClassification.utils.utils import set_seed
warnings.filterwarnings('ignore')


def prepare_preprocessed_data(data_path):
    """이미 전처리된 데이터를 준비하는 함수"""
    print(" 전처리된 데이터 로드 중...")

    # 데이터 로드
    df = pd.read_csv(data_path)
    print(f"전처리된 데이터 크기: {df.shape}")

    # 초기 결측치 확인
    initial_missing = df.isna().sum().sum()
    if initial_missing > 0:
        print(f" 초기 결측치 수: {initial_missing}")
        print(" 컬럼별 결측치 비율 (>0%):")
        missing_cols = df.columns[df.isna().any()].tolist()
        for col in missing_cols:
            missing_pct = df[col].isna().mean() * 100
            print(f"  - {col}: {missing_pct:.2f}%")

    # ID 컬럼 제거 (있는 경우)
    if 'ID' in df.columns:
        df = df.drop(columns=['ID'])

    # 타겟 컬럼 확인
    if 'Segment' not in df.columns:
        print("Error: 'Segment' 컬럼이 없습니다.")
        return None, None

    # 레이블 인코딩 (필요한 경우)
    if df['Segment'].dtype == 'object':
        df['Segment'] = LabelEncoder().fit_transform(df['Segment'].astype(str))

    if '연령' in df.columns and df['연령'].dtype == 'object':
        df['연령'] = LabelEncoder().fit_transform(df['연령'].astype(str))

    # 남아있는 모든 object 타입 컬럼 처리
    object_cols = df.select_dtypes(include=['object']).columns
    if len(object_cols) > 0:
        print(f" 발견된 {len(object_cols)}개의 추가 object 타입 컬럼 처리 중...")

        for col in object_cols:
            print(f"  - {col} 처리 중...")
            # 숫자로 변환 시도
            try:
                # 숫자 형식의 문자열인지 확인 (예: '1', '2.5')
                df[col] = pd.to_numeric(df[col], errors='raise')
                print(f"    숫자로 변환됨: {col}")
                continue
            except:
                pass

            # 특정 패턴 확인 및 처리
            # 예: '1회 이상'과 같은 형식
            if df[col].str.contains('회 이상').any():
                df[col] = df[col].str.replace('회 이상', '').astype(float)
                print(f"    '회 이상' 패턴 변환됨: {col}")
                continue

            # 나머지는 레이블 인코딩
            try:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                unique_values = df[col].nunique()
                print(f"    레이블 인코딩됨: {col} (고유값 {unique_values}개)")
            except Exception as e:
                print(f"    변환 실패, 컬럼 제거됨: {col} - {str(e)}")
                df = df.drop(columns=[col])

    # 철저한 결측치 처리
    print(" 결측치 처리 중...")

    # 1. 무한대 값을 NaN으로 변환
    df = df.replace([np.inf, -np.inf], np.nan)

    # 2. 각 컬럼 타입에 맞는 결측치 처리
    for col in df.columns:
        missing_count = df[col].isna().sum()
        if missing_count > 0:
            print(f"  - {col}: {missing_count}개 결측치 처리 중")

            if pd.api.types.is_numeric_dtype(df[col]):
                # 수치형 컬럼: 중앙값으로 채우기
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                print(f"    수치형 컬럼 - 중앙값({median_val})으로 채움")

            elif pd.api.types.is_categorical_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
                # 범주형 컬럼: 최빈값으로 채우기
                mode_val = df[col].mode()[0]
                df[col] = df[col].fillna(mode_val)
                print(f"    범주형 컬럼 - 최빈값({mode_val})으로 채움")

            else:
                # 기타 타입: 0으로 채우기
                df[col] = df[col].fillna(0)
                print(f"    기타 타입 - 0으로 채움")

    # 3. 결측치 처리 후 확인
    final_missing = df.isna().sum().sum()
    if final_missing > 0:
        print(f" 경고: 처리 후에도 {final_missing}개의 결측치가 남아있습니다.")
        print(" 모든 결측치를 0으로 강제 대체합니다.")
        df = df.fillna(0)
    else:
        print(" 모든 결측치가 성공적으로 처리되었습니다.")

    # 특성과 타겟 분리
    X = df.drop(columns=['Segment'])
    y = df['Segment']

    # 전체 클래스 강제 포함: y는 항상 0~4 클래스 포함하도록
    full_classes = np.arange(5)
    y = pd.Categorical(y, categories=full_classes).codes

    print(f"데이터 준비 완료: {X.shape}, 타겟 분포: {dict(Counter(y))}")
    return X, y

def conservative_augmentation(X, y, max_ratio=3, min_samples=50):
    """보수적 증강 함수"""
    # pandas DataFrame/Series를 numpy array로 변환
    X = X.values if hasattr(X, 'values') else X
    y = y.values if hasattr(y, 'values') else y

    counts = Counter(y)
    majority_size = max(counts.values())

    # 보수적 목표 설정
    sampling_strategy = {}
    for cls, count in counts.items():
        if count < min_samples:
            target = min(count * max_ratio, majority_size // 20)
            if target > count:
                sampling_strategy[cls] = target

    if not sampling_strategy:
        print(" 증강 대상 클래스가 없습니다.")
        return X, y

    print(f" 증강 목표: {sampling_strategy}")

    # 극소수 클래스와 일반 클래스 분리
    min_neighbors = min([counts[cls] - 1 for cls in sampling_strategy.keys()])
    k_neighbors = max(1, min(3, min_neighbors))

    very_small_classes = {cls: target for cls, target in sampling_strategy.items()
                          if counts[cls] <= 5}
    other_classes = {cls: target for cls, target in sampling_strategy.items()
                     if counts[cls] > 5}

    X_result, y_result = np.array(X), np.array(y)

    # 극소수 클래스: 일반 SMOTE
    if very_small_classes:
        try:
            smote_regular = SMOTE(
                sampling_strategy=very_small_classes,
                random_state=42,
                k_neighbors=k_neighbors
            )
            X_result, y_result = smote_regular.fit_resample(X_result, y_result)
            print(f" 극소수 클래스 증강 완료: {very_small_classes}")
        except Exception as e:
            print(f" 극소수 클래스 증강 실패: {e}")

    # 일반 클래스: BorderlineSMOTE
    if other_classes:
        try:
            smote_border = BorderlineSMOTE(
                sampling_strategy=other_classes,
                random_state=42,
                k_neighbors=min(5, k_neighbors + 2)
            )
            X_result, y_result = smote_border.fit_resample(X_result, y_result)
            print(f" 일반 클래스 증강 완료: {other_classes}")
        except Exception as e:
            print(f" 일반 클래스 증강 실패: {e}")

    return X_result, y_result


def create_fold_datasets(data_path, output_dir, n_splits=10, preprocess_type=""):
    """폴드별 데이터셋 생성 및 저장"""

    # 전처리 유형에 기반한 출력 디렉토리 생성
    preprocess_dir = os.path.join(output_dir, preprocess_type) if preprocess_type else output_dir
    os.makedirs(preprocess_dir, exist_ok=True)

    # 1. 전처리된 데이터 준비
    X, y = prepare_preprocessed_data(data_path)

    if X is None or y is None:
        print(f"오류: {data_path}에서 데이터를 준비할 수 없습니다.")
        return None

    # 2. 전체 데이터를 8:2로 분할 (Test set 분리)
    print("\n Train/Test 분할 (8:2)...")
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # pandas Series/DataFrame을 numpy array로 변환
    X_trainval = X_trainval.values if hasattr(X_trainval, 'values') else X_trainval
    X_test = X_test.values if hasattr(X_test, 'values') else X_test
    y_trainval = y_trainval.values if hasattr(y_trainval, 'values') else y_trainval
    y_test = y_test.values if hasattr(y_test, 'values') else y_test

    # 스케일러 적용
    scaler = StandardScaler()
    X_trainval_scaled = scaler.fit_transform(X_trainval)
    X_test_scaled = scaler.transform(X_test)

    # Test set 저장
    np.save(os.path.join(preprocess_dir, 'X_test.npy'), X_test_scaled)
    np.save(os.path.join(preprocess_dir, 'y_test.npy'), y_test)

    # 스케일러 저장
    with open(os.path.join(preprocess_dir, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)

    print(f" Test set 저장 완료: {X_test.shape}")
    print(f" Test set 분포: {dict(Counter(y_test))}")

    # 3. N-Fold Cross Validation 설정
    print(f"\n {n_splits}-Fold 데이터셋 생성 중...")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    fold_info = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_trainval_scaled, y_trainval)):
        print(f"\n Fold {fold_idx + 1}/{n_splits} 처리 중...")

        # Train/Validation 분할
        X_train_fold = X_trainval_scaled[train_idx]
        X_val_fold = X_trainval_scaled[val_idx]
        y_train_fold = y_trainval[train_idx]
        y_val_fold = y_trainval[val_idx]

        print(f"   Train: {X_train_fold.shape}, Val: {X_val_fold.shape}")
        print(f"   Train 분포: {dict(Counter(y_train_fold))}")
        print(f"   Val 분포: {dict(Counter(y_val_fold))}")

        # 4. Train 데이터만 증강
        print("   Train 데이터 증강 중...")
        X_train_aug, y_train_aug = conservative_augmentation(X_train_fold, y_train_fold)

        print(f"   증강 후 Train: {X_train_aug.shape}")
        print(f"   증강 후 분포: {dict(Counter(y_train_aug))}")

        # 5. 폴드별 데이터 저장
        fold_dir = os.path.join(preprocess_dir, f'fold_{fold_idx + 1}')
        os.makedirs(fold_dir, exist_ok=True)

        # 증강된 Train 데이터 저장
        np.save(os.path.join(fold_dir, 'X_train_aug.npy'), X_train_aug)
        np.save(os.path.join(fold_dir, 'y_train_aug.npy'), y_train_aug)

        # 원본 Train 데이터도 저장 (비교용)
        np.save(os.path.join(fold_dir, 'X_train_orig.npy'), X_train_fold)
        np.save(os.path.join(fold_dir, 'y_train_orig.npy'), y_train_fold)

        # Validation 데이터 저장
        np.save(os.path.join(fold_dir, 'X_val.npy'), X_val_fold)
        np.save(os.path.join(fold_dir, 'y_val.npy'), y_val_fold)

        # 폴드 정보 저장
        fold_info.append({
            'fold': fold_idx + 1,
            'train_orig_shape': X_train_fold.shape,
            'train_aug_shape': X_train_aug.shape,
            'val_shape': X_val_fold.shape,
            'train_orig_dist': dict(Counter(y_train_fold)),
            'train_aug_dist': dict(Counter(y_train_aug)),
            'val_dist': dict(Counter(y_val_fold))
        })

        print(f"   Fold {fold_idx + 1} 저장 완료")

    # 6. 전체 정보 저장
    summary = {
        'preprocess_type': preprocess_type,
        'total_samples': len(X),
        'features': X.shape[1],
        'n_splits': n_splits,
        'test_shape': X_test.shape,
        'test_dist': dict(Counter(y_test)),
        'fold_info': fold_info
    }

    with open(os.path.join(preprocess_dir, 'dataset_summary.pkl'), 'wb') as f:
        pickle.dump(summary, f)

    print(f"\n{preprocess_type} 전처리 데이터셋 처리 완료!")
    print(f"저장 위치: {preprocess_dir}")
    print(f"총 {n_splits}개 폴드 + 1개 테스트셋 생성")

    return summary


def process_all_preprocessed_datasets(datasets_dict, output_dir='./fold_datasets', n_splits=10):
    """모든 전처리 데이터셋에 대해 폴드 생성 및 증강 수행"""

    results = {}

    for preprocess_type, data_path in datasets_dict.items():
        print(f"\n{'=' * 60}")
        print(f" {preprocess_type.upper()} 전처리 데이터셋 처리 시작")
        print(f"{'=' * 60}")

        # 해당 전처리 방식의 데이터에 대해 폴드 생성
        summary = create_fold_datasets(
            data_path=data_path,
            output_dir=output_dir,
            n_splits=n_splits,
            preprocess_type=preprocess_type
        )

        if summary:
            results[preprocess_type] = summary

    # 전체 결과 요약
    print("\n" + "=" * 60)
    print("전체 처리 결과 요약")
    print("=" * 60)

    for preprocess_type, summary in results.items():
        print(f"\n{preprocess_type.upper()} 전처리 데이터셋:")
        print(f"  - 총 샘플 수: {summary['total_samples']:,}")
        print(f"  - 특성 수: {summary['features']}")
        print(f"  - 테스트셋 크기: {summary['test_shape']}")
        print(f"  - 저장 위치: {os.path.join(output_dir, preprocess_type)}")

    return results


# 실행 예시
if __name__ == "__main__":
    set_seed(42)
    # 전처리된 데이터셋 경로
    datasets = {
        "timeseries": "./data/timeseries_preprocessed_train.csv",
        "lifecycle": "./data/lifecycle_preprocessed_train.csv",
        "point": "./data/point_preprocessed_train.csv",
        "credit": "./data/credit_preprocessed_train.csv",
        "binary": "./data/preprocessed_train.csv",
    }

    output_dir = "./data/fold_datasets"

    # 모든 전처리 데이터셋에 대해 처리
    results = process_all_preprocessed_datasets(datasets, output_dir, n_splits=10)