import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, train_test_split
from imblearn.over_sampling import BorderlineSMOTE, SMOTE
from collections import Counter
import pickle
import warnings
from CardClassification.config import Config as c
warnings.filterwarnings('ignore')


def preprocess_data(data_path):
    """기본 전처리 함수"""
    print("📊 데이터 로드 및 기본 전처리 중...")

    # 데이터 로드
    df = pd.read_csv(data_path)
    print(f"원본 데이터 크기: {df.shape}")

    # 레이블 인코딩
    df['연령'] = LabelEncoder().fit_transform(df['연령'].astype(str))
    df['Segment'] = LabelEncoder().fit_transform(df['Segment'].astype(str))

    # object 타입 컬럼 제거 (Segment, 연령 제외)
    object_cols = [col for col in df.select_dtypes(include=['object']).columns
                   if col not in ['연령', 'Segment']]
    if object_cols:
        print(f"제거할 object 컬럼: {object_cols}")
        df = df.drop(columns=object_cols)

    # 결측치 처리
    df = df.fillna(df.median(numeric_only=True))

    # 특성과 타겟 분리
    X = df.drop(columns=['Segment'])
    y = df['Segment']

    # pandas DataFrame/Series를 numpy array로 변환
    X = X.values
    y = y.values

    print(f"전처리 후 데이터: {X.shape}, 타겟 분포: {dict(Counter(y))}")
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
        print("❌ 증강 대상 클래스가 없습니다.")
        return X, y

    print(f"📈 증강 목표: {sampling_strategy}")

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
            print(f"✅ 극소수 클래스 증강 완료: {very_small_classes}")
        except Exception as e:
            print(f"⚠️ 극소수 클래스 증강 실패: {e}")

    # 일반 클래스: BorderlineSMOTE
    if other_classes:
        try:
            smote_border = BorderlineSMOTE(
                sampling_strategy=other_classes,
                random_state=42,
                k_neighbors=min(5, k_neighbors + 2)
            )
            X_result, y_result = smote_border.fit_resample(X_result, y_result)
            print(f"✅ 일반 클래스 증강 완료: {other_classes}")
        except Exception as e:
            print(f"⚠️ 일반 클래스 증강 실패: {e}")

    return X_result, y_result


def create_fold_datasets(data_path, output_dir='./fold_datasets', n_splits=10):
    """폴드별 데이터셋 생성 및 저장"""

    # 출력 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)

    # 1. 기본 전처리
    X, y = preprocess_data(data_path)

    # 2. 전체 데이터를 8:2로 분할 (Test set 분리)
    print("\n🎯 Train/Test 분할 (8:2)...")
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # pandas Series를 numpy array로 변환 (인덱싱 문제 해결)
    X_trainval = X_trainval.values if hasattr(X_trainval, 'values') else X_trainval
    X_test = X_test.values if hasattr(X_test, 'values') else X_test
    y_trainval = y_trainval.values if hasattr(y_trainval, 'values') else y_trainval
    y_test = y_test.values if hasattr(y_test, 'values') else y_test

    # 스케일러 저장 (전체 trainval 데이터로 학습)
    scaler = StandardScaler()
    X_trainval_scaled = scaler.fit_transform(X_trainval)
    X_test_scaled = scaler.transform(X_test)

    # Test set 저장 (원본 그대로)
    np.save(os.path.join(output_dir, 'X_test.npy'), X_test_scaled)
    np.save(os.path.join(output_dir, 'y_test.npy'), y_test)

    # 스케일러 저장
    with open(os.path.join(output_dir, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)

    print(f"✅ Test set 저장 완료: {X_test.shape}")
    print(f"Test set 분포: {dict(Counter(y_test))}")

    # 3. 10-Fold Cross Validation 설정
    print(f"\n🔄 {n_splits}-Fold 데이터셋 생성 중...")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    fold_info = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_trainval_scaled, y_trainval)):
        print(f"\n📁 Fold {fold_idx + 1}/{n_splits} 처리 중...")

        # Train/Validation 분할
        X_train_fold = X_trainval_scaled[train_idx]
        X_val_fold = X_trainval_scaled[val_idx]
        y_train_fold = y_trainval[train_idx]
        y_val_fold = y_trainval[val_idx]

        print(f"   Train: {X_train_fold.shape}, Val: {X_val_fold.shape}")
        print(f"   Train 분포: {dict(Counter(y_train_fold))}")
        print(f"   Val 분포: {dict(Counter(y_val_fold))}")

        # 4. Train 데이터만 증강
        print("   🎯 Train 데이터 증강 중...")
        X_train_aug, y_train_aug = conservative_augmentation(X_train_fold, y_train_fold)

        print(f"   증강 후 Train: {X_train_aug.shape}")
        print(f"   증강 후 분포: {dict(Counter(y_train_aug))}")

        # 5. 폴드별 데이터 저장
        fold_dir = os.path.join(output_dir, f'fold_{fold_idx + 1}')
        os.makedirs(fold_dir, exist_ok=True)

        # 증강된 Train 데이터 저장
        np.save(os.path.join(fold_dir, 'X_train_aug.npy'), X_train_aug)
        np.save(os.path.join(fold_dir, 'y_train_aug.npy'), y_train_aug)

        # 원본 Train 데이터도 저장 (비교용)
        np.save(os.path.join(fold_dir, 'X_train_orig.npy'), X_train_fold)
        np.save(os.path.join(fold_dir, 'y_train_orig.npy'), y_train_fold)

        # Validation 데이터 저장 (원본 그대로)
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

        print(f"   ✅ Fold {fold_idx + 1} 저장 완료")

    # 6. 전체 정보 저장
    summary = {
        'total_samples': len(X),
        'features': X.shape[1],
        'n_splits': n_splits,
        'test_shape': X_test.shape,
        'test_dist': dict(Counter(y_test)),
        'fold_info': fold_info
    }

    with open(os.path.join(output_dir, 'dataset_summary.pkl'), 'wb') as f:
        pickle.dump(summary, f)

    print(f"\n🎉 전체 처리 완료!")
    print(f"📁 저장 위치: {output_dir}")
    print(f"📊 총 {n_splits}개 폴드 + 1개 테스트셋 생성")

    return summary

# 실행 예시
if __name__ == "__main__":
    # 데이터 경로
    data_path = c.TRAIN_PATH
    output_dir = r".\CardClassification\fold_datasets"

    # 폴드별 데이터셋 생성
    summary = create_fold_datasets(data_path, output_dir, n_splits=10)

    # 결과 확인
    print("\n" + "=" * 60)
    print("📋 DATASET CREATION SUMMARY")
    print("=" * 60)
    print(f"총 샘플 수: {summary['total_samples']:,}")
    print(f"특성 수: {summary['features']}")
    print(f"폴드 수: {summary['n_splits']}")
    print(f"테스트셋 크기: {summary['test_shape']}")
    print(f"테스트셋 분포: {summary['test_dist']}")