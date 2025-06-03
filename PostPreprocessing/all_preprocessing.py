import os
import time
from datetime import datetime

# 세 가지 전처리 모듈 import
import timeseries_based_preprocessing
import lifecycle_based_preprocessing
import point_based_preprocessing
from CardClassification.utils.utils import set_seed
import binary_based_preprocess
import credit_grade_based_preprocessing

def run_all_preprocessing(train_path, test_path=None, output_dir="../dataset"):
    """
    세 가지 전처리 방식을 모두 실행하는 함수

    Parameters:
    -----------
    train_path : str
        학습 데이터 경로
    test_path : str, optional
        테스트 데이터 경로
    output_dir : str, optional
        출력 데이터 저장 경로
    """
    # 출력 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)

    # 시작 시간 기록
    start_time = time.time()
    print(f"\n===== 전처리 시작: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====")

    # 1. 시계열 기반 전처리 실행
    print("\n\n===== 시계열 기반 전처리 시작 =====")
    timeseries_train_output_path = os.path.join(output_dir, "timeseries_preprocessed_train.csv")
    timeseries_test_output_path = os.path.join(output_dir, "timeseries_preprocessed_test.csv")

    # 테스트 데이터 경로가 있는 경우 (test_path가 None이 아닌 경우)
    if test_path:
        timeseries_train_df, timeseries_test_df = timeseries_based_preprocessing.main(
            train_path,
            timeseries_train_output_path,
            test_path,
            timeseries_test_output_path
        )
        print(f"시계열 기반 전처리 완료:")
        print(f"  - 훈련 데이터: {timeseries_train_output_path} (shape: {timeseries_train_df.shape})")
        print(f"  - 테스트 데이터: {timeseries_test_output_path} (shape: {timeseries_test_df.shape})")
    else:
        # 테스트 데이터가 없는 경우
        timeseries_train_df = timeseries_based_preprocessing.main(
            train_path,
            timeseries_train_output_path
        )
        timeseries_test_df = None
        print(f"시계열 기반 전처리 완료: {timeseries_train_output_path} (shape: {timeseries_train_df.shape})")

    # 2. 라이프사이클 기반 전처리 실행
    print("\n\n===== 라이프사이클 기반 전처리 시작 =====")
    lifecycle_train_df, lifecycle_test_df = lifecycle_based_preprocessing.main(
        train_path, test_path, output_dir
    )
    print("라이프사이클 기반 전처리 완료")

    # 3. 포인트/혜택 기반 전처리 실행
    print("\n\n===== 포인트/혜택 기반 전처리 시작 =====")
    point_train_df, point_test_df, point_features = point_based_preprocessing.main(
        train_path, test_path, output_dir
    )
    print("포인트/혜택 기반 전처리 완료")

    # 4. 이진 분류 기반 전처리 실행
    print("\n\n===== 이진 분류 기반 전처리 시작 =====")
    binary_train_df, binary_test_df = binary_based_preprocess.main(
        train_path, test_path, output_dir
    )
    print("이진 분류 기반 전처리 완료")

    # 5. 신용등급 기반 전처리 실행
    print("\n\n===== 신용등급 기반 전처리 시작 =====")
    credit_train_df, credit_test_df = credit_grade_based_preprocessing.main(
        train_path, test_path, output_dir
    )
    print("신용등급 기반 전처리 완료")
    # 전처리 완료 정보 출력
    elapsed_time = time.time() - start_time
    print(f"\n===== 모든 전처리 완료: {elapsed_time:.2f}초 소요 =====")
    print(f"결과 파일 저장 위치: {output_dir}")

    # results 딕셔너리에 저장할 때
    results = {
        "timeseries": {
            "train": timeseries_train_df,
            "test": timeseries_test_df
        },
        "lifecycle": {
            "train": lifecycle_train_df,
            "test": lifecycle_test_df
        },
        "point": {
            "train": point_train_df,
            "test": point_test_df,
            "features": point_features
        },
        "binary": {
            "train": binary_train_df,
            "test": binary_test_df
        },
        "credit": {
            "train": credit_train_df,
            "test": credit_test_df
        }
    }

    return results


if __name__ == "__main__":
    # 경로 설정
    train_path = "../dataset/card_train.csv"
    test_path = "../dataset/card_test.csv"  # 테스트 데이터가 없으면 None으로 설정
    output_dir = "../dataset"

    set_seed(42)

    # 모든 전처리 실행
    results = run_all_preprocessing(train_path, test_path, output_dir)

    print("\n생성된 데이터셋 정보:")
    # 시계열 전처리 결과 출력
    if results['timeseries']['train'] is not None:
        print(f"- 시계열 전처리 훈련 데이터: shape={results['timeseries']['train'].shape}")
    if results['timeseries']['test'] is not None:
        print(f"- 시계열 전처리 테스트 데이터: shape={results['timeseries']['test'].shape}")

    # 라이프사이클 전처리 결과 출력
    if results['lifecycle']['train'] is not None:
        print(f"- 라이프사이클 전처리 훈련 데이터: shape={results['lifecycle']['train'].shape}")
    if results['lifecycle']['test'] is not None:
        print(f"- 라이프사이클 전처리 테스트 데이터: shape={results['lifecycle']['test'].shape}")

    # 포인트 전처리 결과 출력
    if results['point']['train'] is not None:
        print(f"- 포인트 기반 전처리 훈련 데이터: shape={results['point']['train'].shape}")
    if results['point']['test'] is not None:
        print(f"- 포인트 기반 전처리 테스트 데이터: shape={results['point']['test'].shape}")
    if 'features' in results['point'] and results['point']['features'] is not None:
        print(f"- 포인트 기반 추출 피처 수: {len(results['point']['features'])}")

    # 이진 전처리 결과 출력
    if results['binary']['train'] is not None:
        print(f"- 이진 분류 전처리 훈련 데이터: shape={results['binary']['train'].shape}")
    if results['binary']['test'] is not None:
        print(f"- 이진 분류 전처리 테스트 데이터: shape={results['binary']['test'].shape}")

    # 신용등급 전처리 결과 출력
    if results['credit']['train'] is not None:
        print(f"- 신용등급 전처리 훈련 데이터: shape={results['credit']['train'].shape}")
    if results['credit']['test'] is not None:
        print(f"- 신용등급 전처리 테스트 데이터: shape={results['credit']['test'].shape}")