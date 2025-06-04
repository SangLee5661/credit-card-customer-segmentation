"""
CardClassification 개별 접근법 추론 스크립트
- 각 접근법별로 개별 서브미션 파일 생성
"""
import os
import argparse
import warnings
import joblib
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

from CardClassification.utils import set_seed
from CardClassification.dataset import AugmentedDataset

# 경고 메시지 무시
warnings.filterwarnings("ignore")

# 클래스 인덱스와 알파벳 레이블 매핑
MAP_NUM_TO_ALPHA = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}


def parse_args():
    """명령행 인자 파싱"""
    parser = argparse.ArgumentParser(description="CardClassification 개별 접근법 추론")
    parser.add_argument("--test_csv", default="./data/preprocessed_test.csv",
                        help="원본 테스트 CSV 파일 경로")
    parser.add_argument("--data_dir", default="./data",
                        help="전처리된 테스트 데이터 디렉토리 경로")
    parser.add_argument("--fold_dir", default="./dataset/fold_datasets",
                        help="폴드 데이터셋 디렉토리 경로")
    parser.add_argument("--model_dir", default="./results",
                        help="학습된 모델 디렉토리 경로")
    parser.add_argument("--output_dir", default="./submissions",
                        help="결과 저장 디렉토리 경로")
    parser.add_argument("--approaches", nargs="+",
                        default=["binary", "timeseries", "credit", "lifecycle", "point", "two_stage"],
                        help="사용할 접근 방식 목록")
    parser.add_argument("--model_type", default="tuned_with_weights",
                        choices=["no_weights", "with_weights", "tuned_with_weights"],
                        help="사용할 모델 타입")
    parser.add_argument("--seed", type=int, default=42, help="난수 시드")

    return parser.parse_args()


def load_preproc_test_data(preproc_type, data_dir, fold_dir):
    """특정 전처리 방식의 테스트 데이터 로드 및 전처리"""
    print(f"\n{preproc_type} 접근법 데이터 준비 중...")

    # 전처리된 테스트 CSV 파일 경로
    test_csv = os.path.join(data_dir, f"{preproc_type}_preprocessed_test.csv")

    if not os.path.exists(test_csv):
        print(f"  경고: {test_csv} 파일을 찾을 수 없습니다.")
        return None

    try:
        # 테스트 데이터 로드
        df_test = pd.read_csv(test_csv)
        print(f"  테스트 데이터 로드: {df_test.shape}")

        # ID 컬럼 따로 저장 (있는 경우)
        if "ID" in df_test.columns:
            ids = df_test["ID"].values
            df_test = df_test.drop(columns=["ID"])
        else:
            ids = None

        # 해당 전처리 방식의 스케일러 로드
        try:
            preproc_fold_dir = os.path.join(fold_dir, preproc_type)
            scaler_path = os.path.join(preproc_fold_dir, "scaler.pkl")

            if os.path.exists(scaler_path):
                with open(scaler_path, "rb") as f:
                    scaler = pickle.load(f)

                # 스케일링 적용
                X_test = scaler.transform(df_test)
                print(f"  스케일러 적용 완료: {X_test.shape}")
            else:
                # 스케일러 없는 경우 원본 데이터 사용
                X_test = df_test.values
                print(f"  스케일러를 찾을 수 없어 원본 데이터 사용: {X_test.shape}")
        except Exception as e:
            print(f"  스케일러 적용 중 오류: {e}")
            X_test = df_test.values

        return {"X_test": X_test, "ids": ids, "df_test": df_test}

    except Exception as e:
        print(f"  데이터 로드 중 오류: {e}")
        return None


def load_model(model_dir, approach, model_type="tuned_with_weights"):
    """특정 접근 방식의 모델 로드"""
    print(f"\n{approach} 접근법 모델 로드 중...")

    # 모델 파일 경로
    model_path = os.path.join(model_dir, approach, f"model_{model_type}.pkl")

    if not os.path.exists(model_path):
        print(f"  경고: {model_path} 파일을 찾을 수 없습니다.")

        # 대체 모델 타입 시도
        alt_types = ["with_weights", "no_weights", "tuned_with_weights"]
        alt_types.remove(model_type)

        for alt_type in alt_types:
            alt_path = os.path.join(model_dir, approach, f"model_{alt_type}.pkl")
            if os.path.exists(alt_path):
                print(f"  대체 모델 타입 '{alt_type}' 사용")
                model_path = alt_path
                break
        else:
            return None

    try:
        # 모델 로드
        model = joblib.load(model_path)
        print(f"  모델 로드 성공: {model_path}")
        return model
    except Exception as e:
        print(f"  모델 로드 중 오류: {e}")
        return None


def predict_with_approach(approach, model, data, model_dir, fold_dir, data_dir):
    """특정 접근 방식으로 예측"""
    if model is None or data is None:
        print(f"  {approach} 예측 실패: 모델 또는 데이터가 없습니다.")
        return None

    try:
        X_test = data["X_test"]

        # Two-Stage 앙상블의 경우 특별 처리
        if approach == "two_stage":
            # binary 데이터 로드
            binary_data = load_preproc_test_data("binary", data_dir, fold_dir)

            if binary_data is None:
                print("  two_stage 예측 실패: binary 데이터를 로드할 수 없습니다.")
                return None

            # Binary 모델 로드
            binary_model_path = os.path.join(model_dir, "binary", "model_tuned_with_weights.pkl")
            multi_model_path = os.path.join(model_dir, "timeseries", "model_tuned_with_weights.pkl")

            try:
                binary_model = joblib.load(binary_model_path)
                multi_model = joblib.load(multi_model_path)
            except Exception as e:
                print(f"  two_stage 모델 로드 중 오류: {e}")
                return None

            # Two-Stage 예측
            bin_proba = binary_model.predict_proba(binary_data["X_test"])[:, 1]
            threshold = 0.4  # E 클래스 판별 임계값
            is_e = bin_proba > threshold

            # 결과 초기화 (기본값 E)
            y_pred = np.full(len(X_test), 4)  # 4는 E 클래스

            # non-E인 경우 멀티클래스 모델로 예측
            if np.any(~is_e):
                multi_pred = multi_model.predict(X_test[~is_e])
                y_pred[~is_e] = multi_pred

            print(f"  {approach} 예측 완료: {len(y_pred)}개 샘플")
            return y_pred

        # 일반 접근법의 경우
        try:
            # 클래스 예측
            y_pred = model.predict(X_test)
            print(f"  {approach} 예측 완료: {len(y_pred)}개 샘플")
            return y_pred
        except Exception as e:
            print(f"  {approach} 예측 중 오류: {e}")
            return None

    except Exception as e:
        print(f"  {approach} 예측 중 오류: {e}")
        return None


def create_submission(ids, y_pred, approach, output_dir, model_type):
    """서브미션 파일 생성"""
    if ids is None or y_pred is None:
        print(f"  {approach} 서브미션 생성 실패: ID 또는 예측 결과가 없습니다.")
        return False

    try:
        # 알파벳 레이블로 변환
        y_pred_labels = [MAP_NUM_TO_ALPHA[pred] for pred in y_pred]

        # 분류별 예측 비율 출력
        counts = pd.Series(y_pred_labels).value_counts().sort_index()
        print(f"\n  {approach} 클래스별 예측 분포:")
        for label, count in counts.items():
            print(f"    {label}: {count} ({count / len(y_pred_labels) * 100:.2f}%)")

        # 결과 저장
        output_df = pd.DataFrame({
            "ID": ids,
            "Segment": y_pred_labels
        })

        # 출력 파일 경로
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"submission_{approach}_{model_type}.csv")

        output_df.to_csv(output_path, index=False)
        print(f"  {approach} 예측 결과 저장 완료: {output_path} (총 {len(output_df)}개 샘플)")

        return True

    except Exception as e:
        print(f"  {approach} 서브미션 생성 중 오류: {e}")
        return False


def main():
    """메인 함수"""
    args = parse_args()
    set_seed(args.seed)

    print("=" * 80)
    print("CardClassification 개별 접근법 추론 시작")
    print("=" * 80)

    # 원본 테스트 데이터 로드
    df_test = pd.read_csv(args.test_csv)
    ids = df_test["ID"].values
    print(f"원본 테스트 데이터 로드: {df_test.shape}")

    # 결과 저장 디렉토리 생성
    os.makedirs(args.output_dir, exist_ok=True)

    # 각 접근법별 추론 및 서브미션 생성
    success_count = 0

    for approach in args.approaches:
        print("\n" + "=" * 50)
        print(f"{approach.upper()} 접근법 처리 중...")
        print("=" * 50)

        # 테스트 데이터 로드
        data = load_preproc_test_data(approach, args.data_dir, args.fold_dir)

        if data is None:
            print(f"{approach} 접근법: 데이터 로드 실패, 건너뜁니다.")
            continue

        # 모델 로드
        model = load_model(args.model_dir, approach, args.model_type)

        if model is None:
            print(f"{approach} 접근법: 모델 로드 실패, 건너뜁니다.")
            continue

        # 예측
        y_pred = predict_with_approach(approach, model, data, args.model_dir, args.fold_dir, args.data_dir)

        if y_pred is None:
            print(f"{approach} 접근법: 예측 실패, 건너뜁니다.")
            continue

        # 서브미션 생성
        if create_submission(ids, y_pred, approach, args.output_dir, args.model_type):
            success_count += 1

    print("\n" + "=" * 80)
    print(f"CardClassification 개별 접근법 추론 완료: {success_count}/{len(args.approaches)} 성공")
    print("=" * 80)


if __name__ == "__main__":
    main()