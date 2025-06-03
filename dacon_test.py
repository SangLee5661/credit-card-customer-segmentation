# ──────────────────────────────────────────────────────────────────────────────
#  Inference‑only script for multi-preprocessing stacking ensemble
#  ▸ load *pre‑trained* models from different preprocessing methods
#  ▸ read their weights from respective weight files
#  ▸ align test data features for each preprocessing method
#  ▸ predict by weight‑averaged soft‑proba across all models
#  ▸ map numeric class {0‑4} → alphabetical {a‑e}
# ──────────────────────────────────────────────────────────────────────────────

import os, argparse, warnings, joblib, pickle
import numpy as np, pandas as pd
from CardClassification.utils import set_seed
from CardClassification.data import AugmentedDataset

warnings.filterwarnings("ignore")


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser("Multi-preprocessing stacking ensemble inference")
    p.add_argument("--test_csv", default=r"./CardClassification/dataset/card_test_remove.csv")
    p.add_argument("--base_fold_dir", default=r"./CardClassification/fold_datasets")
    p.add_argument("--models_base_dir", default=r"./stacking_results")
    p.add_argument("--output_csv", default=r"./stacking_results/pred_submission.csv")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--preproc_types", nargs='+', default=['timeseries', 'lifecycle', 'point'],
                   help="List of preprocessing types to use")
    return p.parse_args()


# ═════════════════════════════════════════════════════════════════════════════
# utilities
# ═════════════════════════════════════════════════════════════════════════════

def load_models(models_dir, preproc_type):
    """특정 전처리 방식의 모델 로드"""
    preproc_model_dir = os.path.join(models_dir, preproc_type, "models")
    if not os.path.exists(preproc_model_dir):
        print(f"Warning: Model directory not found for {preproc_type}: {preproc_model_dir}")
        return []

    model_files = sorted([f for f in os.listdir(preproc_model_dir) if f.startswith("stack_fold_")])
    models = []

    for f in model_files:
        try:
            model = joblib.load(os.path.join(preproc_model_dir, f))
            models.append(model)
        except Exception as e:
            print(f"Error loading model {f} for {preproc_type}: {e}")

    print(f"✔  loaded {len(models)} stacking models for {preproc_type}")
    return models


def load_fold_weights(weight_csv, preproc_type):
    """특정 전처리 방식의 폴드 가중치 로드"""
    try:
        dfw = pd.read_csv(weight_csv)
        w = dfw["weight_test"].values
        w = w / w.sum()  # 정규화
        print(f"✔  {preproc_type} fold weights:", np.round(w, 4))
        return w
    except Exception as e:
        print(f"Warning: Error loading fold weights for {preproc_type}: {e}")
        return None


def load_preproc_weights(preproc_weights_csv):
    """전처리 방식 간 가중치 로드"""
    try:
        df = pd.read_csv(preproc_weights_csv)
        weights = dict(zip(df['preproc_method'], df['weight']))
        print(f"✔  preprocessing method weights:", weights)
        return weights
    except Exception as e:
        print(f"Warning: Error loading preprocessing weights: {e}")
        return None


def align_test_features(df_test, feature_order):
    """테스트 데이터의 특성을 훈련 데이터와 일치시킴"""
    missing = [c for c in feature_order if c not in df_test.columns]
    extra = [c for c in df_test.columns if c not in feature_order and c != "ID"]

    # 누락된 컬럼 추가
    for col in missing:
        df_test[col] = 0

    # 추가 컬럼 제거 (ID 제외)
    df_test = df_test.drop(columns=extra)

    # 컬럼 순서 조정
    df_test = df_test[feature_order]

    return df_test


MAP_NUM_TO_ALPHA = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}


# ═════════════════════════════════════════════════════════════════════════════
# main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    set_seed(args.seed)

    # 전처리 방식별 경로 설정
    fold_dirs = {}
    for preproc_type in args.preproc_types:
        fold_dirs[preproc_type] = os.path.join(args.base_fold_dir, preproc_type)

    # 원본 테스트 CSV 로드
    df_test = pd.read_csv(args.test_csv)
    ids = df_test["ID"].values

    # 전처리 방식별 예측 결과 저장
    all_probs = {}

    # 전처리 방식별 처리
    for preproc_type, fold_dir in fold_dirs.items():
        print(f"\nProcessing {preproc_type} preprocessing method...")

        try:
            # 해당 전처리 방식의 AugmentedDataset 로드
            ref = AugmentedDataset(fold_dir)

            # 스케일러 로드
            with open(os.path.join(fold_dir, "scaler.pkl"), "rb") as f:
                scaler = pickle.load(f)

            # 훈련 데이터의 특성 순서 획득
            feature_csv = os.path.join(args.base_fold_dir, f"{preproc_type}_preprocessed_train.csv")
            if not os.path.exists(feature_csv):
                feature_csv = os.path.join(args.base_fold_dir, "../", f"{preproc_type}_preprocessed_train.csv")

            if os.path.exists(feature_csv):
                feature_order = pd.read_csv(feature_csv).drop(columns=["Segment"]).columns.tolist()
            else:
                print(f"Warning: Could not find feature order for {preproc_type}")
                continue

            # 테스트 데이터 전처리
            X_test_df = align_test_features(df_test.copy(), feature_order)

            # '연령' 컬럼 레이블 인코딩 (있는 경우)
            if "연령" in X_test_df.columns:
                from sklearn.preprocessing import LabelEncoder
                X_test_df["연령"] = LabelEncoder().fit_transform(X_test_df["연령"].astype(str))

            # 배열로 변환 및 스케일링
            X_test_np = X_test_df.values
            X_test_np = scaler.transform(X_test_np)

            # 모델 및 가중치 로드
            models_dir = os.path.join(args.models_base_dir, preproc_type, "models")
            weight_csv = os.path.join(args.models_base_dir, preproc_type, "fold_weights_test.csv")

            models = load_models(args.models_base_dir, preproc_type)
            weights = load_fold_weights(weight_csv, preproc_type)

            if len(models) > 0:
                # 예측 및 가중 평균
                prob_list = [m.predict_proba(X_test_np) for m in models]

                if weights is not None and len(weights) == len(prob_list):
                    prob_avg = np.average(prob_list, axis=0, weights=weights)
                else:
                    # 가중치가 없거나 길이가 맞지 않으면 동일 가중치 사용
                    prob_avg = np.mean(prob_list, axis=0)

                all_probs[preproc_type] = prob_avg

        except Exception as e:
            print(f"Error processing {preproc_type}: {e}")

    # 전처리 방식 간 가중치 로드
    preproc_weights_csv = os.path.join(args.models_base_dir, "preproc_weights.csv")
    preproc_weights = load_preproc_weights(preproc_weights_csv)

    # 예측이 있는지 확인
    if len(all_probs) == 0:
        raise ValueError("No predictions available from any preprocessing method")

    # 전처리 방식 간 예측 결합
    preproc_names = list(all_probs.keys())
    probs_list = [all_probs[name] for name in preproc_names]

    if preproc_weights and all(name in preproc_weights for name in preproc_names):
        # 가중치 기반 평균
        weights_list = [preproc_weights[name] for name in preproc_names]
        weights_list = np.array(weights_list) / np.sum(weights_list)  # 정규화
        final_prob_avg = np.average(probs_list, axis=0, weights=weights_list)
    else:
        # 동일 가중치 평균
        final_prob_avg = np.mean(probs_list, axis=0)

    # 최종 예측
    y_pred_num = np.argmax(final_prob_avg, axis=1)
    y_pred_lbl = [MAP_NUM_TO_ALPHA[i] for i in y_pred_num]

    # 분류별 예측 비율 출력
    pred_counts = pd.Series(y_pred_lbl).value_counts().sort_index()
    print("\nPrediction distribution:")
    for label, count in pred_counts.items():
        print(f"  {label}: {count} ({count / len(y_pred_lbl) * 100:.1f}%)")

    # 결과 저장
    pd.DataFrame({"ID": ids, "Segment": y_pred_lbl}).to_csv(args.output_csv, index=False)
    print(f"\n✔  saved submission → {args.output_csv}  (shape: {len(ids)})")


if __name__ == "__main__":
    main()