"""
Card Classification 앙상블 시스템 메인 스크립트
10-Fold 교차검증 데이터 활용
"""
import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")

import os
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# 모듈 임포트
from CardClassification.utils import compute_class_weight_dict, plot_confusion_matrix, set_seed
from CardClassification.train import tune_model
from CardClassification.data import AugmentedDataset
from approaches import (
    BinaryApproach, TimeseriesApproach, CreditApproach,
    LifecycleApproach, PointApproach, TwoStageEnsemble
)

def parse_args():
    """명령행 인자 파싱"""
    parser = argparse.ArgumentParser(description="Card Classification 앙상블 시스템")
    parser.add_argument("--fold_dir", default="./data/fold_datasets", help="폴드 데이터 디렉토리 경로")
    parser.add_argument("--tune", action="store_true", default=True, help="하이퍼파라미터 튜닝 수행")
    parser.add_argument("--n_trials", type=int, default=30, help="튜닝 시도 횟수")
    parser.add_argument("--save_models", action="store_true", default=True, help="모델 저장 여부")
    parser.add_argument("--output_dir", default="./results", help="결과 저장 디렉토리")
    parser.add_argument("--e_class", type=int, default=4, help="E 클래스 인덱스 (기본값 4)")
    return parser.parse_args()

def plot_overall_comparison(results, output_dir):
    """전체 모델 성능 비교 시각화"""
    # 결과 데이터 준비
    approaches = []
    accuracies = []
    f1_scores = []

    for approach, result in results.items():
        # tuned_with_weights 모델의 성능 출력 (혹은 기본 모델)
        if isinstance(result, dict) and 'tuned_with_weights' in result:
            perf = result['tuned_with_weights']
        else:
            perf = result

        approaches.append(approach)
        accuracies.append(perf['accuracy'])
        f1_scores.append(perf['f1_weighted'])

    # 결과 데이터프레임 생성
    results_df = pd.DataFrame({
        'Approach': approaches,
        'Accuracy': accuracies,
        'F1 Score': f1_scores
    })

    # 정렬
    results_df = results_df.sort_values('F1 Score', ascending=False)

    # 플롯 생성
    plt.figure(figsize=(12, 8))

    # 서브플롯 1: 정확도
    plt.subplot(2, 1, 1)
    sns.barplot(x='Approach', y='Accuracy', data=results_df, palette='viridis')
    plt.ylim(0.8, 1.0)  # 정확도는 보통 0.8 이상이므로 시각적으로 차이를 강조
    plt.title('모델별 정확도 비교', fontsize=14)
    plt.xticks(rotation=45)
    for i, v in enumerate(results_df['Accuracy']):
        plt.text(i, v + 0.01, f"{v:.4f}", ha='center', fontsize=11)

    # 서브플롯 2: F1 점수
    plt.subplot(2, 1, 2)
    sns.barplot(x='Approach', y='F1 Score', data=results_df, palette='viridis')
    plt.ylim(0.8, 1.0)  # F1 점수도 보통 0.8 이상이므로 시각적으로 차이를 강조
    plt.title('모델별 F1 점수 비교', fontsize=14)
    plt.xticks(rotation=45)
    for i, v in enumerate(results_df['F1 Score']):
        plt.text(i, v + 0.01, f"{v:.4f}", ha='center', fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "overall_comparison.png"), dpi=300)
    plt.close()

    # 결과 CSV 저장
    results_df.to_csv(os.path.join(output_dir, "model_performance.csv"), index=False)

    return results_df

def main():
    """메인 함수"""
    args = parse_args()
    set_seed(42)

    # 출력 디렉토리 생성
    os.makedirs(args.output_dir, exist_ok=True)

    # 결과 저장 딕셔너리
    results = {}

    # 1. 바이너리 접근법 (E vs non-E)
    print("1. 바이너리 접근법 학습 중...")
    binary_approach = BinaryApproach(
        e_class=args.e_class,
        tune=False,
        n_trials=args.n_trials,
        output_dir=args.output_dir
    )

    # 10-fold 데이터로 학습
    binary_approach.fit(args.fold_dir)

    # 테스트 데이터로 평가
    binary_dataset = AugmentedDataset(fold_dir=os.path.join(args.fold_dir, "binary"))
    X_test_binary, y_test_binary = binary_dataset.load_test_data()
    results['binary'] = binary_approach.evaluate(X_test_binary, y_test_binary)

    if args.save_models:
        binary_approach.save_models()

    # 2. 타임시리즈 접근법
    print("2. 타임시리즈 접근법 학습 중...")
    timeseries_approach = TimeseriesApproach(
        tune=args.tune,
        n_trials=args.n_trials,
        output_dir=args.output_dir
    )

    # 10-fold 데이터로 학습
    timeseries_approach.fit(args.fold_dir)

    # 테스트 데이터로 평가
    timeseries_dataset = AugmentedDataset(fold_dir=os.path.join(args.fold_dir, "timeseries"))
    X_test_ts, y_test_ts = timeseries_dataset.load_test_data()
    results['timeseries'] = timeseries_approach.evaluate(X_test_ts, y_test_ts)

    if args.save_models:
        timeseries_approach.save_models()

    # 3. 크레딧 접근법
    print("3. 크레딧 접근법 학습 중...")
    credit_approach = CreditApproach(
        tune=args.tune,
        n_trials=args.n_trials,
        output_dir=args.output_dir
    )

    # 10-fold 데이터로 학습
    credit_approach.fit(args.fold_dir)

    # 테스트 데이터로 평가
    credit_dataset = AugmentedDataset(fold_dir=os.path.join(args.fold_dir, "credit"))
    X_test_credit, y_test_credit = credit_dataset.load_test_data()
    results['credit'] = credit_approach.evaluate(X_test_credit, y_test_credit)

    if args.save_models:
        credit_approach.save_models()

    # 4. 라이프사이클 접근법
    print("4. 라이프사이클 접근법 학습 중...")
    lifecycle_approach = LifecycleApproach(
        tune=args.tune,
        n_trials=args.n_trials,
        output_dir=args.output_dir
    )

    # 학습 데이터 로드
    lifecycle_dataset = AugmentedDataset(fold_dir=os.path.join(args.fold_dir, "lifecycle"))
    X_train_lc, y_train_lc = lifecycle_dataset.load_train_data()

    # 학습
    lifecycle_approach.fit(X_train_lc, y_train_lc)

    # 테스트 데이터 로드 및 평가
    X_test_lc, y_test_lc = lifecycle_dataset.load_test_data()
    results['lifecycle'] = lifecycle_approach.evaluate(X_test_lc, y_test_lc)

    if args.save_models:
        lifecycle_approach.save_models()

    # 5. 포인트 접근법
    print("5. 포인트 접근법 학습 중...")
    point_approach = PointApproach(
        tune=args.tune,
        n_trials=args.n_trials,
        output_dir=args.output_dir
    )

    # 학습 데이터 로드
    point_dataset = AugmentedDataset(fold_dir=os.path.join(args.fold_dir, "point"))
    X_train_point, y_train_point = point_dataset.load_train_data()

    # 학습 (수정된 부분)
    point_approach.fit(X_train_point, y_train_point)

    # 테스트 데이터로 평가
    X_test_point, y_test_point = point_dataset.load_test_data()
    results['point'] = point_approach.evaluate(X_test_point, y_test_point)

    # 6. Two-Stage 앙상블
    print("6. Two-Stage 앙상블 학습 중...")
    two_stage = TwoStageEnsemble(
        e_class=args.e_class,
        tune=args.tune,
        n_trials=args.n_trials,
        output_dir=args.output_dir
    )

    # 10-fold 데이터로 학습
    two_stage.fit(args.fold_dir)

    # 테스트 데이터로 평가
    results['two_stage'] = two_stage.evaluate()

    if args.save_models:
        two_stage.save_models()

    # 성능 요약 출력
    print("\n성능 요약")
    print("=" * 50)
    print(f"{'접근법':<15}{'정확도 (Accuracy)':<20}{'가중 F1 점수 (F1 Weighted)':<20}")
    print("-" * 50)

    for approach, result in results.items():
        # tuned_with_weights 모델의 성능 출력 (혹은 기본 모델)
        if isinstance(result, dict) and 'tuned_with_weights' in result:
            perf = result['tuned_with_weights']
        else:
            perf = result

        print(f"{approach:<15}{perf['accuracy']:<20.4f}{perf['f1_weighted']:<20.4f}")

    print("=" * 50)

    # 성능 비교 시각화
    comparison_results = plot_overall_comparison(results, args.output_dir)

    # 결과 저장
    joblib.dump(results, os.path.join(args.output_dir, "performance_results.pkl"))

    print(f"\n모든 결과가 {args.output_dir} 디렉토리에 저장되었습니다.")

    # 최고 성능 모델 출력
    best_model = comparison_results.iloc[0]['Approach']
    best_score = comparison_results.iloc[0]['F1 Score']
    print(f"\n최고 성능 모델: {best_model} (F1 점수: {best_score:.4f})")

if __name__ == "__main__":
    main()