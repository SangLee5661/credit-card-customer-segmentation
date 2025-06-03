import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import koreanize_matplotlib
import seaborn as sns
from scipy.stats import pearsonr
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix


def set_seed(seed=42):
    random.seed(seed)  # Python random seed 고정
    np.random.seed(seed)  # NumPy random


def analyze_cross_correlation(ts_df, default_df, top_n=20):
    """시계열과 비시계열 데이터 간 교차 상관관계 분석"""

    print("=== 교차 상관관계 분석 중... ===")

    # 상관관계 매트릭스 생성
    correlation_results = []

    for ts_col in ts_df.columns:
        for def_col in default_df.columns:
            try:
                # 피어슨 상관계수 계산
                corr, p_value = pearsonr(ts_df[ts_col], default_df[def_col])

                correlation_results.append({
                    'timeseries_feature': ts_col,
                    'default_feature': def_col,
                    'correlation': corr,
                    'p_value': p_value,
                    'abs_correlation': abs(corr)
                })
            except:
                continue

    # 결과를 DataFrame으로 변환
    corr_df = pd.DataFrame(correlation_results)

    # 상관관계 높은 순으로 정렬
    top_correlations = corr_df.nlargest(top_n, 'abs_correlation')

    print(f"=== TOP {top_n} 상관관계 ===")
    for i, row in top_correlations.iterrows():
        significance = "***" if row['p_value'] < 0.001 else "**" if row['p_value'] < 0.01 else "*" if row[
                                                                                                          'p_value'] < 0.05 else ""
        print(
            f"{row['correlation']:6.3f}{significance} | {row['timeseries_feature'][:30]:<30} ↔ {row['default_feature'][:30]:<30}")

    return corr_df, top_correlations


def visualize_cross_correlation(corr_df, timeseries_df, default_df, top_n=15):
    """상관관계 시각화"""

    # 1. 상위 상관관계 히트맵
    plt.figure(figsize=(15, 10))

    top_pairs = corr_df.nlargest(top_n, 'abs_correlation')

    # 피벗 테이블 생성 (상위 결과만)
    pivot_data = []
    for _, row in top_pairs.iterrows():
        pivot_data.append({
            'TS_Feature': row['timeseries_feature'][:25],  # 이름 줄이기
            'Default_Feature': row['default_feature'][:25],
            'Correlation': row['correlation']
        })

    pivot_df = pd.DataFrame(pivot_data)

    # 히트맵을 위한 매트릭스 생성
    matrix = pivot_df.pivot_table(
        index='Default_Feature',
        columns='TS_Feature',
        values='Correlation',
        fill_value=0
    )

    plt.subplot(2, 2, 1)
    sns.heatmap(matrix, annot=True, cmap='RdBu_r', center=0,
                fmt='.3f', cbar_kws={'label': 'Correlation'})
    plt.title(f'Top {top_n} Cross-Correlations Heatmap')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    # 2. 상관계수 분포
    plt.subplot(2, 2, 2)
    plt.hist(corr_df['correlation'], bins=50, alpha=0.7, edgecolor='black')
    plt.axvline(0, color='red', linestyle='--', alpha=0.7)
    plt.xlabel('Correlation Coefficient')
    plt.ylabel('Frequency')
    plt.title('Distribution of Cross-Correlations')

    # 3. 절댓값 상관계수 TOP 막대그래프
    plt.subplot(2, 2, 3)
    top_10 = corr_df.nlargest(10, 'abs_correlation')
    labels = [f"{row['timeseries_feature'][:15]}↔{row['default_feature'][:15]}"
              for _, row in top_10.iterrows()]

    plt.barh(range(len(top_10)), top_10['abs_correlation'])
    plt.yticks(range(len(top_10)), labels)
    plt.xlabel('Absolute Correlation')
    plt.title('Top 10 Absolute Correlations')

    # 4. P-value vs Correlation 산점도
    plt.subplot(2, 2, 4)
    scatter = plt.scatter(corr_df['correlation'], -np.log10(corr_df['p_value']),
                          alpha=0.6, c=corr_df['abs_correlation'], cmap='viridis')
    plt.axhline(-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p=0.05')
    plt.xlabel('Correlation Coefficient')
    plt.ylabel('-log10(p-value)')
    plt.title('Correlation vs Statistical Significance')
    plt.legend()
    plt.colorbar(scatter, label='Abs Correlation')

    plt.tight_layout()
    plt.show()


def deep_analysis_correlations(corr_df, threshold=0.3):
    """상관관계 심화 분석 (NaN 처리 개선)"""

    print("=== 상관관계 심화 분석 ===")

    # NaN 값 제거
    corr_df_clean = corr_df.dropna(subset=['correlation', 'abs_correlation', 'timeseries_feature', 'default_feature'])

    print(f"원본 데이터: {len(corr_df)}개")
    print(f"정리 후 데이터: {len(corr_df_clean)}개")

    # 높은 상관관계 필터링
    high_corr = corr_df_clean[corr_df_clean['abs_correlation'] > threshold]

    print(f"임계값 {threshold} 이상의 상관관계: {len(high_corr)}개")

    # 시계열 피처별 최고 상관관계 (NaN 안전 처리)
    print(f"\n=== 시계열 피처별 최고 상관관계 ===")
    try:
        # groupby 결과에서 NaN 제거
        ts_group = corr_df_clean.groupby('timeseries_feature')['abs_correlation'].idxmax()
        ts_group_clean = ts_group.dropna()  # NaN 인덱스 제거

        if len(ts_group_clean) > 0:
            ts_best = corr_df_clean.loc[ts_group_clean]

            for _, row in ts_best.head(10).iterrows():
                print(f"{row['timeseries_feature']:<40} → {row['default_feature']:<40} ({row['correlation']:6.3f})")
        else:
            print("유효한 시계열 피처별 상관관계를 찾을 수 없습니다.")
            ts_best = pd.DataFrame()

    except Exception as e:
        print(f"시계열 피처별 분석 중 오류: {e}")
        ts_best = pd.DataFrame()

    # 비시계열 피처별 최고 상관관계 (NaN 안전 처리)
    print(f"\n=== 비시계열 피처별 최고 상관관계 ===")
    try:
        def_group = corr_df_clean.groupby('default_feature')['abs_correlation'].idxmax()
        def_group_clean = def_group.dropna()  # NaN 인덱스 제거

        if len(def_group_clean) > 0:
            def_best = corr_df_clean.loc[def_group_clean]

            for _, row in def_best.head(10).iterrows():
                print(f"{row['default_feature']:<40} → {row['timeseries_feature']:<40} ({row['correlation']:6.3f})")
        else:
            print("유효한 비시계열 피처별 상관관계를 찾을 수 없습니다.")
            def_best = pd.DataFrame()

    except Exception as e:
        print(f"비시계열 피처별 분석 중 오류: {e}")
        def_best = pd.DataFrame()

    # 패턴 분석
    print(f"\n=== 패턴 분석 ===")

    # R3M, R6M, R12M 패턴별 평균 상관관계
    for period in ['R3M', 'R6M', 'R12M']:
        period_corr = corr_df_clean[corr_df_clean['timeseries_feature'].str.contains(period, na=False)]
        if len(period_corr) > 0:
            avg_corr = period_corr['abs_correlation'].mean()
            print(f"{period} 평균 절댓값 상관관계: {avg_corr:.3f}")

    return high_corr, ts_best, def_best


def compute_class_weight_dict(y):
    """클래스별 가중치 딕셔너리 반환"""
    classes = np.unique(y)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y)
    return dict(zip(classes, weights))


def plot_confusion_matrix(y_true, y_pred, class_names, title, save_path=None, normalized=False):
    """혼동 행렬 시각화 및 저장 함수"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))

    if normalized:
        # 비율로 표시된 혼동 행렬 계산
        cm_display = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        # 원본 숫자 그대로 표시
        cm_display = cm
        fmt = 'd'

    # 혼동 행렬 시각화
    ax = sns.heatmap(cm_display, annot=True, fmt=fmt, cmap='Blues',
                     xticklabels=class_names, yticklabels=class_names,
                     annot_kws={"size": 12})

    # 텍스트 설정
    plt.title(title, fontsize=16)
    plt.xlabel('Predicted', fontsize=14)
    plt.ylabel('True', fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # 테두리 추가
    for _, spine in ax.spines.items():
        spine.set_visible(True)
        spine.set_color('black')

    plt.tight_layout()

    # 저장 경로가 제공된 경우 이미지 저장
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")

    plt.close()  # 메모리 누수 방지를 위해 figure 닫기