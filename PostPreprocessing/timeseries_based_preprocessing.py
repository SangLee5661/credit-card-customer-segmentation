import pandas as pd
import numpy as np
import os
import re
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
import warnings

warnings.filterwarnings('ignore')


def load_data(train_path):
    """데이터 로드"""
    print("데이터 로드 중...")
    train_df = pd.read_csv(train_path)
    print(f"학습 데이터 shape: {train_df.shape}")
    return train_df


def drop_unnecessary_columns(df):
    """불필요한 컬럼 제거"""
    print("불필요한 컬럼 제거 중...")
    drop_cols = ['Unnamed: 0.1', 'Segment.1', 'Unnamed: 0']
    drop_cols = [col for col in drop_cols if col in df.columns]
    df = df.drop(columns=drop_cols, errors='ignore')
    return df


def extract_timeseries_columns(df):
    """시계열 컬럼 추출"""
    print("시계열 컬럼 추출 중...")
    # 끝 네자리에 영어가 들어간 컬럼들 중 고유한 컬럼들
    timeseries_cols = [col for col in df.columns
                       if re.search(r'[a-zA-Z]', col[-4:])]
    timeseries_df = df[timeseries_cols].copy()

    print("=== 유니크 컬럼명들 ===")
    for i, col in enumerate(timeseries_cols, 1):
        print(f"{i:3d}. {col}")

    print(f"\n총 {len(timeseries_cols)}개")

    # 영어가 안들어간 컬럼들로 새로운 데이터프레임 생성
    default_cols = [col for col in df.columns
                    if not re.search(r'[a-zA-Z]', col[-4:])]

    default_col_df = df[default_cols].copy()

    print(f"\n=== 영어 미포함 컬럼들 (default_col_df) ===")
    print(f"컬럼 수: {len(default_cols)}개")
    print(f"데이터프레임 shape: {default_col_df.shape}")

    print("\n영어 미포함 컬럼들:")
    for i, col in enumerate(default_cols, 1):
        print(f"{i:3d}. {col}")

    return timeseries_df, default_col_df, timeseries_cols, default_cols


def filter_by_keywords(df, keywords):
    """키워드 기반 필터링"""
    print("키워드 기반 컬럼 필터링 중...")

    # 키워드 소문자 변환
    keywords = [kw.lower() for kw in keywords]

    # 드랍할 컬럼들 찾기
    drop_cols = [col for col in df.columns
                 if any(keyword in col.lower() for keyword in keywords)]

    print(f"드랍할 컬럼 {len(drop_cols)}개:")
    for col in drop_cols[:10]:  # 처음 10개만 미리보기
        print(f"  - {col}")
    if len(drop_cols) > 10:
        print(f"  ... 외 {len(drop_cols) - 10}개 더")

    df = df.drop(columns=drop_cols)
    print(f"\n남은 컬럼 수: {df.shape[1]}")

    return df, drop_cols


def analyze_cross_correlation(timeseries_df, default_df, top_n=100):
    """타임시리즈 변수와 일반 변수 간의 상관관계 분석"""
    print("상관관계 분석 중...")

    # 수치형 데이터만 선택
    timeseries_numeric = timeseries_df.select_dtypes(include=[np.number])
    default_numeric = default_df.select_dtypes(include=[np.number])

    correlation_results = []

    for ts_col in timeseries_numeric.columns:
        for def_col in default_numeric.columns:
            # 결측값 없는 데이터만 사용
            valid_indices = ~(timeseries_numeric[ts_col].isna() | default_numeric[def_col].isna())
            ts_data = timeseries_numeric.loc[valid_indices, ts_col]
            def_data = default_numeric.loc[valid_indices, def_col]

            if len(ts_data) > 10:  # 최소 10개 이상의 데이터가 있는 경우만
                try:
                    corr, p_value = pearsonr(ts_data, def_data)
                    correlation_results.append({
                        'timeseries_feature': ts_col,
                        'default_feature': def_col,
                        'correlation': corr,
                        'p_value': p_value,
                        'abs_correlation': abs(corr)
                    })
                except:
                    pass

    # 결과를 데이터프레임으로 변환
    corr_df = pd.DataFrame(correlation_results)

    # 절대값 기준 정렬
    corr_df = corr_df.sort_values('abs_correlation', ascending=False)

    # 상위 N개 상관관계 추출
    top_corr = corr_df.head(top_n)

    # 상위 결과 출력
    print(f"=== TOP {min(10, len(top_corr))} 상관관계 ===")
    for i, row in top_corr.head(10).iterrows():
        significance = "***" if row['p_value'] < 0.001 else "**" if row['p_value'] < 0.01 else "*" if row[
                                                                                                          'p_value'] < 0.05 else ""
        print(
            f"{row['correlation']:6.3f}{significance} | {row['timeseries_feature'][:30]:<30} ↔ {row['default_feature'][:30]:<30}")

    return corr_df, top_corr


def visualize_cross_correlation(corr_df, timeseries_df, default_df, top_n=15):
    """상관관계 시각화"""
    print("상관관계 시각화 중...")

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
    """상관관계 심화 분석"""
    print("상관관계 심화 분석 중...")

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


def remove_high_corr_duplicates(corr_df, timeseries_cols, threshold=0.97):
    """상관관계가 높은 중복 변수 제거"""
    print(f"상관관계가 높은 중복 변수 제거 중 (임계값: {threshold})...")

    high_corr_pairs = corr_df[corr_df['abs_correlation'] >= threshold]

    to_drop = []
    for _, row in high_corr_pairs.iterrows():
        ts = row['timeseries_feature']
        df = row['default_feature']

        # 시계열 컬럼 유지, 비시계열 제거
        if df not in timeseries_cols and df not in to_drop:
            to_drop.append(df)

    return to_drop


def calculate_summary_statistics(df):
    """요약 통계 계산"""
    print("요약 통계 계산 중...")

    # 지수 표기 제거
    pd.options.display.float_format = '{:.3f}'.format

    # 수치형 컬럼만 추출
    numeric_df = df.select_dtypes(include=[np.number])

    # 요약 통계 계산
    summary_df = pd.DataFrame({
        'min': numeric_df.min(),
        'mean': numeric_df.mean(),
        'median': numeric_df.median(),
        '5%': numeric_df.quantile(0.5),
        '25%': numeric_df.quantile(0.25),
        '75%': numeric_df.quantile(0.75),
        '95%': numeric_df.quantile(0.95),
        'max': numeric_df.max()
    })

    # 컬럼명 리셋
    summary_df = summary_df.reset_index().rename(columns={'index': 'column'})

    # 일부 출력
    print(summary_df.head(10).to_string(index=False))

    return summary_df


def drop_columns_by_keywords(df, keywords, df_name=""):
    """지정된 키워드를 포함한 컬럼들을 제거하고, 제거된 컬럼 목록을 반환"""
    print(f" [{df_name}] 키워드 기반 컬럼 필터링 중...")

    keywords = [kw.lower() for kw in keywords]
    drop_cols = [col for col in df.columns if any(kw in col.lower() for kw in keywords)]

    print(f" [{df_name}] 제거 대상 컬럼 수: {len(drop_cols)}개")
    for col in drop_cols[:10]:
        print(f"  - {col}")
    if len(drop_cols) > 10:
        print(f"  ... 외 {len(drop_cols) - 10}개 더")

    df_dropped = df.drop(columns=drop_cols)
    return df_dropped, drop_cols


def analyze_feature_importance(df, n_estimators=100):
    """RandomForest 기반 피처 중요도 분석"""
    print("피처 중요도 분석 중...")

    if 'Segment' not in df.columns:
        print("  경고: 타겟 변수가 없어 피처 중요도 분석을 건너뜁니다.")
        return None

    from sklearn.ensemble import RandomForestClassifier
    from catboost import CatBoostClassifier
    from sklearn.preprocessing import LabelEncoder

    # 데이터 전처리
    df = df.copy()

    # '할인건수_R3M' 컬럼 처리
    if '할인건수_R3M' in df.columns:
        df['할인건수_R3M'] = df['할인건수_R3M'].replace('1회 이상', 1)
        df['할인건수_R3M'] = pd.to_numeric(df['할인건수_R3M'], errors='coerce')

    # 문자열이 있을 수 있는 다른 컬럼들도 숫자로 변환
    for col in df.columns:
        if df[col].dtype == 'object' and col not in ['연령', 'Segment']:
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            except:
                print(f"  경고: {col} 컬럼을 숫자로 변환할 수 없습니다.")

    # 결측치 중앙값 처리
    df = df.fillna(df.median(numeric_only=True))

    # 라벨 인코딩 (연령, Segment)
    le_age = LabelEncoder()
    le_seg = LabelEncoder()

    if '연령' in df.columns:
        df['연령'] = le_age.fit_transform(df['연령'].astype(str))
    df['Segment'] = le_seg.fit_transform(df['Segment'].astype(str))

    X = df.drop(columns=['Segment'])
    y = df['Segment']

    # RandomForest 피처 중요도
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    rf.fit(X, y)
    rf_importances = pd.Series(rf.feature_importances_, index=X.columns)

    # CatBoost 상호작용 점수
    cat_model = CatBoostClassifier(iterations=100, learning_rate=0.1, verbose=0)
    cat_model.fit(X, y)
    interaction_scores = cat_model.get_feature_importance(type='Interaction')

    # DataFrame으로 정리
    interaction_df = pd.DataFrame(interaction_scores, columns=["feat1_idx", "feat2_idx", "score"])
    feat_names = X.columns.to_list()
    interaction_df["feat1"] = interaction_df["feat1_idx"].apply(lambda x: feat_names[int(x)])
    interaction_df["feat2"] = interaction_df["feat2_idx"].apply(lambda x: feat_names[int(x)])

    # 피처별로 총 상호작용 점수 합산
    interaction_strength = pd.concat([
        interaction_df.groupby("feat1")["score"].sum(),
        interaction_df.groupby("feat2")["score"].sum()
    ], axis=1).fillna(0).sum(axis=1)

    # 모든 피처별 요약
    summary_df = pd.DataFrame({
        "RF_Importance": rf_importances,
        "Interaction_Score": interaction_strength
    }).fillna(0).sort_values(by="RF_Importance")

    print("\n 전체 피처 중요도 + 상호작용 요약:")

    sorted_summary = summary_df.sort_values(by=["RF_Importance", "Interaction_Score"])

    for feat, row in sorted_summary.iterrows():
        print(
            f"{feat:30s} | RF_Importance: {row['RF_Importance']:.6f} | Interaction_Score: {row['Interaction_Score']:.6f}")

    # 그룹 분류 함수 정의
    def classify_group(row):
        imp = row['RF_Importance']
        inter = row['Interaction_Score']
        if imp == 0.0 and inter == 0.0:
            return 'A (무쓸모)'
        elif imp > 0.0 and inter == 0.0:
            return 'B (단독만 기여)'
        elif imp == 0.0 and inter > 0.0:
            return 'C (상호작용형)'
        else:
            return 'D (핵심 피처)'

    # 그룹 컬럼 추가
    summary_df['Group'] = summary_df.apply(classify_group, axis=1)

    # 그룹별 정렬 출력
    grouped = summary_df.sort_values(by='Group')

    print("\n 중요도 + 상호작용 기반 피처 분류:\n")
    for group_name, group_df in grouped.groupby('Group'):
        print(f" {group_name} — {len(group_df)}개")
        for feat, row in group_df.sort_values(by=["RF_Importance", "Interaction_Score"]).iterrows():
            print(f"  {feat:30s} | RF: {row['RF_Importance']:.6f} | INT: {row['Interaction_Score']:.6f}")
        print()

    return summary_df


def remove_useless_features(df, summary_df):
    """중요도 낮은 피처 제거"""
    print("중요도 낮은 피처 제거 중...")

    # A, B 그룹에 해당하는 피처 제거
    drop_features = summary_df[
        summary_df['Group'].isin(['A (무쓸모)', 'B (단독만 기여)'])
    ].index.tolist()

    print(f" 제거할 A+B 그룹 피처 개수: {len(drop_features)}개")
    if len(drop_features) > 0:
        print(f" 제거 피처 일부 예시:", drop_features[:10], "...")

    # 실제 제거
    df = df.drop(columns=[col for col in drop_features if col in df.columns], errors='ignore')
    print(f" 제거 후 데이터 shape: {df.shape}")

    return df


def main(train_path, output_path, test_path=None, test_output_path=None):
    """
    시계열 기반 전처리 메인 함수

    Parameters:
    -----------
    train_path : str
        훈련 데이터 경로
    output_path : str
        전처리된 훈련 데이터 저장 경로
    test_path : str, optional
        테스트 데이터 경로
    test_output_path : str, optional
        전처리된 테스트 데이터 저장 경로
    """
    # 1. 데이터 로드
    train_df = load_data(train_path)
    test_df = None
    if test_path:
        print("\n테스트 데이터 로드 중...")
        test_df = load_data(test_path)

    # 2. 불필요한 컬럼 제거
    train_df = drop_unnecessary_columns(train_df)
    if test_df is not None:
        test_df = drop_unnecessary_columns(test_df)

    # 3. 시계열 컬럼 추출
    timeseries_df, default_col_df, timeseries_cols, default_cols = extract_timeseries_columns(train_df)

    # 테스트 데이터의 시계열 컬럼 추출 (훈련 데이터와 동일한 컬럼 사용)
    if test_df is not None:
        # 훈련 데이터에서 추출한 시계열/비시계열 컬럼 기반으로 분리
        test_timeseries_cols = [col for col in timeseries_cols if col in test_df.columns]
        test_default_cols = [col for col in default_cols if col in test_df.columns]

        test_timeseries_df = test_df[test_timeseries_cols].copy()
        test_default_col_df = test_df[test_default_cols].copy()

        print(f"\n테스트 데이터 시계열 컬럼 수: {len(test_timeseries_cols)}")
        print(f"테스트 데이터 비시계열 컬럼 수: {len(test_default_cols)}")

    # 4. 키워드 기반 필터링 (첫 번째 세트)
    drop_keywords = [
        'sms', '분실도난', '비밀번호', '정보변경', '내역',
        '가맹점', '방문', '수신', '오류', '페이', '오프라인',
        '발송', '캠페인', '보험', '부대서비스'
    ]
    timeseries_df, ts_dropped_first = filter_by_keywords(timeseries_df, drop_keywords)

    # 테스트 데이터도 동일한 키워드로 필터링
    if test_df is not None:
        test_timeseries_df, _ = filter_by_keywords(test_timeseries_df, drop_keywords)

    # 5. 상관관계 분석 (훈련 데이터만)
    timeseries_numeric = timeseries_df.select_dtypes(include=[np.number])
    default_numeric = default_col_df.select_dtypes(include=[np.number])
    corr_results, top_corr = analyze_cross_correlation(timeseries_numeric, default_numeric, top_n=100)

    # 6. 상관관계 시각화 (선택적)
    # visualize_cross_correlation(corr_results, timeseries_numeric, default_numeric, top_n=15)

    # 7. 심화 분석
    high_corr, ts_best, def_best = deep_analysis_correlations(corr_results, threshold=0.3)

    # 8. 상관관계가 높은 중복 변수 제거
    to_drop = remove_high_corr_duplicates(corr_results, timeseries_cols)
    print(f"\n제거할 비시계열 컬럼 수: {len(to_drop)}개")
    for col in to_drop[:10]:
        print(f"  - {col}")
    if len(to_drop) > 10:
        print(f"  ... 외 {len(to_drop) - 10}개 더")

    # 비시계열 데이터프레임에서 제거
    default_col_df_cleaned = default_col_df.drop(columns=to_drop, errors='ignore')

    # 테스트 데이터도 동일한 컬럼 제거
    if test_df is not None:
        test_to_drop = [col for col in to_drop if col in test_default_col_df.columns]
        test_default_col_df_cleaned = test_default_col_df.drop(columns=test_to_drop, errors='ignore')

    # 9. 최종 데이터프레임 구성 (첫 번째 병합)
    final_train_df = pd.concat([timeseries_df, default_col_df_cleaned], axis=1)

    if test_df is not None:
        final_test_df = pd.concat([test_timeseries_df, test_default_col_df_cleaned], axis=1)

    print(f"\n최종 학습 데이터 shape: {final_train_df.shape}")
    print(f"사용된 시계열 변수 수: {len(timeseries_df.columns)}")
    print(f"남은 비시계열 변수 수: {len(default_col_df_cleaned.columns)}")

    if test_df is not None:
        print(f"\n최종 테스트 데이터 shape: {final_test_df.shape}")

    # 10. 요약 통계 계산 (훈련 데이터만)
    summary_df = calculate_summary_statistics(final_train_df)

    # 11. 추가 키워드 기반 필터링 (두 번째 세트)
    additional_drop_keywords = [
        'IB', '불만', '이용건수', '이용후경과월', 'RP', '신청건수', '컨택건수', '이자율',
        'rv', '증감률', '변동률', '여부', '횟수', '경과월', '카드수', '쇼핑', '교통',
        '여유', '업종', 'RP', '증감', '카이용월수', '이용경과월', '포인트', '마일', '선결제',
        '순위', 'Life', '시도명', 'OS'
    ]

    # 시계열 처리
    timeseries_df, ts_dropped = drop_columns_by_keywords(timeseries_df, additional_drop_keywords, df_name="시계열")

    # 디폴트 처리
    default_col_df, def_dropped = drop_columns_by_keywords(default_col_df, additional_drop_keywords, df_name="비시계열")

    # 테스트 데이터도 동일한 키워드로 필터링
    if test_df is not None:
        test_timeseries_df, _ = drop_columns_by_keywords(test_timeseries_df, additional_drop_keywords,
                                                         df_name="테스트 시계열")
        test_default_col_df, _ = drop_columns_by_keywords(test_default_col_df, additional_drop_keywords,
                                                          df_name="테스트 비시계열")

    # summary_df에서 제거된 컬럼 반영
    all_dropped = set(ts_dropped + def_dropped)
    summary_df = summary_df[~summary_df['column'].isin(all_dropped)]

    # 최종 출력
    print(f"\n 제거 후 시계열 컬럼 수: {timeseries_df.shape[1]}")
    print(f" 제거 후 비시계열 컬럼 수: {default_col_df.shape[1]}")
    print(f" 제거 후 summary_df shape: {summary_df.shape}")
    print(summary_df.head(10).to_string(index=False))

    # 12. 정제된 시계열 + 원본 비시계열 결합 (두 번째 병합)
    final_train_df = pd.concat([timeseries_df, default_col_df], axis=1)

    if test_df is not None:
        final_test_df = pd.concat([test_timeseries_df, test_default_col_df], axis=1)

    print(f" 최종 학습용 데이터 shape: {final_train_df.shape}")
    if test_df is not None:
        print(f" 최종 테스트용 데이터 shape: {final_test_df.shape}")

    # 13. 컬럼 샘플 출력
    print("남은 컬럼 샘플:")
    for col in final_train_df.columns[:min(20, len(final_train_df.columns))]:
        print(f" - {col}")

    # 14. object 타입 컬럼 제거 (훈련: ID 제거 & Segment 유지, 테스트: ID 유지 & Segment 제거)
    obj_cols = final_train_df.select_dtypes(include=['object']).columns
    print(f"\n 총 {len(obj_cols)}개 object 타입 컬럼이 있습니다.\n")

    # 훈련 데이터: 연령, Segment 제외한 컬럼 제거 (ID 포함하여 제거)
    cols_to_drop = [col for col in obj_cols if col not in ['연령', 'Segment']]
    final_train_df = final_train_df.drop(columns=cols_to_drop)

    # 테스트 데이터: 연령, ID 제외한 컬럼 제거 (Segment 포함하여 제거)
    if test_df is not None:
        test_obj_cols = final_test_df.select_dtypes(include=['object']).columns
        test_cols_to_drop = [col for col in test_obj_cols if col not in ['연령', 'ID']]
        final_test_df = final_test_df.drop(columns=test_cols_to_drop)

    print(f"훈련 데이터 남은 object 컬럼: {final_train_df.select_dtypes(include='object').columns.tolist()}")
    if test_df is not None:
        print(f"테스트 데이터 남은 object 컬럼: {final_test_df.select_dtypes(include='object').columns.tolist()}")

    # 15. 피처 중요도 분석 (훈련 데이터만)
    feature_summary_df = analyze_feature_importance(final_train_df)

    # 16. 무의미한 피처 제거
    if feature_summary_df is not None:
        # A, B 그룹에 해당하는 피처 찾기
        drop_features = feature_summary_df[
            feature_summary_df['Group'].isin(['A (무쓸모)', 'B (단독만 기여)'])
        ].index.tolist()

        # 실제 제거
        print(f" 제거할 A+B 그룹 피처 개수: {len(drop_features)}개")
        if len(drop_features) > 0:
            print(f" 제거 피처 일부 예시:", drop_features[:10], "...")

        final_train_df = final_train_df.drop(columns=[col for col in drop_features if col in final_train_df.columns],
                                             errors='ignore')

        # 테스트 데이터에도 동일한 피처 제거
        if test_df is not None:
            test_drop_features = [col for col in drop_features if col in final_test_df.columns]
            final_test_df = final_test_df.drop(columns=test_drop_features, errors='ignore')

    # 17. 최종 데이터 저장
    final_train_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"전처리 완료. 파일 저장됨: {output_path}")

    if test_df is not None and test_output_path:
        final_test_df.to_csv(test_output_path, index=False, encoding='utf-8')
        print(f"테스트 데이터 전처리 완료. 파일 저장됨: {test_output_path}")

    if test_df is not None:
        return final_train_df, final_test_df
    else:
        return final_train_df


if __name__ == "__main__":
    train_path = "../dataset/card_train.csv"
    output_path = "../dataset/timeseries_preprocessed_train.csv"
    test_path = "../dataset/card_test.csv"  # 테스트 데이터 경로 (없으면 None)
    test_output_path = "../dataset/timeseries_preprocessed_test.csv"  # 테스트 출력 경로

    # 테스트 데이터가 있는 경우
    if os.path.exists(test_path):
        train_df, test_df = main(train_path, output_path, test_path, test_output_path)
    else:
        train_df = main(train_path, output_path)