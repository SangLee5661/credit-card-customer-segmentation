# 신용카드 고객 세그먼트 분류

신용카드 고객 데이터(피처 700여 개)로 고객 등급 **A~E** 를 분류하는 5인 팀 프로젝트입니다.
천안시 블루문 프로그램의 팀 프로젝트로, 데이콘 [신용카드 고객 세그먼트 분류 AI 경진대회](https://dacon.io/competitions/official/236460/data) 데이터를 가공해 사용했습니다.

- **기간:** 2025.05 ~ 2025.06
- **스택:** Python, pandas, scikit-learn, XGBoost, LightGBM, CatBoost, imbalanced-learn, Optuna
- **원본 저장소:** [zzunnii/CreditCardCustomerSegmentation](https://github.com/zzunnii/CreditCardCustomerSegmentation) (커밋 기록 유지)

## 문제

| 등급 | 개수 | 비율 |
| --- | ---: | ---: |
| E | 56,505 | 80.1% |
| D | 10,270 | 14.6% |
| C | 3,753 | 5.3% |
| A | 28 | 0.04% |
| B | 4 | 0.006% |

전부 E로 찍어도 정확도가 약 80%인 **극단적 불균형** 데이터입니다. A·B 등급은 합쳐서 32명뿐입니다.

## 접근 방법

팀원마다 다른 관점으로 문제를 나눠 모델을 만든 뒤 비교·결합했습니다.

| 접근 | 내용 | 담당 |
| --- | --- | --- |
| **Binary** | E vs Non-E 이진 분류 + 카드 도메인 파생변수 | **이규상 (본인)** |
| Credit | 신용도 기반 파생변수 | 강희대 |
| Lifecycle | 고객 생애 단계 기반 | 송에스더 |
| Point | 포인트·혜택 기반 | 이소윤 |
| TimeSeries | 6개월 시계열 패턴 기반 | 이성준 |
| Two-stage | 1단계에서 E 여부를 가르고, 2단계에서 A~D를 세분화 | 팀 |

**공통 전략**
- 10-Fold 교차검증
- 소수 클래스 증강은 폴드 안에서만 적용해 검증 누수를 막음
  - 50개 미만 클래스는 3배로 복제
  - 5개 이하 클래스는 SMOTE
  - 나머지는 BorderlineSMOTE
- 클래스 가중치, Optuna 하이퍼파라미터 튜닝

## 내 역할: E vs Non-E 이진 분류

**도메인 파생변수** ([`PostPreprocessing/binary_based_preprocess.py`](PostPreprocessing/binary_based_preprocess.py))

| 파생변수 | 의미 |
| --- | --- |
| 한도 대비 사용률 | 소비 규모를 한도로 나눠 고객 간 비교가 가능하게 함 (0~2로 clip) |
| 잔여 한도 비율 | 남은 한도 여유 |
| 한도 초과 여부 | 상환 부담 신호 (0/1) |
| 로그·제곱근 변환 | 한쪽으로 치우친 금액 분포 완화 |
| 행별 통계 | 고객별 활동 수준 요약 (평균·표준편차·최대·최소·범위) |

0으로 나누기, 무한값, 극단값이 생기지 않도록 방어 코드를 넣었습니다. 스케일링 후 SelectKBest로 상위 100개 피처만 사용했습니다.

**모델** ([`approaches/binary.py`](approaches/binary.py))
- XGBoost와 LightGBM의 소프트 보팅
- 가중치 없음, 클래스 가중치, Optuna 튜닝 + 가중치의 3가지 변형을 비교
- 폴드별로 precision, recall, F1, 혼동행렬을 저장
- 이 모델은 Two-stage 구조에서 "E인지 아닌지"를 먼저 가르는 **1단계** 역할을 합니다.

## 결과

| 항목 | 값 |
| --- | --- |
| 이진 분류 (E vs Non-E) 정확도 | 94% (가중치 유무와 관계없이 동일) |
| 최종 테스트 Accuracy | 0.8947 |
| 최종 테스트 Weighted F1 | 0.8898 |
| 최종 테스트 Macro F1 | 0.5699 |

- 정확도는 높지만, E 비율이 80%라 기준선 자체가 높습니다. 그래서 precision·recall·혼동행렬을 함께 봤습니다.
- Macro F1이 낮은 이유는 A·B 등급이 28·4명뿐이라 사실상 학습이 불가능했기 때문입니다. A 등급의 recall은 0이었습니다.

## 회고

- **가중치 효과가 없었던 이유:** 가중치를 줘도 결과가 같았습니다. 원인으로 의심되는 것은 `VotingClassifier.fit()`이 하위 모델을 다시 학습하는 동작이에요. 이때 `sample_weight`를 넘기지 않으면 앞서 가중치로 학습한 결과가 버려집니다. 수정한다면 `fit`에 `sample_weight`를 직접 넘기거나 `scale_pos_weight`를 쓰겠습니다.
- **누수 지점:** 스케일러와 SelectKBest를 폴드 분할 전에 전체 데이터로 fit했습니다. 파이프라인 안에 넣어 폴드마다 따로 fit하는 것이 맞습니다.
- **파생변수 검증:** 파생변수를 넣기 전과 후를 비교하는 실험을 하지 못했습니다.

## 후속 작업: Tableau 대시보드

같은 데이터를 카드사 CRM 실무자용 **Tableau 대시보드**로 다시 설계했습니다 (2026.12, 개인).
분류 모델에서 만든 파생변수 `한도 대비 사용률`을 대시보드의 실무 지표로 이어서 썼습니다.
DuckDB로 240만 행을 7,926행으로 집계해 "고객 80.1%인 E 등급의 이용금액 비중은 50.8%"라는 공략 포인트를 찾았습니다.
→ [tableau-dashboard/](tableau-dashboard/)

## 프로젝트 구조

- **PostPreprocessing/** – 원본 학습 데이터를 시계열, 라이프사이클, 포인트/혜택, 신용, 이진 분류 기준 등 여러 형식으로 전처리하는 스크립트
- **preprocess.py** – 전처리된 CSV로 10폴드 교차검증용 데이터셋 생성
- **approaches/** – `binary`, `timeseries`, `credit`, `lifecycle`, `point`, `two_stage` 개별 모델링 전략
- **ensemble.py** – 폴드 데이터셋으로 모델을 학습·평가하는 메인 스크립트
- **CardClassification/** – 설정, 유틸리티, 추가 학습 루틴
- **tableau-dashboard/** – 후속 Tableau 대시보드 (집계 스크립트, 통합 문서, 기획서)

## 실행 방법

데이터는 포함되어 있지 않습니다. 원본은 [데이콘](https://dacon.io/competitions/official/236460/data)에서 받을 수 있고, 이 프로젝트는 원본을 한 번 가공한 데이터를 사용했습니다.

```bash
pip install -r requirements.txt

# 1. 전처리 (dataset/ 아래에 전처리 CSV 생성)
python PostPreprocessing/all_preprocessing.py --train_path <train_csv> --test_path <test_csv>

# 2. 10폴드 데이터셋 생성 (./dataset/fold_datasets/)
python preprocess.py

# 3. 학습·평가 (--tune 을 붙이면 하이퍼파라미터 튜닝)
python ensemble.py --fold_dir ./dataset/fold_datasets --output_dir ./results
```

Python 3.8 이상을 권장합니다.

## 팀

호서대학교 이성준 · 호서대학교 이규상 · 단국대학교 송에스더 · 단국대학교 이소윤 · 상명대학교 강희대

> 원본 README의 표기에 따라 코드는 MIT 라이선스이며, 데이터의 저작권과 출처는 데이콘(Dacon)에 있습니다.
