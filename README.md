본 프로젝트는 천안시 블루문 프로그램 중 팀 프로젝트의 일환으로 Dacon의 신용카드 고객 세그먼트 분류 대회의 
데이터를 가공하여 사용된 코드를 모아 놓은 것입니다. 다양한 전처리 파이프라인과 앙상블 기반 분류 방법을 제공합니다.
원본 데이터는  [Dacon](https://dacon.io/competitions/official/236460/data) 해당 링크를 통해 받으실 수 있습니다.
단, 본 프로젝트에 사용된 데이터는 원본 데이터에서 한번 가공된 데이터입니다.

## 프로젝트 구조

- **PostPreprocessing/** – 원본 학습 데이터를 시계열, 라이프사이클, 포인트/혜택 기준 등 여러 형식으로 전처리하는 스크립트
- **preprocess.py** – 전처리된 CSV 파일을 이용해 10폴드 교차 검증용 데이터셋을 생성
- **approaches/** – `binary`, `timeseries`, `credit`, `lifecycle`, `point`, `two_stage` 등 개별 모델링 전략을 모아둔 디렉터리
- **ensemble.py** – 폴드 데이터셋을 사용해 모델을 학습하고 평가하는 메인 스크립트
- **CardClassification/** – 설정 파일과 각종 유틸리티 모듈, 추가 학습 루틴을 포함합니다.

샘플 실험 결과로 생성된 혼동 행렬 이미지(`conf_matrix_noweight.png`, `conf_matrix_weighted.png`)도 함께 제공됩니다.

실제 학습 데이터는 포함되어 있지 않으므로 데이터 경로는 전처리 스크립트 상단에서 사용자 환경에 맞게 수정해야 합니다.

## 설치 방법

```python
git clone https://github.com/zzunnii/CreditCardCustomerSegmentation.git
```

```bash
pip install -r requirements.txt
```

## 사용법

### 1. 데이터 전처리
다음 명령어로 복합 전처리 파이프라인을 실행하면 `dataset/` 폴더 아래에 여러 전처리 CSV 파일이 생성됩니다. 경로는 스크립트에서 수정할 수 있습니다.

```bash
python PostPreprocessing/all_preprocessing.py --train_path <train_csv> --test_path <test_csv>
```

### 2. 폴드 데이터셋 생성
학습에 사용할 10폴드 확장 데이터를 만듭니다.

```bash
python preprocess.py
```

기본 출력 폴더는 `./dataset/fold_datasets/` 입니다.

### 3. 모델 학습 및 평가
모든 접근 방식을 학습한 후 테스트 세트에서 평가합니다.

```bash
python ensemble.py --fold_dir ./dataset/fold_datasets --output_dir ./results
```

`--tune` 옵션을 추가하면 하이퍼파라미터 튜닝도 수행할 수 있습니다. 결과와 혼동 행렬은 지정한 출력 폴더에 저장됩니다.

## 요구 사항

파이썬 3.8 이상을 권장하며 세부 패키지 버전은 `requirements.txt`에 나와 있습니다.

## 라이선스
본 프로젝트의 코드는 MIT 라이선스를 따르며, 데이터셋의 저작권 및 출처는 Dacon에 있습니다.

## 기여자
호서대학교 이성준
호서대학교 이규상
단국대학교 송에스더
단국대학교 이소윤
상명대학교 강희대
