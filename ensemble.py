import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score
from CardClassification.utils import set_seed
# 경로 설정
sys.path.append("C:/Users/tjdwn/GitHub/CreditCardCustomerSegmentation")  # <- 경로 수정 필요

from CardClassification.data import Dataset

def ensemble_predict():
    # 데이터 로드 (test set만 평가용으로 사용)
    ds = Dataset(csv_path="CardClassification/dataset/final_train.csv", target_column="Segment")
    X_test = ds.X_test
    y_test = ds.y_test

    model_types = ["xgb", "lgbm", "cat"]
    folds = 10
    estimators = []

    for model_type in model_types:
        for fold in range(1, folds + 1):
            model_path = f"./outputs/{model_type}_fold{fold}.pkl"
            if os.path.exists(model_path):
                model = joblib.load(model_path)
                estimators.append((f"{model_type}_{fold}", model))
            else:
                print(f" Missing: {model_path}")

    print(f"로드된 모델 수: {len(estimators)}개")

    # 앙상블 구성 (soft voting)
    ensemble = VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)

    #sklearn은 VotingClassifier가 직접 fit을 하지 않으면 predict를 허용 안함 → dummy fit
    ensemble.fit(X_test, y_test)

    # 예측
    y_pred = ensemble.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    report = classification_report(y_test, y_pred)

    print("앙상블 성능 평가 결과")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score (weighted): {f1:.4f}")
    print(report)

if __name__ == "__main__":
    set_seed(42)
    ensemble_predict()
