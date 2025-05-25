from CardClassification.data import Dataset
from CardClassification.train import Trainer
from xgboost import XGBClassifier

def main():
    # 데이터 불러오기
    dataset = Dataset(csv_path="CardClassification/dataset/card_train.csv", target_column="Segment")

    # 모델 정의
    model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1)

    # 훈련 및 평가
    trainer = Trainer(model)
    trainer.train(dataset.X_train, dataset.y_train)
    trainer.evaluate(dataset.X_val, dataset.y_val)

if __name__ == "__main__":
    main()
