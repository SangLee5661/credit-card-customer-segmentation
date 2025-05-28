from sklearn.metrics import f1_score, accuracy_score
from CardClassification.utils import evaluate_metrics

class Trainer:
    def __init__(self, model):
        self.model = model

    def train(self, X_train, y_train, sample_weight=None):
        self.model.fit(X_train, y_train, sample_weight=sample_weight)

    def evaluate(self, X_val, y_val):
        y_pred = self.model.predict(X_val)
        return evaluate_metrics(y_val, y_pred)
