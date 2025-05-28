import os
import numpy as np
import joblib
from sklearn.model_selection import StratifiedKFold
from CardClassification.data import Dataset
from CardClassification.train.base_train import BaseTrain
from CardClassification.train import Trainer
from CardClassification.utils import compute_class_weight_dict, set_seed
from CardClassification.train.hyperopt import tune_model

def main(kfold=False, n_splits=10):

    ds = Dataset(csv_path="CardClassification/dataset/final_train.csv", target_column="Segment")

    def build_params(y):
        cw = compute_class_weight_dict(y)
        sample_weight = np.array([cw[y_] for y_ in y])
        cat_weights = [cw.get(i, 1.0) for i in sorted(cw)]
        return cw, sample_weight, cat_weights

    if kfold:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        for fold, (train_idx, val_idx) in enumerate(skf.split(ds.X, ds.y), 1):
            print(f"\n📦 Fold {fold}/{n_splits}")

            X_train, X_val = ds.X[train_idx], ds.X[val_idx]
            y_train, y_val = ds.y[train_idx], ds.y[val_idx]

            cw, sample_weight, cat_weights = build_params(y_train)

            xgb_params = tune_model(X_train, y_train, model_type="xgb", n_trials=20)
            lgbm_params = tune_model(X_train, y_train, model_type="lgbm", n_trials=20)
            cat_params = tune_model(X_train, y_train, model_type="cat", n_trials=20)

            cat_params["class_weights"] = cat_weights

            base = BaseTrain(xgb_params, lgbm_params, cat_params)

            base.train_xgb(X_train, y_train, sample_weight)
            base.train_lgbm(X_train, y_train, sample_weight)
            base.train_cat(X_train, y_train, sample_weight)

            print(f"\n🔸 XGBoost Fold{fold}")
            Trainer(base.xgb_model).evaluate(X_val, y_val)

            print(f"\n🔸 LightGBM Fold{fold}")
            Trainer(base.lgbm_model).evaluate(X_val, y_val)

            print(f"\n🔸 CatBoost Fold{fold}")
            Trainer(base.cat_model).evaluate(X_val, y_val)

            base.save_models("./outputs", fold_idx=fold)
    else:
        print("\n🚀 Single Split Mode (8:1:1)")
        cw, sample_weight, cat_weights = build_params(ds.y_train)

        xgb_params = dict(n_estimators=150, max_depth=5, learning_rate=0.07,
                          objective="multi:softprob", num_class=len(cw),
                          eval_metric="mlogloss", use_label_encoder=False)
        lgbm_params = dict(n_estimators=150, max_depth=-1, learning_rate=0.07)
        cat_params  = dict(iterations=150, depth=6, learning_rate=0.07,
                           loss_function="MultiClass", verbose=False,
                           class_weights=cat_weights)

        base = BaseTrain(xgb_params, lgbm_params, cat_params)

        print("\n🔸 XGBoost Training")
        base.train_xgb(ds.X_train, ds.y_train, sample_weight)
        Trainer(base.xgb_model).evaluate(ds.X_test, ds.y_test)

        print("\n🔸 LightGBM Training")
        base.train_lgbm(ds.X_train, ds.y_train, sample_weight)
        Trainer(base.lgbm_model).evaluate(ds.X_test, ds.y_test)

        print("\n🔸 CatBoost Training")
        base.train_cat(ds.X_train, ds.y_train, sample_weight)
        Trainer(base.cat_model).evaluate(ds.X_test, ds.y_test)

        base.save_models("./outputs", fold_idx="full")

if __name__ == "__main__":
    set_seed(42)
    main(kfold=True)  # or main(kfold=False)
