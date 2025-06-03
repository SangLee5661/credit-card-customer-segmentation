"""
stacking_ensemble.py
────────────────────────────────────────────────────────
- TopicStacking  : 각 전처리 주제(binary 제외)는 5-class 분류
- TwoStageEnsemble : ① binary(E vs non-E) → ② timeseries( A/B/C/D ) 4-class
────────────────────────────────────────────────────────
"""

import os, argparse, warnings, joblib
import numpy as np, pandas as pd
from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from CardClassification.data import AugmentedDataset
from CardClassification.utils import (
    set_seed, compute_class_weight_dict, plot_confusion_matrix
)
from CardClassification.train.hyperopt import tune_model

warnings.filterwarnings("ignore")

# ────────────────────── CLI ──────────────────────
def parse_args():
    p = argparse.ArgumentParser("10-Fold Stacking + Two-Stage Ensemble")
    p.add_argument("--base_fold_dir", default="./dataset/fold_datasets")
    p.add_argument("--preproc_types", nargs="+",
                   default=["binary", "timeseries", "credit", "lifecycle", "point"])
    p.add_argument("--n_folds", type=int, default=10)
    p.add_argument("--meta_cv", type=int, default=3)
    p.add_argument("--tune", action="store_true", default=False)
    p.add_argument("--n_trials", type=int, default=50)
    p.add_argument("--save_models", action="store_true", default=True)
    p.add_argument("--output_dir", default="./stacking_results")
    p.add_argument("--e_class", type=int, default=4)
    return p.parse_args()

# ────────────────────── helpers ──────────────────────
def _meta(seed, n_cls):
    return LogisticRegression(max_iter=1000, solver="lbfgs",
                              multi_class="ovr" if n_cls > 2 else "auto",
                              random_state=seed)

def _xgb_common(p, n_cls, binary, seed):
    p.update(dict(objective="binary:logistic" if binary else "multi:softprob",
                  num_class=1 if binary else n_cls,
                  eval_metric="logloss" if binary else "mlogloss",
                  random_state=seed, n_jobs=-1))
    return p

def _build_base_models(preproc, X, y, seed, tune, n_trials):
    n_cls  = len(np.unique(y))
    binary = n_cls == 2

    if tune:
        if preproc == "lifecycle":
            rf_p  = {"n_estimators": 300, "max_depth": 12, "random_state": seed}
            lgb_p = tune_model(X, y, "lgbm", n_trials)
        elif preproc == "point":
            lgb_p = tune_model(X, y, "lgbm", n_trials)
            cat_p = {"iterations": 300, "depth": 8, "learning_rate": 0.05,
                     "random_seed": seed, "verbose": 0}
        else:  # binary, timeseries, credit
            xgb_p = tune_model(X, y, "xgb",  n_trials)
            lgb_p = tune_model(X, y, "lgbm", n_trials)
    else:
        xgb_p = {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
                 "subsample": 0.8, "colsample_bytree": 0.8}
        lgb_p = {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
                 "subsample": 0.8, "colsample_bytree": 0.8}
        rf_p  = {"n_estimators": 300, "max_depth": 12, "random_state": seed}
        cat_p = {"iterations": 300, "depth": 8, "learning_rate": 0.05,
                 "random_seed": seed, "verbose": 0}

    if preproc in {"binary", "timeseries", "credit"}:
        xgb_p = _xgb_common(xgb_p, n_cls, binary, seed)
        lgb_p.update(dict(objective="binary" if binary else "multiclass",
                          num_class=1 if binary else n_cls,
                          random_state=seed, n_jobs=-1, verbose=-1))

    if preproc == "lifecycle":
        return [("rf", RandomForestClassifier(**rf_p)),
                ("lgbm", LGBMClassifier(**lgb_p))]
    if preproc == "point":
        return [("lgbm", LGBMClassifier(**lgb_p)),
                ("cat",  CatBoostClassifier(**cat_p))]
    return [("xgb", XGBClassifier(**xgb_p)),
            ("lgbm", LGBMClassifier(**lgb_p))]

# ───────────────── topic-wise stacking (5-class, binary 예외) ─────────────────
class TopicStacking:
    def __init__(self, name, fold_dir, *, n_folds, meta_cv,
                 tune, n_trials, seed, e_class, out_root):
        self.name = name
        self.ds   = AugmentedDataset(fold_dir=fold_dir)
        self.n_folds, self.meta_cv = n_folds, meta_cv
        self.tune, self.n_trials   = tune, n_trials
        self.seed_base, self.e     = seed,  e_class
        self.fold_models, self.perf_test = {}, {}
        self.weights = None
        self.out_dir = os.path.join(out_root, name)
        os.makedirs(os.path.join(self.out_dir, "models"), exist_ok=True)

    def _train_fold(self, k):
        X, y = self.ds.load_fold_data(k)["X_train_aug"], \
               self.ds.load_fold_data(k)["y_train_aug"]
        if self.name == "binary":
            y = (y == self.e).astype(int)

        base = _build_base_models(self.name, X, y,
                                  self.seed_base+k, self.tune, self.n_trials)
        clf  = StackingClassifier(base, _meta(self.seed_base+k, len(np.unique(y))),
                                  cv=self.meta_cv, stack_method="predict_proba", n_jobs=-1)
        clf.fit(X, y, sample_weight=[compute_class_weight_dict(y)[yy] for yy in y])
        self.fold_models[k] = clf

    def fit(self):
        for k in range(1, self.n_folds+1):
            self._train_fold(k)

    # weight = (acc+f1)/2
    def _compute_weights(self):
        X_t, y_t = self.ds.load_test_data()
        if self.name == "binary":
            y_t = (y_t == self.e).astype(int)

        scores=[]
        for k,m in self.fold_models.items():
            y_hat = m.predict(X_t)
            sc = 0.5*accuracy_score(y_t,y_hat)+0.5*f1_score(y_t,y_hat,average="macro")
            self.perf_test[k] = dict(acc=accuracy_score(y_t,y_hat),
                                     f1=f1_score(y_t,y_hat,average="macro"))
            scores.append(sc)
        self.weights = np.array(scores)/np.sum(scores)

    def predict_test(self, thr=0.4):
        if self.weights is None:
            self._compute_weights()

        X_t, y_t = self.ds.load_test_data()
        if self.name == "binary":
            y_t = (y_t == self.e).astype(int)

        prob = np.average([m.predict_proba(X_t) for m in self.fold_models.values()],
                          axis=0, weights=self.weights)
        if self.name == "binary":
            y_pred = (prob[:,1] > thr).astype(int)
            cls_names=["non-E","E"]
        else:
            y_pred = prob.argmax(1)
            cls_names=["A","B","C","D","E"]

        plot_confusion_matrix(
            y_t, y_pred, cls_names,
            f"{self.name} Ensemble",
            os.path.join(self.out_dir,f"{self.name}_conf.png"),
            normalized=False
        )
        return dict(accuracy=accuracy_score(y_t,y_pred),
                    f1_weighted=f1_score(y_t,y_pred,average="weighted"))

    def save(self, save_models):
        if save_models:
            for k,m in self.fold_models.items():
                joblib.dump(m, os.path.join(self.out_dir,"models",f"fold_{k}.pkl"))

# ────────────────────── two-stage (E vs non-E → ABCD) ──────────────────────
class TwoStageEnsemble:
    def __init__(self, fold_bin, fold_ts, *, e_class, n_folds, meta_cv,
                 tune, n_trials, seed, out_dir):
        self.e = e_class
        self.n_folds, self.meta_cv = n_folds, meta_cv
        self.tune, self.n_trials   = tune, n_trials
        self.seed = seed
        self.ds_bin = AugmentedDataset(fold_bin)
        self.ds_ts  = AugmentedDataset(fold_ts)
        self.bin_models, self.multi_models = {}, {}
        self.out_dir = os.path.join(out_dir,"two_stage")
        os.makedirs(os.path.join(self.out_dir,"models"), exist_ok=True)

    def _train_fold(self,k):
        # binary
        Xb,yb = self.ds_bin.load_fold_data(k)["X_train_aug"],\
                self.ds_bin.load_fold_data(k)["y_train_aug"]
        yb = (yb==self.e).astype(int)
        mb = StackingClassifier(
                _build_base_models("binary",Xb,yb,self.seed+k,self.tune,self.n_trials),
                _meta(self.seed+k,2), cv=self.meta_cv,stack_method="predict_proba",n_jobs=-1)
        mb.fit(Xb,yb, sample_weight=[compute_class_weight_dict(yb)[yy] for yy in yb])
        self.bin_models[k]=mb

        # multi 4-class(ABCD)
        Xt,yt = self.ds_ts.load_fold_data(k)["X_train_aug"],\
                self.ds_ts.load_fold_data(k)["y_train_aug"]
        mask  = yt!=self.e
        Xt_m, yt_m = Xt[mask], yt[mask]
        mm = StackingClassifier(
                _build_base_models("timeseries",Xt_m,yt_m,self.seed+k,self.tune,self.n_trials),
                _meta(self.seed+k,4), cv=self.meta_cv,stack_method="predict_proba",n_jobs=-1)
        mm.fit(Xt_m,yt_m,sample_weight=[compute_class_weight_dict(yt_m)[yy] for yy in yt_m])
        self.multi_models[k]=mm

    def fit(self):
        for k in range(1,self.n_folds+1):
            self._train_fold(k)

    def _vote(self,models,X):
        return np.mean([m.predict_proba(X) for m in models],axis=0)

    def predict_test(self,thr=0.4):
        Xb_test,y_true = self.ds_bin.load_test_data()
        Xt_test,_      = self.ds_ts.load_test_data()
        prob_bin = self._vote(self.bin_models.values(), Xb_test)[:,1]
        is_E = prob_bin > thr
        y_pred = np.empty_like(y_true)
        y_pred[is_E]=self.e
        if (~is_E).any():
            prob_multi = self._vote(self.multi_models.values(), Xt_test[~is_E])
            y_pred[~is_E] = prob_multi.argmax(1)

        plot_confusion_matrix(
            y_true, y_pred, ["A","B","C","D","E"],
            "Two-Stage Ensemble",
            os.path.join(self.out_dir,"two_stage_conf.png"),
            normalized=False
        )
        return dict(accuracy=accuracy_score(y_true,y_pred),
                    f1_weighted=f1_score(y_true,y_pred,average="weighted"))

    def save(self):
        for k,m in self.bin_models.items():
            joblib.dump(m, os.path.join(self.out_dir,"models",f"bin_{k}.pkl"))
        for k,m in self.multi_models.items():
            joblib.dump(m, os.path.join(self.out_dir,"models",f"multi_{k}.pkl"))

# ────────────────────── main ──────────────────────
def main():
    args = parse_args()
    set_seed(42)

    results={}
    for topic in args.preproc_types:
        path = os.path.join(args.base_fold_dir,topic)
        if not os.path.isdir(path):
            print(f"{topic} dir not found - skip")
            continue
        ts=TopicStacking(topic,path, n_folds=args.n_folds, meta_cv=args.meta_cv,
                         tune=args.tune, n_trials=args.n_trials, seed=42,
                         e_class=args.e_class, out_root=args.output_dir)
        ts.fit()
        results[topic]=ts.predict_test()
        ts.save(args.save_models)

    if {"binary","timeseries"}.issubset(set(args.preproc_types)):
        print("Running Two-Stage Ensemble")
        tse=TwoStageEnsemble(
            fold_bin=os.path.join(args.base_fold_dir,"binary"),
            fold_ts =os.path.join(args.base_fold_dir,"timeseries"),
            e_class=args.e_class, n_folds=args.n_folds, meta_cv=args.meta_cv,
            tune=args.tune,n_trials=args.n_trials,seed=42,out_dir=args.output_dir)
        tse.fit()
        results["two_stage"]=tse.predict_test()
        tse.save()

    print("\nPerformance Summary")
    print(f"{'Method':<15}{'Acc':>10}{'F1w':>12}")
    print("-"*37)
    for k,v in results.items():
        print(f"{k:<15}{v['accuracy']:>10.4f}{v['f1_weighted']:>12.4f}")

if __name__ == "__main__":
    main()