import os
import argparse
import numpy as np
import joblib
from sklearn.model_selection import StratifiedKFold
from CardClassification.data import Dataset, AugmentedDataset
from CardClassification.train.base_train import BaseTrain
from CardClassification.train import Trainer
from CardClassification.utils import compute_class_weight_dict, set_seed
from CardClassification.train.hyperopt import tune_model


def parse_args():
    parser = argparse.ArgumentParser(description='Card Classification Training')

    # 모드 선택
    parser.add_argument('--tune', action='store_true',
                        help='Enable hyperparameter tuning')
    parser.add_argument('--use_augmented', action='store_true', default=True,
                        help='Use augmented data from fold_datasets')

    # 데이터 경로
    parser.add_argument('--csv_path', type=str,
                        default="CardClassification/dataset/final_train.csv",
                        help='Path to original CSV file')
    parser.add_argument('--fold_dir', type=str,
                        default="./CardClassification/fold_datasets",
                        help='Path to augmented fold datasets')

    # 학습 설정
    parser.add_argument('--kfold', action='store_true', default=True,
                        help='Use K-fold cross validation')
    parser.add_argument('--n_splits', type=int, default=10,
                        help='Number of folds for cross validation')
    parser.add_argument('--n_trials', type=int, default=20,
                        help='Number of trials for hyperparameter tuning')

    return parser.parse_args()


def get_default_params(n_classes):
    """기본 하이퍼파라미터 설정"""
    xgb_params = {
        'n_estimators': 150,
        'max_depth': 5,
        'learning_rate': 0.07,
        'objective': "multi:softprob",
        'num_class': n_classes,
        'eval_metric': "mlogloss",
        'use_label_encoder': False
    }

    lgbm_params = {
        'n_estimators': 150,
        'max_depth': -1,
        'learning_rate': 0.07
    }

    cat_params = {
        'iterations': 150,
        'depth': 6,
        'learning_rate': 0.07,
        'loss_function': "MultiClass",
        'verbose': False
    }

    return xgb_params, lgbm_params, cat_params


def main():
    args = parse_args()
    set_seed(42)

    print("🚀 Card Classification Training")
    print(f"📊 Use Augmented Data: {args.use_augmented}")
    print(f"🎯 Hyperparameter Tuning: {args.tune}")
    print(f"🔄 K-Fold CV: {args.kfold}")

    # 데이터셋 로드
    if args.use_augmented:
        print(f"📁 Loading augmented data from: {args.fold_dir}")
        ds = AugmentedDataset(fold_dir=args.fold_dir)
    else:
        if args.kfold and os.path.exists(args.fold_dir):
            print(f"📁 Loading existing fold data from: {args.fold_dir}")
            ds = Dataset(csv_path=args.csv_path, target_column="Segment",
                         use_existing_split=True, fold_dir=args.fold_dir, fold_num=1)
        else:
            print(f"📁 Loading and splitting original data from: {args.csv_path}")
            ds = Dataset(csv_path=args.csv_path, target_column="Segment")

    def build_params(y, tune_mode=False, X_train=None):
        """클래스 가중치 및 파라미터 생성"""
        cw = compute_class_weight_dict(y)
        sample_weight = np.array([cw[y_] for y_ in y])
        cat_weights = [cw.get(i, 1.0) for i in sorted(cw)]

        n_classes = len(cw)

        if tune_mode and X_train is not None:
            print("🎯 하이퍼파라미터 튜닝 중...")
            xgb_params = tune_model(X_train, y, model_type="xgb", n_trials=args.n_trials)
            lgbm_params = tune_model(X_train, y, model_type="lgbm", n_trials=args.n_trials)
            cat_params = tune_model(X_train, y, model_type="cat", n_trials=args.n_trials)

            # XGBoost 필수 파라미터 추가
            xgb_params.update({
                'objective': "multi:softprob",
                'num_class': n_classes,
                'eval_metric': "mlogloss",
                'use_label_encoder': False
            })

            # CatBoost 필수 파라미터 추가
            cat_params.update({
                'loss_function': "MultiClass",
                'verbose': False
            })
        else:
            print("📦 기본 하이퍼파라미터 사용")
            xgb_params, lgbm_params, cat_params = get_default_params(n_classes)

        cat_params["class_weights"] = cat_weights

        return cw, sample_weight, cat_weights, xgb_params, lgbm_params, cat_params

    if args.kfold:
        print(f"\n🔄 {args.n_splits}-Fold Cross Validation Mode")

        if args.use_augmented:
            # 증강된 데이터 사용시 폴드별 학습
            fold_results = []

            for fold in range(1, args.n_splits + 1):
                print(f"\n📦 Fold {fold}/{args.n_splits}")

                # 폴드 데이터 로드
                fold_data = ds.load_fold_data(fold)
                X_train = fold_data['X_train_aug']
                y_train = fold_data['y_train_aug']
                X_val = fold_data['X_val']
                y_val = fold_data['y_val']

                print(f"Train: {X_train.shape}, Val: {X_val.shape}")

                # 파라미터 생성
                cw, sample_weight, cat_weights, xgb_params, lgbm_params, cat_params = build_params(
                    y_train, tune_mode=args.tune, X_train=X_train
                )

                # 모델 학습
                base = BaseTrain(xgb_params, lgbm_params, cat_params)

                print("🔸 XGBoost Training...")
                base.train_xgb(X_train, y_train, sample_weight)
                xgb_metrics = Trainer(base.xgb_model).evaluate(X_val, y_val)

                print("🔸 LightGBM Training...")
                base.train_lgbm(X_train, y_train, sample_weight)
                lgbm_metrics = Trainer(base.lgbm_model).evaluate(X_val, y_val)

                print("🔸 CatBoost Training...")
                base.train_cat(X_train, y_train, sample_weight)
                cat_metrics = Trainer(base.cat_model).evaluate(X_val, y_val)

                # 결과 저장
                fold_results.append({
                    'fold': fold,
                    'xgb_f1': xgb_metrics['f1_score'],
                    'lgbm_f1': lgbm_metrics['f1_score'],
                    'cat_f1': cat_metrics['f1_score']
                })

                # 모델 저장
                base.save_models("./outputs", fold_idx=fold)

            # 전체 결과 요약
            print("\n" + "=" * 60)
            print("📊 K-FOLD RESULTS SUMMARY")
            print("=" * 60)

            xgb_scores = [r['xgb_f1'] for r in fold_results]
            lgbm_scores = [r['lgbm_f1'] for r in fold_results]
            cat_scores = [r['cat_f1'] for r in fold_results]

            print(f"XGBoost  - Mean: {np.mean(xgb_scores):.4f} ± {np.std(xgb_scores):.4f}")
            print(f"LightGBM - Mean: {np.mean(lgbm_scores):.4f} ± {np.std(lgbm_scores):.4f}")
            print(f"CatBoost - Mean: {np.mean(cat_scores):.4f} ± {np.std(cat_scores):.4f}")

        else:
            # 원본 데이터 사용시 기존 방식
            skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=42)
            for fold, (train_idx, val_idx) in enumerate(skf.split(ds.X, ds.y), 1):
                print(f"\n📦 Fold {fold}/{args.n_splits}")

                X_train, X_val = ds.X[train_idx], ds.X[val_idx]
                y_train, y_val = ds.y[train_idx], ds.y[val_idx]

                cw, sample_weight, cat_weights, xgb_params, lgbm_params, cat_params = build_params(
                    y_train, tune_mode=args.tune, X_train=X_train
                )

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

        if args.use_augmented:
            print("❌ Single split mode는 원본 데이터만 지원합니다.")
            return

        cw, sample_weight, cat_weights, xgb_params, lgbm_params, cat_params = build_params(
            ds.y_train, tune_mode=args.tune, X_train=ds.X_train
        )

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
    main()