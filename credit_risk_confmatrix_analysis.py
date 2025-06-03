import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_class_weight
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import xgboost as xgb
import lightgbm as lgb
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("./dataset/card_train.csv")
X = df.drop(columns=["Segment"])
y = df["Segment"]
y_binary = (y == "E").astype(int)

def preprocess(X, y_ref, is_train=True, encoders=None, imputer=None, scaler=None, selector=None):
    X = X.copy()
    drop_cols = ['ID', 'Unnamed: 0.1', 'Segment.1', 'Unnamed: 0', 'Segment']
    X.drop(columns=[col for col in drop_cols if col in X.columns], inplace=True, errors='ignore')

    if is_train:
        encoders = {col: LabelEncoder().fit(X[col].astype(str)) for col in X.select_dtypes('object')}
    for col, le in encoders.items():
        X[col] = le.transform(X[col].astype(str).where(X[col].isin(le.classes_), le.classes_[0]))

    if is_train:
        imputer = SimpleImputer(strategy="median").fit(X)
    X = pd.DataFrame(imputer.transform(X), columns=X.columns)

    X.replace([np.inf, -np.inf], 0, inplace=True)
    X.fillna(0, inplace=True)

    if is_train:
        scaler = StandardScaler().fit(X)
    X = scaler.transform(X)

    if is_train:
        selector = SelectKBest(f_classif, k=min(100, X.shape[1])).fit(X, y_ref)
    X = selector.transform(X)

    return X, encoders, imputer, scaler, selector

xgb_params = {
    'n_estimators': 285, 'max_depth': 8, 'learning_rate': 0.18405678131825243,
    'subsample': 0.8382222211510186, 'colsample_bytree': 0.7251844692130086,
    'reg_alpha': 0.7006303649547846, 'reg_lambda': 0.12512208092101154,
    'objective': 'binary:logistic', 'random_state': 42, 'n_jobs': -1
}
lgb_params = {
    'n_estimators': 414, 'max_depth': 7, 'learning_rate': 0.18871623896111128,
    'num_leaves': 30, 'feature_fraction': 0.8529234025698952,
    'bagging_fraction': 0.8861231094501665,
    'objective': 'binary', 'random_state': 42, 'n_jobs': -1, 'verbosity': -1
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# For final comparison
all_true = []
all_pred_now = []
all_pred_weighted = []

for fold, (train_val_idx, test_idx) in enumerate(skf.split(X, y_binary)):
    X_train_val, X_test = X.iloc[train_val_idx], X.iloc[test_idx]
    y_train_val, y_test = y_binary.iloc[train_val_idx], y_binary.iloc[test_idx]

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.1111, stratify=y_train_val, random_state=42
    )

    X_train_proc, enc, imp, scl, sel = preprocess(X_train, y_train, is_train=True)
    X_test_proc, _, _, _, _ = preprocess(X_test, y_train, is_train=False, encoders=enc, imputer=imp, scaler=scl, selector=sel)

    # Model 1: No class weight
    ensemble_now = VotingClassifier([
        ("xgb", xgb.XGBClassifier(**xgb_params)),
        ("lgb", lgb.LGBMClassifier(**lgb_params))
    ], voting="soft")
    ensemble_now.fit(X_train_proc, y_train)
    pred_now = ensemble_now.predict(X_test_proc)

    # Model 2: With class weight
    weights = compute_class_weight(class_weight='balanced', classes=np.array([0, 1]), y=y_train)
    scale_pos_weight = weights[1] / weights[0]
    ensemble_weighted = VotingClassifier([
        ("xgb", xgb.XGBClassifier(**xgb_params, scale_pos_weight=scale_pos_weight)),
        ("lgb", lgb.LGBMClassifier(**lgb_params, class_weight={0: weights[0], 1: weights[1]}))
    ], voting="soft")
    ensemble_weighted.fit(X_train_proc, y_train)
    pred_weighted = ensemble_weighted.predict(X_test_proc)

    # Accumulate for final comparison
    all_true.append(y_test)
    all_pred_now.append(pred_now)
    all_pred_weighted.append(pred_weighted)

# Aggregate all predictions
y_true_all = np.concatenate(all_true)
y_pred_now_all = np.concatenate(all_pred_now)
y_pred_weighted_all = np.concatenate(all_pred_weighted)

# Compute and save confusion matrices
cm_now = confusion_matrix(y_true_all, y_pred_now_all)
cm_weighted = confusion_matrix(y_true_all, y_pred_weighted_all)

disp1 = ConfusionMatrixDisplay(cm_now, display_labels=["Non-E", "E"])
disp1.plot()
plt.title("Final 5-Fold Prediction - No Class Weights")
plt.savefig("conf_matrix_noweight.png", dpi=300)
plt.close()

disp2 = ConfusionMatrixDisplay(cm_weighted, display_labels=["Non-E", "E"])
disp2.plot()
plt.title("Final 5-Fold Prediction - With Class Weights")
plt.savefig("conf_matrix_weighted.png", dpi=300)
plt.close()