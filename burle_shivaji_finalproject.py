
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    brier_score_loss,
    accuracy_score
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense


h_data = pd.read_csv("Dataset/plant_disease_dataset.csv")
h_data.head()

print("The rows and columns are", h_data.shape)

# Missing values
print("\nMissing values per column are ")
print(h_data.isnull().sum())

# Data typees
print(h_data.dtypes)

# Info
print(h_data.info())

# Summary statistics
print(h_data.describe())

# Target distribution
print(h_data["disease_present"].value_counts())



h_data.hist(figsize=(10, 8))
plt.tight_layout()
plt.show()



# Declaring x & y
X = h_data.drop(columns=["disease_present"])
y = h_data["disease_present"]

# Display the shapes
print("X shape", X.shape)
print("y shape", y.shape)



# Split the data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(" X_train shape is", X_train.shape)
print("y_train shape is", y_train.shape)
print("X_test shape is", X_test.shape)
print("y_test shape is", y_test.shape)

# Standardize the features (fit on training data only)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("X_train_scaled shape is", X_train_scaled.shape)
print("X_test_scaled shape is", X_test_scaled.shape)

# Look at first 5 rows of training data
print(X_train.head())

print(y_train.head())



def calculate_metrics(y_true, y_pred, y_prob):
    # Confusion matrix with labels [1, 0] so that the first row/column is the positive class
    cm = confusion_matrix(y_true, y_pred, labels=[1, 0])
    tp = cm[0, 0]
    fn = cm[0, 1]
    fp = cm[1, 0]
    tn = cm[1, 1]

    p = tp + fn
    n = tn + fp

    def safe_div(a, b):
        if b == 0:
            return 0.0
        else:
            return a / b

    tpr = safe_div(tp, p)   
    tnr = safe_div(tn, n)   
    fpr = safe_div(fp, n)
    fnr = safe_div(fn, p)

    precision = safe_div(tp, tp + fp)
    recall = tpr
    f1 = safe_div(2 * tp, 2 * tp + fp + fn)

    accuracy = safe_div(tp + tn, tp + tn + fp + fn)
    error_rate = 1.0 - accuracy
    bacc = 0.5 * (tpr + tnr)

    # TSS
    tss = tpr - fpr

    # HSS
    denom_hss = (p * (fn + tn) + n * (tp + fp))
    hss = safe_div(2 * (tp * tn - fp * fn), denom_hss)

    # BSS
    brier = brier_score_loss(y_true, y_prob)
    event_rate = np.mean(y_true)
    ref_prob = np.full_like(y_prob, fill_value=event_rate, dtype=float)
    brier_ref = brier_score_loss(y_true, ref_prob)
    bss = 0.0
    if brier_ref > 0:
        bss = 1.0 - (brier / brier_ref)

    # ROC AUC
    auc = roc_auc_score(y_true, y_prob)

    # sklearn(accuracy)  
    acc_pkg = accuracy_score(y_true, y_pred)

    metrics_dict = {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "P": p,
        "N": n,
        "TPR": tpr,
        "TNR": tnr,
        "FPR": fpr,
        "FNR": fnr,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Accuracy": accuracy,
        "Error_rate": error_rate,
        "BACC": bacc,
        "TSS": tss,
        "HSS": hss,
        "Brier_score": brier,
        "BSS": bss,
        "AUC": auc,
        "Acc_by_package": acc_pkg
    }

    return metrics_dict

metric_order = [
    "TP", "TN", "FP", "FN", "P", "N",
    "TPR", "TNR", "FPR", "FNR",
    "Precision", "Recall", "F1",
    "Accuracy", "Error_rate", "BACC",
    "TSS", "HSS",
    "Brier_score", "BSS", "AUC",
    "Acc_by_package"
]


# 10-fold for Random Forest, Decision Tree, and LSTM

X_train_array = np.asarray(X_train_scaled, dtype=float)
y_train_array = np.asarray(y_train, dtype=int)

n_features = X_train_array.shape[1]

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

ranforest_fold_results = []
dectree_fold_results = []
lstmm_fold_results = []

fold_names = []

for fold_index, (train_index, val_index) in enumerate(skf.split(X_train_array, y_train_array), start=1):
    print("Fold-", fold_index)

    X_tr = X_train_array[train_index]
    X_val = X_train_array[val_index]
    y_tr = y_train_array[train_index]
    y_val = y_train_array[val_index]

    #RF
    ranforest_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    ranforest_model.fit(X_tr, y_tr)
    ranforest_prob = ranforest_model.predict_proba(X_val)[:, 1]
    ranforest_pred = (ranforest_prob >= 0.5).astype(int)
    ranforest_metrics = calculate_metrics(y_val, ranforest_pred, ranforest_prob)
    ranforest_fold_results.append(ranforest_metrics)

    #DT
    dectree_model = DecisionTreeClassifier(
        random_state=42
    )
    dectree_model.fit(X_tr, y_tr)
    dectree_prob = dectree_model.predict_proba(X_val)[:, 1]
    dectree_pred = (dectree_prob >= 0.5).astype(int)
    dectree_metrics = calculate_metrics(y_val, dectree_pred, dectree_prob)
    dectree_fold_results.append(dectree_metrics)

    #LSTM
    X_tr_lstmm = X_tr.reshape(-1, n_features, 1)
    X_val_lstmm = X_val.reshape(-1, n_features, 1)

    lstmm_model = Sequential()
    lstmm_model.add(LSTM(32, input_shape=(n_features, 1)))
    lstmm_model.add(Dense(1, activation="sigmoid"))
    lstmm_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    lstmm_model.fit(
        X_tr_lstmm,
        y_tr,
        epochs=20,
        batch_size=32,
        verbose=0
    )

    lstmm_prob = lstmm_model.predict(X_val_lstmm, verbose=0).ravel()
    lstmm_pred = (lstmm_prob >= 0.5).astype(int)
    lstmm_metrics = calculate_metrics(y_val, lstmm_pred, lstmm_prob)
    lstmm_fold_results.append(lstmm_metrics)

    
    fold_df = pd.DataFrame(
        [
            [ranforest_metrics[m] for m in metric_order],
            [dectree_metrics[m] for m in metric_order],
            [lstmm_metrics[m] for m in metric_order]
        ],
        columns=metric_order,
        index=["RandomForest", "DecisionTree", "LSTM"]
    )

    print("\nMetrics for fold", fold_index)
    print(fold_df.round(3).T)
    print()

    fold_names.append(f"fold_{fold_index}")

# Converting list of dicts into DataFrames
ranforest_metrics_df = pd.DataFrame(ranforest_fold_results, index=fold_names)
dectree_metrics_df = pd.DataFrame(dectree_fold_results, index=fold_names)
lstmm_metrics_df = pd.DataFrame(lstmm_fold_results, index=fold_names)

print("Cross-validation completed.")

# All folds

colums_show = [
    "TP", "TN", "FP", "FN", "P", "N",
    "TPR", "TNR", "FPR", "FNR",
    "Precision", "Recall", "F1", "Accuracy", "Error_rate",
    "BACC", "TSS", "HSS",
    "AUC", "Brier_score", "BSS"
]

ress_by_model = {
    "Random Forest": ranforest_fold_results,
    "Decision Tree": dectree_fold_results,
    "LSTM": lstmm_fold_results
}

for model_name, fold_metrics in ress_by_model.items():
    df_model = pd.DataFrame(fold_metrics)[colums_show].copy()
    df_model.index = fold_names
    df_model = df_model.rename(columns={"Brier_score": "BS"})
    print(f"\nAll {model_name} folds metrics:\n")
    print(df_model.T.round(3))
    print("\n")



# Average metrics across all folds


ranforest_avg = ranforest_metrics_df.mean()
dectree_avg = dectree_metrics_df.mean()
lstmm_avg = lstmm_metrics_df.mean()

avg_results_df = pd.DataFrame(
    {
        "RandomForest": ranforest_avg,
        "DecisionTree": dectree_avg,
        "LSTM": lstmm_avg
    },
    index=metric_order
)

print("Average metrics across 10 folds")
print(avg_results_df.round(3))


# Final models on test set and ROC / AUC curves


X_train_array = np.asarray(X_train_scaled, dtype=float)
y_train_array = np.asarray(y_train, dtype=int)
X_test_array = np.asarray(X_test_scaled, dtype=float)
y_test_array = np.asarray(y_test, dtype=int)

n_features = X_train_array.shape[1]

#RF
ranforest_final = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
ranforest_final.fit(X_train_array, y_train_array)
ranforest_test_prob = ranforest_final.predict_proba(X_test_array)[:, 1]
fpr_rf, tpr_rf, _ = roc_curve(y_test_array, ranforest_test_prob)
auc_rf = roc_auc_score(y_test_array, ranforest_test_prob)

#DT
dectree_final = DecisionTreeClassifier(
    random_state=42
)
dectree_final.fit(X_train_array, y_train_array)
dectree_test_prob = dectree_final.predict_proba(X_test_array)[:, 1]
fpr_dectree, tpr_dectree, _ = roc_curve(y_test_array, dectree_test_prob)
auc_dectree = roc_auc_score(y_test_array, dectree_test_prob)

#LSTM
X_train_lstmm = X_train_array.reshape(-1, n_features, 1)
X_test_lstmm = X_test_array.reshape(-1, n_features, 1)

lstmm_final = Sequential()
lstmm_final.add(LSTM(32, input_shape=(n_features, 1)))
lstmm_final.add(Dense(1, activation="sigmoid"))
lstmm_final.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

lstmm_final.fit(
    X_train_lstmm,
    y_train_array,
    epochs=20,
    batch_size=32,
    verbose=0
)

lstmm_test_prob = lstmm_final.predict(X_test_lstmm, verbose=0).ravel()
fpr_lstmm, tpr_lstmm, _ = roc_curve(y_test_array, lstmm_test_prob)
auc_lstmm = roc_auc_score(y_test_array, lstmm_test_prob)

# Now Ploting ROC curves
plt.figure(figsize=(8, 8))
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {auc_rf:.3f})")
plt.plot(fpr_dectree, tpr_dectree, label=f"Decision Tree (AUC = {auc_dectree:.3f})")
plt.plot(fpr_lstmm, tpr_lstmm, label=f"LSTM (AUC = {auc_lstmm:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves on Test Set")
plt.legend(loc="lower right")
plt.grid(True)
plt.show()

