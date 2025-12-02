import os
import pandas as pd
import matplotlib.pyplot as plt
import duckdb
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import roc_auc_score, log_loss
from lightgbm import LGBMClassifier
import shap

DATA_PATH = os.path.join("data", "50krecords.csv")
df = pd.read_csv(DATA_PATH)

print(f"[INFO] Loaded Data: {df.shape}")

# 전체 CTR
overall_ctr = df["click"].mean()
print(f"[INFO] Overall CTR: {overall_ctr:.4f}")

# 시간대 컬럼 처리
if "hour_of_day" not in df.columns:
    df["hour_of_day"] = df["hour"].astype(str).str[-2:].astype(int)

# 시간대별 CTR
time_ctr = (
    df.groupby("hour_of_day")
    .agg(impressions=("click", "count"), clicks=("click", "sum"))
    .reset_index()
)
time_ctr["ctr"] = time_ctr["clicks"] / time_ctr["impressions"]

# 디바이스별 CTR
device_ctr = (
    df.groupby("device_type")
    .agg(impressions=("click", "count"), clicks=("click", "sum"))
    .reset_index()
)
device_ctr["ctr"] = device_ctr["clicks"] / device_ctr["impressions"]

# 시각화 저장 --------------------------------------------------------------------
# (1) Device CTR
plt.figure(figsize=(10, 5))
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.set_ylabel("CTR", color="tab:blue")
ax1.plot(device_ctr["device_type"].astype(str), device_ctr["ctr"], marker="o", color="tab:blue")
ax2 = ax1.twinx()
ax2.set_ylabel("Impressions", color="tab:gray")
ax2.bar(device_ctr["device_type"].astype(str), device_ctr["impressions"], alpha=0.3, color="tab:gray")
plt.title("Device Type: CTR & Impressions")
plt.tight_layout()
plt.savefig("device_ctr.png", dpi=150, bbox_inches="tight")
plt.close()

# (2) Hour CTR
plt.figure(figsize=(10, 5))
plt.plot(time_ctr["hour_of_day"], time_ctr["ctr"], marker="o")
plt.title("CTR by Hour of Day")
plt.xlabel("Hour")
plt.ylabel("CTR")
plt.grid(True)
plt.tight_layout()
plt.savefig("ctr_by_hour.png", dpi=150, bbox_inches="tight")
plt.close()

print("[INFO] Saved CTR analysis plots")


# 모델 학습 -----------------------------------------------------------------------
features = [
    "banner_pos", "device_type", "device_conn_type",
    "C14", "C17", "C18", "C19", "C20", "C21"
]
X = df[features]
y = df["click"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

base_model = LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    objective="binary",
    random_state=42,
)
base_model.fit(X_train, y_train)
y_pred_prob = base_model.predict_proba(X_test)[:, 1]

auc = roc_auc_score(y_test, y_pred_prob)
ll = log_loss(y_test, y_pred_prob)

print(f"[RESULT] Base AUC: {auc:.6f}")
print(f"[RESULT] Base LogLoss: {ll:.6f}")

#
# Feature Importance ------------------------------------------------------------
importances = pd.DataFrame({
    "feature": features,
    "importance": base_model.feature_importances_
}).sort_values(by="importance", ascending=False)

plt.figure(figsize=(8, 5))
plt.bar(importances["feature"], importances["importance"])
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

print("[INFO] Saved feature_importance.png")


# 하이퍼파라미터 튜닝 -------------------------------------------------------------
param_grid = {
    "num_leaves": [31, 63],
    "learning_rate": [0.05, 0.01],
    "n_estimators": [200, 300],
}

search = RandomizedSearchCV(
    LGBMClassifier(objective="binary", random_state=42),
    param_distributions=param_grid,
    n_iter=3,
    scoring="roc_auc",
    cv=3,
    n_jobs=-1,
)
search.fit(X_train, y_train)
best_model = search.best_estimator_

y_pred_prob_tuned = best_model.predict_proba(X_test)[:, 1]
auc_tuned = roc_auc_score(y_test, y_pred_prob_tuned)
ll_tuned = log_loss(y_test, y_pred_prob_tuned)

print(f"[RESULT] Tuned AUC: {auc_tuned:.6f}")
print(f"[RESULT] Tuned LogLoss: {ll_tuned:.6f}")
print("[INFO] Best Params:", search.best_params_)


# SHAP --------------------------------------------------------------------------
print("[INFO] SHAP calculating...")
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)
if isinstance(shap_values, list):
    shap_plot = shap_values[0]
else:
    shap_plot = shap_values

shap.summary_plot(shap_plot, X_test, show=False)
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()

print("[INFO] Saved shap_summary.png")
print("\n[INFO] Analysis completed successfully.")
