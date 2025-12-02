import pandas as pd
import duckdb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss
from lightgbm import LGBMClassifier

# DuckDB → Pandas 로딩
df = con.execute("SELECT * FROM avazu").df()

# 타겟
y = df['click']

# 사용할 피처(고카디널리티 해시형 특성 제외)
features = ['banner_pos', 'device_type', 'device_conn_type', 'C14', 'C17', 'C18', 'C19', 'C20', 'C21']
X = df[features]

# train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 모델 학습
model = LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    objective='binary',
    random_state=42
)
model.fit(X_train, y_train)

# 예측
y_pred_prob = model.predict_proba(X_test)[:, 1]

# 평가 지표
auc = roc_auc_score(y_test, y_pred_prob)
logloss = log_loss(y_test, y_pred_prob)

print("AUC:", auc)
print("LogLoss:", logloss)
