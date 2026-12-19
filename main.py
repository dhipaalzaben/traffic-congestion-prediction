import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

data = pd.read_csv("data/Metro_Interstate_Traffic_Volume.csv.gz")
print("\n=== Dataset Information ===")
print("Dataset Shape:", data.shape)
print("\nMissing Values:")
print(data.isnull().sum())
print("\nDuplicate Rows:", data.duplicated().sum())
print("\nTraffic Volume Statistics:")
print(data["traffic_volume"].describe())
data["holiday"] = data["holiday"].fillna("None")

data["date_time"] = pd.to_datetime(data["date_time"])
data = data.sort_values("date_time").reset_index(drop=True)
data["hour"] = data["date_time"].dt.hour
data["day_of_week"] = data["date_time"].dt.day_of_week

def make_congestion(vol):
    if vol < 2500:
        return "Low"
    elif vol < 5000:
        return "Medium"
    return "High"

data["congestion"] = data["traffic_volume"].apply(make_congestion)
print("\n=== Congestion Distribution ===")
print(data["congestion"].value_counts())
print("\nCongestion Percentages:")
print(data["congestion"].value_counts(normalize=True) * 100)
features = ["temp", "rain_1h", "snow_1h", "clouds_all", "hour", "day_of_week", "holiday", "weather_main"]
X = pd.get_dummies(data[features], drop_first=True)

# 1) Regression
y_reg = data["traffic_volume"]
split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y_reg.iloc[:split_index]
y_test = y_reg.iloc[split_index:]

reg = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
reg.fit(X_train, y_train)
reg_preds = reg.predict(X_test)

mse = mean_squared_error(y_test, reg_preds)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, reg_preds)

print("=== Regression ===")
print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2: {r2:.4f}")

# 2) Classification
y_clf = data["congestion"]
Xc_train = X.iloc[:split_index]
Xc_test = X.iloc[split_index:]

yc_train = y_clf.iloc[:split_index]
yc_test = y_clf.iloc[split_index:]

clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf.fit(Xc_train, yc_train)
print("\n=== Regression Feature Importance ===")

reg_importance = pd.Series(
    reg.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print(reg_importance.head(10))


print("\n=== Classification Feature Importance ===")

clf_importance = pd.Series(
    clf.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print(clf_importance.head(10))
yc_preds = clf.predict(Xc_test)
yc_probs = clf.predict_proba(Xc_test)

print("\n=== Classification ===")
print("Labels order:", list(clf.classes_))
print("Confusion Matrix:\n", confusion_matrix(yc_test, yc_preds, labels=clf.classes_))
print(f"Accuracy:  {accuracy_score(yc_test, yc_preds):.4f}")
print(f"Precision: {precision_score(yc_test, yc_preds, average='weighted'):.4f}")
print(f"Recall:    {recall_score(yc_test, yc_preds, average='weighted'):.4f}")
print(f"F1 Score:  {f1_score(yc_test, yc_preds, average='weighted'):.4f}")
print(f"ROC-AUC:   {roc_auc_score(yc_test, yc_probs, multi_class='ovr', average='weighted'):.4f}")
