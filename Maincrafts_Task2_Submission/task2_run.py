import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

print("="*58)
print(" AI & ML Task 2 - Feature Engineering & Model Comparison")
print(" Author : Kourike Gopinath")
print(" Company : Maincrafts Technology")
print("="*58)

data = fetch_california_housing(as_frame=True)
df = pd.concat([data.data, data.target.rename("HousePrice")], axis=1)

print("\nDataset shape:", df.shape)
print(df.head())

X = df.drop("HousePrice", axis=1)
y = df["HousePrice"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\nFeature scaling complete. Mean (post-scale, first feature):",
      round(X_scaled[:,0].mean(),4))

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42)
}

results = {}
predictions_store = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    predictions_store[name] = preds
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    results[name] = {"RMSE": round(rmse,4), "R2 Score": round(r2,4)}

results_df = pd.DataFrame(results).T
print("\n--- Model Performance Comparison ---")
print(results_df)

best_name = results_df["RMSE"].astype(float).idxmin()
print(f"\nBest performing model: {best_name}")
best_model = models[best_name]
y_pred_best = predictions_store[best_name]

plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred_best, alpha=0.3, color="#2980b9")
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title(f"Actual vs Predicted House Prices ({best_name})")
mn, mx = float(y_test.min()), float(y_test.max())
plt.plot([mn, mx], [mn, mx], color="red", linestyle="--", label="Perfect Prediction")
plt.legend()
plt.tight_layout()
plt.savefig("plot_actual_vs_predicted.png", dpi=120)
plt.close()
print("Saved plot_actual_vs_predicted.png")

fig, axes = plt.subplots(1, 2, figsize=(12,5))
axes[0].bar(results_df.index, results_df["RMSE"].astype(float),
            color=["#2980b9","#27ae60","#e67e22"])
axes[0].set_title("RMSE Comparison (lower is better)")
axes[0].set_ylabel("RMSE")
axes[0].tick_params(axis='x', rotation=15)
axes[1].bar(results_df.index, results_df["R2 Score"].astype(float),
            color=["#2980b9","#27ae60","#e67e22"])
axes[1].set_title("R2 Score Comparison (higher is better)")
axes[1].set_ylabel("R2 Score")
axes[1].tick_params(axis='x', rotation=15)
plt.tight_layout()
plt.savefig("plot_model_comparison.png", dpi=120)
plt.close()
print("Saved plot_model_comparison.png")

dt_model = models["Decision Tree"]
importances = pd.Series(dt_model.feature_importances_,
                         index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(7,5))
importances.plot(kind="bar", color="#8e44ad")
plt.title("Decision Tree - Feature Importance")
plt.ylabel("Importance")
plt.tight_layout()
plt.savefig("plot_feature_importance.png", dpi=120)
plt.close()
print("Saved plot_feature_importance.png")
print("\nFeature importances:\n", importances.round(4))

joblib.dump(best_model, "best_model.joblib")
joblib.dump(scaler, "scaler.joblib")
print(f"\nSaved best model -> best_model.joblib ({best_name})")

results_df.to_csv("model_comparison_results.csv")
print("\nSaved model_comparison_results.csv")

print("\n" + "="*58)
print("TASK 2 COMPLETE")
print("="*58)
