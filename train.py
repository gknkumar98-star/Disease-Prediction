import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# Breast Cancer dataset (UCI), using the 10 "mean" features
data = load_breast_cancer(as_frame=True)
X = data.data.iloc[:, :10]
y = data.target  # 0 = malignant, 1 = benign
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = XGBClassifier(eval_metric="logloss")
model.fit(X_train, y_train)
print(f"XGBoost accuracy: {model.score(X_test, y_test)*100:.2f}%")

joblib.dump((model, X.mean().to_dict()), "model.pkl")
