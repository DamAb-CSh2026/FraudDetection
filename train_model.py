
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.metrics import f1_score, fbeta_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    fbeta_score
)

data = pd.read_csv("data/transactions.csv")

X = data.drop("is_fraud", axis=1)
y = data["is_fraud"]

# Разделение на обучение, проверку и тестирование
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

# Создание модели
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=2,
    random_state=42,
    class_weight={0: 1, 1: 3}
)

# Обучение
model.fit(X_train, y_train)

# Подбор порога на проверочной выборке
val_probabilities = model.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.05, 0.71, 0.01)

best_threshold = 0
best_score = 0

for threshold in thresholds:
    predictions = (val_probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_val, predictions)
    f1 = f1_score(y_val, predictions, zero_division=0)

    score = 0.5 * accuracy + 0.5 * f1

    if score > best_score:
        best_score = score
        best_threshold = threshold

# Проверка на тестовой выборке
test_probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("Модель успешно обучена!")

print("\nРазмер выборок:")
print("Обучение:", len(X_train))
print("Проверка:", len(X_val))
print("Тестирование:", len(X_test))

print("\nВыбранный порог:", round(best_threshold, 2))

print("\nТочность модели:")
print(round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nОтчет о классификации:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nМатрица ошибок:")
print(confusion_matrix(y_test, predictions))

print("\nДополнительные показатели:")
print("Precision:", round(
    precision_score(y_test, predictions, zero_division=0), 3
))
print("Recall:", round(
    recall_score(y_test, predictions, zero_division=0), 3
))

# Сохранение модели и порога
os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "threshold": best_threshold,
        "features": list(X.columns)
    },
    "models/fraud_model.pkl"
)

print("\nМодель и порог сохранены!")

print("\nВажность признаков:")

for name, importance in zip(
    X.columns,
    model.feature_importances_
):
    print(name, ":", round(importance, 4))
