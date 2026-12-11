
from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Загрузка обученной модели
model_data = joblib.load("models/fraud_model.pkl")

model = model_data["model"]
threshold = model_data["threshold"]
features = model_data["features"]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        if not data:
            return jsonify({
                "error": "Данные не получены"
            }), 400

        # Получение характеристик транзакции
        transaction = {}

        for feature in features:
            value = float(data[feature])

            if not pd.notna(value):
                raise ValueError("Некорректное значение")

            transaction[feature] = value

        # Проверка бинарных признаков
        for feature in ["is_international", "is_new_device"]:
            if transaction[feature] not in [0, 1]:
                raise ValueError("Бинарные признаки должны быть 0 или 1")

        # Создание таблицы для модели
        df = pd.DataFrame([transaction], columns=features)

        # Получение вероятности
        probabilities = model.predict_proba(df)[0]

        probability = float(probabilities[1])

        # Определение класса
        prediction = int(probability >= threshold)

        return jsonify({
            "prediction": prediction,
            "probability": round(probability * 100, 2),
            "threshold": round(threshold, 2)
        })

    except (ValueError, TypeError, KeyError):
        return jsonify({
            "error": "Проверьте правильность введённых данных"
        }), 400


if __name__ == "__main__":
    app.run(debug=True)
