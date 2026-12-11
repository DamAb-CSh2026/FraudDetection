import pandas as pd
import numpy as np
import os

np.random.seed(42)

count = 800

amount = np.random.lognormal(9, 1, count)
amount = np.round(amount, 2)

hour = np.random.randint(0, 24, count)

transactions_count = np.random.poisson(3, count)

avg_amount = np.random.lognormal(8.5, 0.8, count)
avg_amount = np.round(avg_amount, 2)

is_international = np.random.binomial(1, 0.2, count)

is_new_device = np.random.binomial(1, 0.25, count)

distance = np.random.exponential(100, count)
distance = np.round(distance, 2)

risk_score = (
    (amount > avg_amount * 3) * 1.2
    + ((hour >= 0) & (hour <= 5)) * 0.8
    + (transactions_count >= 8) * 1.0
    + is_international * 0.8
    + is_new_device * 1.2
    + (distance > 500) * 0.8
    + (amount > 200000) * 0.5
)

probability = 1 / (1 + np.exp(-(risk_score - 3.0)))

is_fraud = np.random.binomial(1, probability)

data = pd.DataFrame({
    "amount": amount,
    "hour": hour,
    "transactions_count": transactions_count,
    "avg_amount": avg_amount,
    "is_international": is_international,
    "is_new_device": is_new_device,
    "distance": distance,
    "is_fraud": is_fraud
})

os.makedirs("data", exist_ok=True)

data.to_csv("data/transactions.csv", index=False)

print("Датасет успешно создан!")
print("Количество записей:", len(data))

print("\nРаспределение классов:")
print(data["is_fraud"].value_counts())

print("\nПервые 5 записей:")
print(data.head())
