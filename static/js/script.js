
const form = document.getElementById("transactionForm");
const result = document.getElementById("result");
const button = document.getElementById("analyzeButton");

form.addEventListener("submit", async function(event) {
    event.preventDefault();

    const data = {
        amount: Number(document.getElementById("amount").value),
        hour: Number(document.getElementById("hour").value),
        transactions_count: Number(document.getElementById("transactions_count").value),
        avg_amount: Number(document.getElementById("avg_amount").value),
        is_international: Number(document.getElementById("is_international").checked),
        is_new_device: Number(document.getElementById("is_new_device").checked),
        distance: Number(document.getElementById("distance").value)
    };

    button.disabled = true;
    button.textContent = "Анализ...";
    
    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        });

        const answer = await response.json();

        if (!response.ok) {
            throw new Error(answer.error || "Ошибка сервера");
        }

        const isFraud = answer.prediction === 1;

        result.innerHTML = `
            <div class="result-class ${isFraud ? 'fraud' : 'safe'}">
                ${isFraud ? 'Класс 1 — Мошенничество' : 'Класс 0 — Обычная транзакция'}
            </div>

            <div class="result-info">
                Вероятность мошенничества: <strong>${answer.probability}%</strong>
                <br>
                Порог классификации: ${answer.threshold}
            </div>
        `;

    } catch (error) {
        result.textContent = error.message;
    } finally {
        button.disabled = false;
        button.textContent = "Проверить транзакцию";
    }
});
