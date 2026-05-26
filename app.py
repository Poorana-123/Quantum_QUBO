from flask import Flask, request, jsonify
from ai.fuzzy import fuzzy_decision
from ai.qubo import optimize
from ai.nn_model import predict_next

app = Flask(__name__)

@app.route("/")
def home():
    return "AI Load Balancer Running"

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.json
    loads = data.get("loads")

    if not loads:
        return jsonify({"error": "No load data provided"}), 400

    # Step 1: Prediction
    predicted = predict_next(loads)

    # Step 2: Fuzzy classification
    fuzzy = fuzzy_decision(predicted)

    # Step 3: Optimization
    best_server = optimize(predicted)

    return jsonify({
        "input_load": loads,
        "predicted_load": predicted,
        "fuzzy": fuzzy,
        "best_server": best_server + 1
    })

if __name__ == "__main__":
    app.run(debug=True)