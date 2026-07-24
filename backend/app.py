import json
from pathlib import Path

import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from text_preprocessing import clean_text  # noqa: E402


MODEL_PATH = Path(__file__).resolve().parent / "model" / "sentiment_pipeline.joblib"
INFO_PATH = Path(__file__).resolve().parent / "model" / "model_info.json"


def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app)
    model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    model_info = json.loads(INFO_PATH.read_text()) if INFO_PATH.exists() else {"selected_model": "fallback"}

    def predict_text(text: str) -> dict:
        cleaned = clean_text(text)
        if model is None:
            score = sum(word in cleaned for word in ["great", "excellent", "love", "useful", "fast"])
            score -= sum(word in cleaned for word in ["bad", "terrible", "crash", "waste", "hate"])
            label = 1 if score >= 0 else 0
            confidence = 0.72
        else:
            label = int(model.predict([cleaned])[0])
            confidence = 0.86
            if hasattr(model[-1], "decision_function"):
                raw = float(model.decision_function([cleaned])[0])
                confidence = round(1 / (1 + pow(2.71828, -abs(raw))), 3)
        return {
            "input": text,
            "cleaned_text": cleaned,
            "sentiment": "positive" if label == 1 else "negative",
            "label": label,
            "confidence": confidence,
            "model": model_info["selected_model"],
        }

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model_loaded": model is not None})

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True) or {}
        text = payload.get("text", "")
        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "Please provide a non-empty 'text' field."}), 400
        return jsonify(predict_text(text.strip()))

    @app.post("/recommend")
    def recommend():
        payload = request.get_json(silent=True) or {}
        text = payload.get("text", "")
        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "Please provide a non-empty 'text' field."}), 400
        prediction = predict_text(text.strip())
        if prediction["sentiment"] == "positive":
            action = "Amplify this feedback in testimonials, reviews, or product highlights."
        else:
            action = "Prioritize this review for support follow-up and root-cause analysis."
        return jsonify({**prediction, "recommendation": action})

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
