import os, json
import numpy as np

try:
    from flask import Flask, request, jsonify
    from flask_cors import CORS
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "flask", "flask-cors", "-q"])
    from flask import Flask, request, jsonify
    from flask_cors import CORS

import joblib

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(SCRIPT_DIR, "model.pkl")
SCALER_PATH = os.path.join(SCRIPT_DIR, "scaler.pkl")

app    = Flask(__name__)
CORS(app)

model  = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

FEATURE_COLS = ["Time", "V1","V2","V3","V4","V5","V6","V7","V8","V9","V10",
                "V11","V12","V13","V14","V15","V16","V17","V18","V19","V20",
                "V21","V22","V23","V24","V25","V26","V27","V28","Amount"]

@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return "", 200
    data = request.get_json(force=True)

    amount = float(data.get("Amount", 0))
    time_s = float(data.get("Time", 0))

    row = np.zeros((1, len(FEATURE_COLS)))
    col_map = {c: i for i, c in enumerate(FEATURE_COLS)}
    row[0, col_map["Amount"]] = amount
    row[0, col_map["Time"]]   = time_s
    for i in range(1, 29):
        key = f"V{i}"
        row[0, col_map[key]] = float(data.get(key, 0))

    # Scale Amount and Time (columns 0=Time, last=Amount in FEATURE_COLS)
    # The scaler was fit on [Amount, Time] order
    row[0, col_map["Amount"]], row[0, col_map["Time"]] = \
        scaler.transform([[amount, time_s]])[0]

    xgb_proba  = float(model.predict_proba(row)[0, 1])
    # DBSCAN not available at serve-time; use XGBoost score only (DBSCAN=0)
    risk_score = round(xgb_proba, 4)
    decision   = "FRAUDE" if risk_score >= 0.5 else "LEGÍTIMA"

    if risk_score < 0.3:
        zone = "BAJO"
    elif risk_score < 0.5:
        zone = "MEDIO"
    elif risk_score < 0.7:
        zone = "ALTO"
    else:
        zone = "FRAUDE CLARO"

    return jsonify({
        "xgb_score" : xgb_proba,
        "risk_score": risk_score,
        "decision"  : decision,
        "zone"      : zone,
        "risk_zone" : zone
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    print("="*50)
    print("Servidor de Predicción de Fraude")
    print(f"Modelo cargado  : {MODEL_PATH}")
    print(f"Scaler cargado  : {SCALER_PATH}")
    print("Endpoint: POST http://localhost:5000/predict")
    print("="*50)
    app.run(host="0.0.0.0", port=5000, debug=False)
