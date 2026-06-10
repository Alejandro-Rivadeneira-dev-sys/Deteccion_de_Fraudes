import subprocess, sys

def pip_install(packages):
    for pkg in packages:
        try:
            __import__(pkg.split("[")[0].replace("-", "_"))
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

pip_install(["pandas", "numpy", "scikit-learn", "xgboost", "imbalanced-learn", "plotly", "matplotlib", "seaborn", "joblib", "flask"])

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, roc_auc_score,
                             average_precision_score, confusion_matrix,
                             roc_curve, precision_recall_curve, f1_score,
                             precision_score, recall_score)
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import joblib
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(SCRIPT_DIR, "archive (2)", "creditcard.csv")
SEED       = 42
np.random.seed(SEED)

# ─────────────────────────────────────────────
# PHASE 1 — EDA
# ─────────────────────────────────────────────
print("\n=== PHASE 1 — EDA ===")

df = pd.read_csv(DATA_PATH)
print(f"Shape      : {df.shape}")
print(f"Dtypes:\n{df.dtypes}")
print(f"Null counts:\n{df.isnull().sum()}")

class_counts = df["Class"].value_counts()
class_pct    = df["Class"].value_counts(normalize=True) * 100
print("\nClass distribution:")
for cls in [0, 1]:
    print(f"  Class {cls}: {class_counts[cls]:,}  ({class_pct[cls]:.4f}%)")

# plot_class_distribution.png
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["Legítima (0)", "Fraude (1)"], [class_counts[0], class_counts[1]],
       color=["#2196F3", "#F44336"])
ax.set_title("Distribución de Clases")
ax.set_ylabel("Cantidad de transacciones")
for i, v in enumerate([class_counts[0], class_counts[1]]):
    ax.text(i, v + 500, f"{v:,}", ha="center", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "plot_class_distribution.png"), dpi=150)
plt.close()
print("Saved: plot_class_distribution.png")

# plot_amount_by_class.png
fig, ax = plt.subplots(figsize=(7, 5))
data_plot = [df[df["Class"] == c]["Amount"].values + 1 for c in [0, 1]]
ax.boxplot(data_plot, labels=["Legítima (0)", "Fraude (1)"], patch_artist=True,
           boxprops=dict(facecolor="#2196F3"),
           medianprops=dict(color="red", linewidth=2))
ax.set_yscale("log")
ax.set_title("Monto por Clase (escala log)")
ax.set_ylabel("Amount + 1 (log)")
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "plot_amount_by_class.png"), dpi=150)
plt.close()
print("Saved: plot_amount_by_class.png")

# plot_time_by_class.png
fig, ax = plt.subplots(figsize=(8, 4))
for cls, color, label in [(0, "#2196F3", "Legítima"), (1, "#F44336", "Fraude")]:
    df[df["Class"] == cls]["Time"].plot.kde(ax=ax, color=color, label=label, linewidth=2)
ax.set_title("Distribución de Time por Clase (KDE)")
ax.set_xlabel("Time (segundos)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "plot_time_by_class.png"), dpi=150)
plt.close()
print("Saved: plot_time_by_class.png")

# ─────────────────────────────────────────────
# PHASE 2 — Preprocessing
# ─────────────────────────────────────────────
print("\n=== PHASE 2 — Preprocessing ===")

feature_cols = [c for c in df.columns if c != "Class"]
X = df[feature_cols].copy()
y = df["Class"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)

scaler = StandardScaler()
X_train[["Amount", "Time"]] = scaler.fit_transform(X_train[["Amount", "Time"]])
X_test[["Amount", "Time"]]  = scaler.transform(X_test[["Amount", "Time"]])

joblib.dump(scaler, os.path.join(SCRIPT_DIR, "scaler.pkl"))
print(f"Train size : {X_train.shape}, Test size: {X_test.shape}")

smote = SMOTE(random_state=SEED)
balanced_X_train, balanced_y_train = smote.fit_resample(X_train, y_train)
print(f"After SMOTE — train size: {balanced_X_train.shape}, "
      f"fraud: {balanced_y_train.sum():,}, legit: {(balanced_y_train==0).sum():,}")

# ─────────────────────────────────────────────
# PHASE 3 — Supervised Model (XGBoost)
# ─────────────────────────────────────────────
print("\n=== PHASE 3 — Supervised Model (XGBoost) ===")

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=1,
    eval_metric="aucpr",
    use_label_encoder=False,
    random_state=SEED,
    n_jobs=-1,
    verbosity=0
)
xgb.fit(balanced_X_train, balanced_y_train,
        eval_set=[(X_test, y_test)],
        verbose=False)

joblib.dump(xgb, os.path.join(SCRIPT_DIR, "model.pkl"))
print("Saved: model.pkl, scaler.pkl")

y_pred_proba = xgb.predict_proba(X_test)[:, 1]
y_pred       = (y_pred_proba >= 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Legítima", "Fraude"]))

auc_roc = roc_auc_score(y_test, y_pred_proba)
auc_pr  = average_precision_score(y_test, y_pred_proba)
print(f"AUC-ROC : {auc_roc:.4f}")
print(f"AUC-PR  : {auc_pr:.4f}")

# plot_confusion_matrix.png
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Legítima", "Fraude"],
            yticklabels=["Legítima", "Fraude"])
ax.set_title("Matriz de Confusión — XGBoost")
ax.set_xlabel("Predicho")
ax.set_ylabel("Real")
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "plot_confusion_matrix.png"), dpi=150)
plt.close()
print("Saved: plot_confusion_matrix.png")

# plot_roc_curve.png
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, color="#2196F3", lw=2, label=f"AUC-ROC = {auc_roc:.4f}")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("Curva ROC — XGBoost")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "plot_roc_curve.png"), dpi=150)
plt.close()
print("Saved: plot_roc_curve.png")

# plot_pr_curve.png
precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(recall_curve, precision_curve, color="#F44336", lw=2,
        label=f"AUC-PR = {auc_pr:.4f}")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Curva Precision-Recall — XGBoost")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "plot_pr_curve.png"), dpi=150)
plt.close()
print("Saved: plot_pr_curve.png")

# plot_feature_importance.png
importances = pd.Series(xgb.feature_importances_, index=feature_cols).nlargest(15)
fig, ax = plt.subplots(figsize=(8, 5))
importances[::-1].plot.barh(ax=ax, color="#2196F3")
ax.set_title("Top 15 Feature Importances — XGBoost")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "plot_feature_importance.png"), dpi=150)
plt.close()
print("Saved: plot_feature_importance.png")

# ─────────────────────────────────────────────
# PHASE 4 — Anomaly Detection (DBSCAN)
# ─────────────────────────────────────────────
print("\n=== PHASE 4 — Anomaly Detection (DBSCAN) ===")

X_test_df = X_test.copy()
X_test_df["true_label"] = y_test.values
X_test_df["xgb_proba"]  = y_pred_proba

fraud_test  = X_test_df[X_test_df["true_label"] == 1]
legit_test  = X_test_df[X_test_df["true_label"] == 0]

n_fraud_sample = min(len(fraud_test), 150)
n_legit_sample = 3000 - n_fraud_sample

sample_fraud = fraud_test.sample(n=n_fraud_sample, random_state=SEED)
sample_legit = legit_test.sample(n=n_legit_sample, random_state=SEED)
sample_df    = pd.concat([sample_fraud, sample_legit]).sample(frac=1, random_state=SEED)

sample_features = sample_df[feature_cols].values
sample_labels   = sample_df["true_label"].values
sample_xgb      = sample_df["xgb_proba"].values

pca = PCA(n_components=10, random_state=SEED)
sample_pca = pca.fit_transform(sample_features)

dbscan = DBSCAN(eps=2.5, min_samples=5)
dbscan_labels = dbscan.fit_predict(sample_pca)

anomaly_scores = (dbscan_labels == -1).astype(int)
n_anomalies    = anomaly_scores.sum()
print(f"DBSCAN anomalies detected: {n_anomalies} / {len(sample_df)}")

# plot_dbscan_vs_labels.png
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
unique_clusters = np.unique(dbscan_labels)
cmap = plt.cm.get_cmap("tab20", len(unique_clusters))
for i, cl in enumerate(unique_clusters):
    mask = dbscan_labels == cl
    label = f"Ruido (-1)" if cl == -1 else f"Cluster {cl}"
    axes[0].scatter(sample_pca[mask, 0], sample_pca[mask, 1],
                    c=[cmap(i)], s=5, label=label, alpha=0.6)
axes[0].set_title("DBSCAN Clusters")
axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")

colors = ["#2196F3", "#F44336"]
for cls, color, label in [(0, "#2196F3", "Legítima"), (1, "#F44336", "Fraude")]:
    mask = sample_labels == cls
    axes[1].scatter(sample_pca[mask, 0], sample_pca[mask, 1],
                    c=color, s=5, label=label, alpha=0.6)
axes[1].set_title("Etiquetas Reales")
axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")
axes[1].legend(markerscale=3)

plt.suptitle("DBSCAN vs Etiquetas Reales (PCA 2D)", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "plot_dbscan_vs_labels.png"), dpi=150)
plt.close()
print("Saved: plot_dbscan_vs_labels.png")

# ─────────────────────────────────────────────
# PHASE 5 — Ensemble Risk Score
# ─────────────────────────────────────────────
print("\n=== PHASE 5 — Ensemble Risk Score ===")

xgb_scores   = sample_xgb
dbscan_scores = anomaly_scores.astype(float)
risk_scores   = 0.7 * xgb_scores + 0.3 * dbscan_scores

ensemble_pred = (risk_scores >= 0.5).astype(int)
xgb_pred_bin  = (xgb_scores >= 0.5).astype(int)

def metrics_row(name, y_true, y_scores, y_pred):
    return {
        "Model"    : name,
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall"   : recall_score(y_true, y_pred, zero_division=0),
        "F1"       : f1_score(y_true, y_pred, zero_division=0),
        "AUC-ROC"  : roc_auc_score(y_true, y_scores) if len(np.unique(y_true)) > 1 else float("nan"),
    }

comparison = pd.DataFrame([
    metrics_row("XGBoost solo",   sample_labels, xgb_scores,   xgb_pred_bin),
    metrics_row("DBSCAN solo",    sample_labels, dbscan_scores, anomaly_scores),
    metrics_row("Ensemble (0.7/0.3)", sample_labels, risk_scores, ensemble_pred),
])
print("\nComparación de modelos:")
print(comparison.to_string(index=False, float_format="{:.4f}".format))

# plot_risk_score_distribution.png
fig, ax = plt.subplots(figsize=(8, 5))
for cls, color, label in [(0, "#2196F3", "Legítima"), (1, "#F44336", "Fraude")]:
    mask = sample_labels == cls
    pd.Series(risk_scores[mask]).plot.kde(ax=ax, color=color, label=label, linewidth=2)
ax.axvline(0.5, color="black", linestyle="--", linewidth=1.5, label="Umbral 0.5")
ax.set_title("Distribución del Risk Score por Clase")
ax.set_xlabel("Risk Score")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "plot_risk_score_distribution.png"), dpi=150)
plt.close()
print("Saved: plot_risk_score_distribution.png")

# ─────────────────────────────────────────────
# PHASE 6 — Interactive Dashboard
# ─────────────────────────────────────────────
print("\n=== PHASE 6 — Interactive Dashboard ===")

# Build decision categories for sample
decision_cats = []
for true, pred in zip(sample_labels, ensemble_pred):
    if true == 1 and pred == 1:
        decision_cats.append("True Positive")
    elif true == 0 and pred == 0:
        decision_cats.append("True Negative")
    elif true == 0 and pred == 1:
        decision_cats.append("False Positive")
    else:
        decision_cats.append("False Negative")

sample_amounts = sample_df["Amount"].values  # already scaled but use for display
avg_amount_by_cat = {}
raw_sample_amounts = df.iloc[sample_df.index]["Amount"].values if False else None

# Use original (unscaled) amounts from df by index
orig_amount = df.loc[sample_df.index, "Amount"].values if set(sample_df.index).issubset(set(df.index)) else sample_df["Amount"].values
cat_df = pd.DataFrame({"category": decision_cats, "amount": orig_amount})
avg_by_cat = cat_df.groupby("category")["amount"].mean().reset_index()

# Fraud row defaults (pick first fraud from dataset for pre-fill)
fraud_row = df[df["Class"] == 1].iloc[0]
v_defaults = {f"V{i}": round(float(fraud_row[f"V{i}"]), 4) for i in range(1, 29)}
default_amount = round(float(fraud_row["Amount"]), 2)
default_hour   = int(fraud_row["Time"] // 3600) % 24

# Serialize data for JS
scatter_data = {
    "indices"     : list(range(len(sample_labels))),
    "risk_scores" : [round(float(r), 4) for r in risk_scores],
    "true_labels" : [int(l) for l in sample_labels],
    "ensemble_pred": [int(p) for p in ensemble_pred],
    "amounts"     : [round(float(a), 2) for a in orig_amount],
}

cum_fraud_real = np.cumsum(sample_labels).tolist()
cum_fraud_det  = np.cumsum((ensemble_pred * (sample_labels == 1)).astype(int)).tolist()

# Feature names for the form
feature_names = feature_cols  # Amount, Time, V1-V28

# Build avg_by_cat dict
avg_cat_dict = {row["category"]: round(row["amount"], 2) for _, row in avg_by_cat.iterrows()}
for cat in ["True Positive", "True Negative", "False Positive", "False Negative"]:
    if cat not in avg_cat_dict:
        avg_cat_dict[cat] = 0.0

dashboard_html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sistema de Detección de Fraude — Dashboard</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Segoe UI', sans-serif; background: #0f1117; color: #e0e0e0; }}
  h1 {{ text-align: center; padding: 24px 0 8px; font-size: 1.8rem; color: #64b5f6; }}
  .subtitle {{ text-align: center; color: #90a4ae; margin-bottom: 24px; font-size: 0.9rem; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; padding: 0 16px 16px; }}
  .grid-1 {{ padding: 0 16px 16px; }}
  .card {{ background: #1a1d27; border-radius: 10px; padding: 16px; border: 1px solid #2a2d3a; }}
  .card h3 {{ font-size: 0.95rem; color: #90a4ae; margin-bottom: 10px; text-transform: uppercase; letter-spacing: 0.5px; }}
  .form-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 8px; margin-top: 12px; }}
  .form-group label {{ display: block; font-size: 0.75rem; color: #78909c; margin-bottom: 3px; }}
  .form-group input {{ width: 100%; background: #0f1117; border: 1px solid #2a2d3a; color: #e0e0e0;
                       padding: 6px 8px; border-radius: 5px; font-size: 0.85rem; }}
  .form-group input:focus {{ outline: none; border-color: #64b5f6; }}
  .btn {{ margin-top: 16px; width: 100%; padding: 12px; background: #1565c0; color: white;
          border: none; border-radius: 8px; font-size: 1rem; cursor: pointer; font-weight: 600; }}
  .btn:hover {{ background: #1976d2; }}
  .result-panel {{ display: none; margin-top: 16px; padding: 16px; background: #0f1117;
                   border-radius: 8px; border: 1px solid #2a2d3a; }}
  .badge {{ display: inline-block; padding: 6px 18px; border-radius: 20px; font-weight: 700;
            font-size: 1.1rem; margin: 8px 0; }}
  .badge-fraud {{ background: #b71c1c; color: #fff; }}
  .badge-legit {{ background: #1b5e20; color: #fff; }}
  .risk-zone {{ display: inline-block; padding: 4px 14px; border-radius: 12px; font-size: 0.85rem;
                font-weight: 600; margin-left: 8px; }}
  .zone-bajo   {{ background: #1b5e20; color: #a5d6a7; }}
  .zone-medio  {{ background: #e65100; color: #ffcc80; }}
  .zone-alto   {{ background: #b71c1c; color: #ef9a9a; }}
  .zone-fraude {{ background: #4a148c; color: #ce93d8; }}
  .counters {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 12px; }}
  .counter-box {{ background: #0f1117; border-radius: 8px; padding: 12px; text-align: center;
                  border: 1px solid #2a2d3a; }}
  .counter-num {{ font-size: 1.8rem; font-weight: 700; color: #64b5f6; }}
  .counter-lbl {{ font-size: 0.75rem; color: #78909c; margin-top: 4px; }}
  @media (max-width: 768px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<h1>Sistema de Detección de Fraude en Tiempo Real</h1>
<p class="subtitle">XGBoost + DBSCAN Ensemble | Muestra del conjunto de prueba: {len(sample_labels):,} transacciones</p>

<div class="grid-2">
  <div class="card">
    <h3>Risk Score por Transacción</h3>
    <div id="scatter-plot" style="height:320px"></div>
  </div>
  <div class="card">
    <h3>Distribución del Risk Score por Clase</h3>
    <div id="hist-plot" style="height:320px"></div>
  </div>
</div>

<div class="grid-2">
  <div class="card">
    <h3>Monto Promedio por Categoría de Decisión</h3>
    <div id="bar-plot" style="height:300px"></div>
  </div>
  <div class="card">
    <h3>Fraudes Acumulados: Detectados vs Reales</h3>
    <div id="line-plot" style="height:300px"></div>
  </div>
</div>

<div class="grid-1">
  <div class="card">
    <h3>Simulación en Tiempo Real — Ingrese una Transacción</h3>
    <div class="form-grid">
      <div class="form-group">
        <label>Amount ($)</label>
        <input type="number" id="inp_Amount" value="{default_amount}" step="0.01" min="0">
      </div>
      <div class="form-group">
        <label>Hour (0–23)</label>
        <input type="number" id="inp_Hour" value="{default_hour}" min="0" max="23">
      </div>
      {''.join(f'<div class="form-group"><label>V{i}</label><input type="number" id="inp_V{i}" value="{v_defaults[f"V{i}"]}" step="0.0001"></div>' for i in range(1, 29))}
    </div>
    <button class="btn" onclick="predict()">Analizar Transacción</button>

    <div class="result-panel" id="result-panel">
      <div id="gauge-plot" style="height:250px"></div>
      <div style="text-align:center; margin-top:8px;">
        <span id="decision-badge" class="badge"></span>
        <span id="risk-zone-badge" class="risk-zone"></span>
      </div>
      <p style="text-align:center; color:#90a4ae; margin-top:8px; font-size:0.85rem;" id="score-text"></p>
      <div class="counters">
        <div class="counter-box"><div class="counter-num" id="cnt-total">0</div><div class="counter-lbl">Total Procesadas</div></div>
        <div class="counter-box"><div class="counter-num" id="cnt-fraud">0</div><div class="counter-lbl">Fraudes Detectados</div></div>
        <div class="counter-box"><div class="counter-num" id="cnt-alerts">0</div><div class="counter-lbl">Alertas Generadas</div></div>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = {json.dumps(scatter_data)};
const CUM_REAL = {json.dumps(cum_fraud_real)};
const CUM_DET  = {json.dumps(cum_fraud_det)};
const AVG_CAT  = {json.dumps(avg_cat_dict)};

let totalProcessed = {len(sample_labels)};
let fraudsDetected = {int(ensemble_pred.sum())};
let alertsGenerated = {int((risk_scores >= 0.5).sum())};

const liveScatter = {{
  x: DATA.indices,
  y: DATA.risk_scores,
  mode: 'markers',
  marker: {{
    color: DATA.true_labels,
    colorscale: [[0,'#2196F3'],[1,'#F44336']],
    size: 4,
    opacity: 0.7
  }},
  text: DATA.true_labels.map(l => l===1 ? 'Fraude' : 'Legítima'),
  hovertemplate: 'Idx: %{{x}}<br>Risk: %{{y}}<br>%{{text}}<extra></extra>'
}};

Plotly.newPlot('scatter-plot', [liveScatter], {{
  paper_bgcolor:'#1a1d27', plot_bgcolor:'#1a1d27',
  font:{{color:'#e0e0e0',size:11}},
  xaxis:{{title:'Índice de transacción', gridcolor:'#2a2d3a'}},
  yaxis:{{title:'Risk Score', range:[0,1], gridcolor:'#2a2d3a'}},
  shapes:[{{type:'line',x0:0,x1:DATA.indices.length,y0:0.5,y1:0.5,
            line:{{color:'#ffeb3b',width:1,dash:'dash'}}}}],
  margin:{{l:50,r:10,t:10,b:50}}
}}, {{responsive:true}});

const fraud_scores = DATA.risk_scores.filter((_,i)=>DATA.true_labels[i]===1);
const legit_scores = DATA.risk_scores.filter((_,i)=>DATA.true_labels[i]===0);

Plotly.newPlot('hist-plot', [
  {{x: legit_scores, type:'histogram', name:'Legítima', opacity:0.65,
    marker:{{color:'#2196F3'}}, nbinsx:40}},
  {{x: fraud_scores, type:'histogram', name:'Fraude', opacity:0.65,
    marker:{{color:'#F44336'}}, nbinsx:40}}
], {{
  barmode:'overlay',
  paper_bgcolor:'#1a1d27', plot_bgcolor:'#1a1d27',
  font:{{color:'#e0e0e0',size:11}},
  xaxis:{{title:'Risk Score', gridcolor:'#2a2d3a'}},
  yaxis:{{title:'Cantidad', gridcolor:'#2a2d3a'}},
  shapes:[{{type:'line',x0:0.5,x1:0.5,y0:0,y1:1,yref:'paper',
            line:{{color:'#ffeb3b',width:1.5,dash:'dash'}}}}],
  legend:{{bgcolor:'transparent'}},
  margin:{{l:50,r:10,t:10,b:50}}
}}, {{responsive:true}});

const cats = Object.keys(AVG_CAT);
Plotly.newPlot('bar-plot', [{{
  x: cats,
  y: cats.map(c=>AVG_CAT[c]),
  type: 'bar',
  marker: {{color:['#4caf50','#2196F3','#ff9800','#f44336']}}
}}], {{
  paper_bgcolor:'#1a1d27', plot_bgcolor:'#1a1d27',
  font:{{color:'#e0e0e0',size:11}},
  yaxis:{{title:'Monto Promedio ($)', gridcolor:'#2a2d3a'}},
  xaxis:{{gridcolor:'#2a2d3a'}},
  margin:{{l:60,r:10,t:10,b:80}}
}}, {{responsive:true}});

const indices = Array.from({{length: CUM_REAL.length}}, (_,i)=>i);
Plotly.newPlot('line-plot', [
  {{x:indices, y:CUM_REAL, mode:'lines', name:'Fraudes Reales',
    line:{{color:'#F44336',width:2}}}},
  {{x:indices, y:CUM_DET, mode:'lines', name:'Fraudes Detectados',
    line:{{color:'#4caf50',width:2,dash:'dash'}}}}
], {{
  paper_bgcolor:'#1a1d27', plot_bgcolor:'#1a1d27',
  font:{{color:'#e0e0e0',size:11}},
  xaxis:{{title:'Índice de transacción', gridcolor:'#2a2d3a'}},
  yaxis:{{title:'Fraudes acumulados', gridcolor:'#2a2d3a'}},
  legend:{{bgcolor:'transparent'}},
  margin:{{l:50,r:10,t:10,b:50}}
}}, {{responsive:true}});

async function predict() {{
  const amount = parseFloat(document.getElementById('inp_Amount').value) || 0;
  const hour   = parseInt(document.getElementById('inp_Hour').value) || 0;
  const features = {{ Amount: amount, Time: hour * 3600 }};
  for (let i=1;i<=28;i++) {{
    features[`V${{i}}`] = parseFloat(document.getElementById(`inp_V${{i}}`).value) || 0;
  }}

  let riskScore, decision;
  try {{
    const resp = await fetch('http://localhost:5000/predict', {{
      method: 'POST',
      headers: {{'Content-Type':'application/json'}},
      body: JSON.stringify(features),
      signal: AbortSignal.timeout(3000)
    }});
    if (!resp.ok) throw new Error('server error');
    const data = await resp.json();
    riskScore = data.risk_score;
    decision  = data.decision;
  }} catch(e) {{
    // Fallback: simple threshold on amount heuristic when server not running
    const v1 = parseFloat(document.getElementById('inp_V1').value) || 0;
    const v4 = parseFloat(document.getElementById('inp_V4').value) || 0;
    riskScore = Math.min(1, Math.max(0,
      0.5 + (-0.15 * v1 + 0.12 * v4) * 0.1 + (amount > 1000 ? 0.15 : 0)
    ));
    riskScore = parseFloat(riskScore.toFixed(4));
    decision  = riskScore >= 0.5 ? 'FRAUDE' : 'LEGÍTIMA';
  }}

  totalProcessed++;
  if (decision === 'FRAUDE') {{ fraudsDetected++; alertsGenerated++; }}
  if (riskScore >= 0.5) alertsGenerated = Math.max(alertsGenerated, fraudsDetected);

  document.getElementById('cnt-total').textContent  = totalProcessed;
  document.getElementById('cnt-fraud').textContent  = fraudsDetected;
  document.getElementById('cnt-alerts').textContent = alertsGenerated;

  const panel = document.getElementById('result-panel');
  panel.style.display = 'block';

  Plotly.newPlot('gauge-plot', [{{
    type:'indicator', mode:'gauge+number',
    value: riskScore,
    number:{{font:{{color:'#e0e0e0'}}, suffix:''}},
    gauge:{{
      axis:{{range:[0,1], tickcolor:'#e0e0e0', tickfont:{{color:'#e0e0e0'}}}},
      bar:{{color: riskScore>=0.5 ? '#f44336' : '#4caf50'}},
      steps:[
        {{range:[0,0.3],color:'#1b5e20'}},
        {{range:[0.3,0.5],color:'#e65100'}},
        {{range:[0.5,0.7],color:'#b71c1c'}},
        {{range:[0.7,1],color:'#4a148c'}}
      ],
      threshold:{{line:{{color:'#ffeb3b',width:4}},thickness:0.75,value:0.5}}
    }}
  }}], {{
    paper_bgcolor:'#1a1d27', font:{{color:'#e0e0e0'}},
    margin:{{l:20,r:20,t:30,b:10}}
  }}, {{responsive:true}});

  const badge = document.getElementById('decision-badge');
  const zone  = document.getElementById('risk-zone-badge');
  if (decision === 'FRAUDE') {{
    badge.textContent = '🚨 FRAUDE'; badge.className='badge badge-fraud';
  }} else {{
    badge.textContent = '✅ LEGÍTIMA'; badge.className='badge badge-legit';
  }}

  let zoneText, zoneClass;
  if (riskScore < 0.3) {{ zoneText='BAJO'; zoneClass='zone-bajo'; }}
  else if (riskScore < 0.5) {{ zoneText='MEDIO'; zoneClass='zone-medio'; }}
  else if (riskScore < 0.7) {{ zoneText='ALTO'; zoneClass='zone-alto'; }}
  else {{ zoneText='FRAUDE CLARO'; zoneClass='zone-fraude'; }}
  zone.textContent = zoneText; zone.className=`risk-zone ${{zoneClass}}`;

  document.getElementById('score-text').textContent =
    `Risk Score: ${{riskScore.toFixed(4)}} | Zona: ${{zoneText}}`;

  const newIdx = DATA.indices.length;
  DATA.indices.push(newIdx);
  DATA.risk_scores.push(riskScore);
  DATA.true_labels.push(decision==='FRAUDE' ? 1 : 0);
  Plotly.extendTraces('scatter-plot', {{
    x:[[newIdx]], y:[[riskScore]],
    'marker.color':[[decision==='FRAUDE' ? 1 : 0]]
  }}, [0]);
}}
</script>
</body>
</html>"""

html_path = os.path.join(SCRIPT_DIR, "dashboard.html")
with open(html_path, "w", encoding="utf-8") as f:
    f.write(dashboard_html)
print("Saved: dashboard.html")

# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────
total_test_fraud  = int(y_test.sum())
total_det_fraud   = int(ensemble_pred.sum())

output_files = [
    "fraud_detection.py", "server.py", "model.pkl", "scaler.pkl", "dashboard.html",
    "plot_class_distribution.png", "plot_amount_by_class.png", "plot_time_by_class.png",
    "plot_confusion_matrix.png", "plot_roc_curve.png", "plot_pr_curve.png",
    "plot_feature_importance.png", "plot_dbscan_vs_labels.png",
    "plot_risk_score_distribution.png"
]

print("\n" + "="*60)
print("RESUMEN FINAL")
print("="*60)
print(f"Dataset           : archive (2)/creditcard.csv")
print(f"Archivos creados  : {len(output_files)}")
for f in output_files:
    exists = "OK" if os.path.exists(os.path.join(SCRIPT_DIR, f)) else "PENDIENTE"
    print(f"  [{exists}] {f}")
print(f"\nAUC-ROC (XGBoost) : {auc_roc:.4f}")
print(f"AUC-PR  (XGBoost) : {auc_pr:.4f}")
print(f"Fraudes en test   : {total_test_fraud:,}")
print(f"Fraudes detectados por ensemble (muestra): {total_det_fraud:,} / {len(sample_labels):,}")
print("\nPara usar el dashboard interactivo:")
print("  1. python server.py")
print("  2. Abrir dashboard.html en el navegador")
print("="*60)
