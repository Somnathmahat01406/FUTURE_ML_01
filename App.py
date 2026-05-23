"""
app.py — TicketIQ Flask Backend
Run: python App.py
Visit: http://localhost:5000
"""
import os, json, re, string, datetime
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import joblib
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

app = Flask(__name__, template_folder=".")
CORS(app)

# ── Preprocessing (mirrors train_model.py) ────────────────────────────────────
EXTRA_SW = {"hi","hello","hey","dear","thanks","thank","regards","sincerely",
            "please","help","need","want","like","good","morning","afternoon",
            "evening","team","support","ticket","service","account"}
STOPWORDS = ENGLISH_STOP_WORDS.union(EXTRA_SW)
SUFFIXES  = ["ing","tion","ations","ness","ment","ed","ly","er","est","s"]

def stem(w):
    for s in sorted(SUFFIXES, key=len, reverse=True):
        if w.endswith(s) and len(w)-len(s) >= 3: return w[:-len(s)]
    return w

def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = text.translate(str.maketrans(string.punctuation, " "*len(string.punctuation)))
    text = re.sub(r"\d+", " ", text)
    tokens = [stem(t) for t in text.split() if t not in STOPWORDS and len(t)>=3]
    return " ".join(tokens)

# ── Load models ───────────────────────────────────────────────────────────────
BASE = os.path.dirname(__file__)

def load_models():
    cat_path  = os.path.join(BASE, "models", "category_classifier.pkl")
    pri_path  = os.path.join(BASE, "models", "priority_classifier.pkl")
    meta_path = os.path.join(BASE, "models", "model_info.json")
    if not os.path.exists(cat_path):
        raise FileNotFoundError("Run 'python \"Train model.py\"' first to train models.")
    cat_model = joblib.load(cat_path)
    pri_model = joblib.load(pri_path)
    with open(meta_path) as f:
        meta = json.load(f)
    return cat_model, pri_model, meta

try:
    CAT_MODEL, PRI_MODEL, MODEL_META = load_models()
    print("✅ Models loaded successfully")
except Exception as e:
    CAT_MODEL = PRI_MODEL = MODEL_META = None
    print(f"⚠️  Models not loaded: {e}")

# ── In-memory ticket history (persists for session) ───────────────────────────
ticket_history = []

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("Ticketiq.html")

@app.route("/api/classify", methods=["POST"])
def classify():
    if CAT_MODEL is None:
        return jsonify({"error": "Models not loaded. Run python \"Train model.py\" first."}), 503

    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No ticket text provided"}), 400
    if len(text) > 2000:
        return jsonify({"error": "Ticket text too long (max 2000 chars)"}), 400

    cleaned = clean_text(text)

    category = CAT_MODEL.predict([cleaned])[0]
    priority  = PRI_MODEL.predict([cleaned])[0]

    # Confidence scores
    cat_proba = {}
    if hasattr(CAT_MODEL.named_steps["clf"], "predict_proba"):
        probs = CAT_MODEL.predict_proba([cleaned])[0]
        cat_proba = {cls: round(float(p), 4) for cls, p in zip(CAT_MODEL.classes_, probs)}

    result = {
        "category":    category,
        "priority":    priority,
        "confidence":  cat_proba,
        "cleaned_text": cleaned,
        "ticket_id":   f"TKT-{len(ticket_history)+2001}",
        "timestamp":   datetime.datetime.now().isoformat(),
    }

    ticket_history.append({"text": text, **result})
    if len(ticket_history) > 100:
        ticket_history.pop(0)

    return jsonify(result)

@app.route("/api/history", methods=["GET"])
def history():
    limit = int(request.args.get("limit", 20))
    return jsonify(list(reversed(ticket_history[-limit:])))

@app.route("/api/stats", methods=["GET"])
def stats():
    if not ticket_history:
        return jsonify({
            "total": 0, "by_category": {}, "by_priority": {},
            "model_info": MODEL_META
        })
    df = pd.DataFrame(ticket_history)
    return jsonify({
        "total": len(df),
        "by_category": df["category"].value_counts().to_dict(),
        "by_priority":  df["priority"].value_counts().to_dict(),
        "model_info":  MODEL_META,
    })

@app.route("/api/model-info", methods=["GET"])
def model_info():
    return jsonify(MODEL_META or {"error": "Models not loaded"})

@app.route("/api/batch", methods=["POST"])
def batch_classify():
    if CAT_MODEL is None:
        return jsonify({"error": "Models not loaded"}), 503
    data = request.get_json()
    tickets = data.get("tickets", [])
    if not tickets or len(tickets) > 50:
        return jsonify({"error": "Provide 1–50 tickets"}), 400

    results = []
    for t in tickets:
        text = t.strip()
        if not text: continue
        cleaned = clean_text(text)
        cat = CAT_MODEL.predict([cleaned])[0]
        pri = PRI_MODEL.predict([cleaned])[0]
        proba = {}
        if hasattr(CAT_MODEL.named_steps["clf"], "predict_proba"):
            probs = CAT_MODEL.predict_proba([cleaned])[0]
            proba = {cls: round(float(p),4) for cls, p in zip(CAT_MODEL.classes_, probs)}
        results.append({"text": text, "category": cat, "priority": pri, "confidence": proba})

    ticket_history.extend([{"ticket_id": f"BATCH-{i}", "timestamp": datetime.datetime.now().isoformat(), **r}
                            for i, r in enumerate(results)])
    return jsonify({"results": results, "count": len(results)})

@app.route("/api/clear-history", methods=["POST"])
def clear_history():
    ticket_history.clear()
    return jsonify({"message": "History cleared"})

@app.route("/reports/<path:filename>")
def reports(filename):
    return send_from_directory(os.path.join(BASE, "reports"), filename)

if __name__ == "__main__":
    print("\n" + "="*50)
    print("  TicketIQ — Support Ticket Classifier")
    print("  http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)
