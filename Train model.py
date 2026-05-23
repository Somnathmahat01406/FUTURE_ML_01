"""
Train model.py
Trains category + priority classifiers and saves them to models/
Run: python "Train model.py"
"""
import os, sys, json, random, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
import joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import re, string

random.seed(42); np.random.seed(42)

# ── Dataset templates ─────────────────────────────────────────────────────────
BILLING = [
    "I was charged twice for my subscription this month. Please refund the extra charge.",
    "My invoice shows an incorrect amount. I should have been billed less.",
    "I cancelled my plan but still received a charge. This needs to be resolved urgently.",
    "Can you explain why my bill increased from last month? No changes were made.",
    "I need a refund for the unauthorized transaction made last week.",
    "My payment failed but the amount was still deducted from my account.",
    "I upgraded my plan but was charged the wrong tier price.",
    "I have not received my invoice for the past 3 months.",
    "My promo code was not applied at checkout. I want the discount I was promised.",
    "There is a duplicate transaction on my account. Please investigate.",
    "I was billed for a service I did not use. Please issue a credit note.",
    "My annual subscription renewed but I wanted to cancel. Please process a refund.",
    "The tax amount on my invoice is incorrect. I am tax-exempt.",
    "I need an official receipt for my company expense report.",
    "My credit card was charged after I removed it from the account. Explain this.",
    "Why was I charged a setup fee? I was told onboarding was free.",
    "I overpaid my last invoice by mistake and need the difference refunded.",
    "I never authorized this payment. Please reverse the transaction immediately.",
]

TECHNICAL = [
    "The application keeps crashing when I try to export my data.",
    "I cannot log into my account. It says invalid credentials but my password is correct.",
    "The dashboard is loading very slowly. It takes over 30 seconds to open.",
    "I get a 500 error whenever I try to submit a form on the platform.",
    "The mobile app is not syncing with my desktop account. Data is out of date.",
    "Images are not uploading. I get a file format not supported error.",
    "The API is returning 401 unauthorized even though my API key is valid.",
    "My account shows as suspended but I have an active subscription.",
    "Two-factor authentication is not working. I am not receiving the OTP codes.",
    "The search feature is broken. It returns no results even for existing items.",
    "I cannot connect to the service from my office network.",
    "The export function downloads an empty file every time I use it.",
    "Video calls keep dropping after exactly 15 minutes. Very disruptive.",
    "The integration with Slack stopped working after the latest update.",
    "I keep getting logged out every few minutes. Session is not maintained.",
    "My data from the previous month disappeared from the reports.",
    "Email notifications have stopped arriving. I checked my spam folder.",
    "The bulk import feature fails silently with no error message shown.",
    "The page throws a JavaScript error on load in Firefox.",
    "Data sync is failing between our CRM and your platform.",
]

ACCOUNT = [
    "I need to change the email address associated with my account.",
    "Please help me reset my password. The reset email is not arriving.",
    "I want to upgrade my plan from Basic to Pro. How do I do this?",
    "I need to add a team member to my account but cannot find the option.",
    "How do I delete my account and all associated data permanently?",
    "I want to transfer my account ownership to a colleague.",
    "My account was hacked. Please help me secure it and review recent activity.",
    "I need to update my billing address. The current one is incorrect.",
    "How can I download all my data before closing my account?",
    "I need to merge two accounts that belong to the same organization.",
    "Please update the company name on my account after our rebranding.",
    "I forgot my username. Can you find it using my email address?",
    "I want to enable SSO login for my organization.",
    "My profile picture upload is not working. The image looks distorted.",
    "I need to grant admin access to another user but the option is greyed out.",
    "How do I change the notification settings? I am getting too many emails.",
    "Can I have multiple workspaces under one account?",
]

GENERAL = [
    "What are your support hours? I need to speak with someone.",
    "Do you have a mobile app available for Android?",
    "How long does it typically take to process a refund?",
    "Is there a free trial available for the enterprise plan?",
    "What payment methods do you accept? Do you support PayPal?",
    "Can I use the service from outside the United States?",
    "What is the difference between the Basic and Pro plans?",
    "How do I export my data to a CSV file?",
    "Does your platform integrate with Salesforce?",
    "Is there a desktop application or is it web-based only?",
    "What is your data retention policy?",
    "Do you offer discounts for non-profit organizations?",
    "How many users can I have on the Business plan?",
    "Can I pause my subscription instead of cancelling?",
    "Where can I find the API documentation?",
    "Do you have a status page for service outages?",
    "What happens to my data if I cancel my subscription?",
]

FEATURE = [
    "It would be great if you could add a dark mode to the interface.",
    "Can you add the ability to export reports in PDF format?",
    "Please add keyboard shortcuts for common actions.",
    "I would love a bulk action feature for managing multiple records.",
    "Could you add integration support for Microsoft Teams?",
    "Please consider adding a calendar view to the task management section.",
    "It would be helpful to have email digest notifications.",
    "Can you add an audit log feature to track team changes?",
    "I would like to request a public API endpoint for dashboard metrics.",
    "Please add the ability to schedule automatic email reports.",
    "A mobile-first redesign of the dashboard would be very helpful.",
    "Please add support for multiple currencies in the billing section.",
]

POOLS = {"Billing": BILLING, "Technical Issue": TECHNICAL,
          "Account": ACCOUNT, "General Query": GENERAL, "Feature Request": FEATURE}
WEIGHTS = [0.25, 0.30, 0.20, 0.18, 0.07]

HIGH_KW = ["urgent","charged twice","unauthorized","hacked","suspended",
           "cannot log","crashing","500 error","data disappeared","refund",
           "not working","broken","dropping","failed","immediately","asap"]
LOW_KW  = ["how do i","what is","where can","is there","do you have",
           "would be great","could you add","please consider","would love","can you add"]

OPENERS = ["","","","Hi support team, ","Hello, ","I need urgent help. ",
           "Following up — ","Good morning, "]

def assign_priority(text, cat):
    t = text.lower()
    if cat == "Feature Request": return "Low"
    if cat in ("Billing","Technical Issue"):
        for kw in HIGH_KW:
            if kw in t: return "High"
        return "Medium"
    for kw in LOW_KW:
        if kw in t: return "Low"
    return "Medium"

def generate_dataset(n=2000, path="data/support_tickets.csv"):
    os.makedirs("data", exist_ok=True)
    cats = list(POOLS.keys())
    rows = []
    for i in range(n):
        cat = random.choices(cats, weights=WEIGHTS, k=1)[0]
        text = random.choice(OPENERS) + random.choice(POOLS[cat])
        rows.append({"ticket_id": f"TKT-{1000+i}", "ticket_text": text,
                     "category": cat, "priority": assign_priority(text, cat)})
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"  Dataset: {len(df)} tickets → {path}")
    return df

# ── Text preprocessing ────────────────────────────────────────────────────────
EXTRA_SW = {"hi","hello","hey","dear","thanks","thank","regards","sincerely",
            "please","help","need","want","like","good","morning","afternoon",
            "evening","team","support","ticket","service","account"}
STOPWORDS = ENGLISH_STOP_WORDS.union(EXTRA_SW)
SUFFIXES  = ["ing","tion","ations","ness","ment","ed","ly","er","est","s"]

def stem(w):
    for s in sorted(SUFFIXES, key=len, reverse=True):
        if w.endswith(s) and len(w)-len(s) >= 3: return w[:-len(s)]
    return w

def clean(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = text.translate(str.maketrans(string.punctuation, " "*len(string.punctuation)))
    text = re.sub(r"\d+", " ", text)
    tokens = [stem(t) for t in text.split() if t not in STOPWORDS and len(t)>=3]
    return " ".join(tokens)

# ── Train ─────────────────────────────────────────────────────────────────────
def make_pipe(model):
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1,2), min_df=2, sublinear_tf=True)),
        ("clf", model)
    ])

def train_and_save(df, models_dir="models", reports_dir="reports"):
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    df["cleaned"] = df["ticket_text"].apply(clean)
    X, y_cat, y_pri = df["cleaned"], df["category"], df["priority"]

    X_tr, X_te, yc_tr, yc_te, yp_tr, yp_te = train_test_split(
        X, y_cat, y_pri, test_size=0.2, random_state=42, stratify=y_cat)

    # Category
    cat_pipe = make_pipe(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    cat_pipe.fit(X_tr, yc_tr)
    cat_preds = cat_pipe.predict(X_te)
    cat_acc = accuracy_score(yc_te, cat_preds)
    cv_cat = cross_val_score(cat_pipe, X, y_cat, cv=5).mean()

    print(f"  Category  → acc={cat_acc:.4f}  cv={cv_cat:.4f}")
    print(classification_report(yc_te, cat_preds, zero_division=0))

    # Priority
    pri_pipe = make_pipe(LinearSVC(max_iter=2000, class_weight="balanced", random_state=42))
    pri_pipe.fit(X_tr, yp_tr)
    pri_preds = pri_pipe.predict(X_te)
    pri_acc = accuracy_score(yp_te, pri_preds)

    print(f"  Priority  → acc={pri_acc:.4f}")
    print(classification_report(yp_te, pri_preds, zero_division=0))

    # Save models
    joblib.dump(cat_pipe, f"{models_dir}/category_classifier.pkl")
    joblib.dump(pri_pipe, f"{models_dir}/priority_classifier.pkl")

    meta = {
        "category_model": "Logistic Regression + TF-IDF",
        "priority_model":  "LinearSVC + TF-IDF",
        "category_accuracy": round(float(cat_acc), 4),
        "priority_accuracy":  round(float(pri_acc), 4),
        "cv_accuracy": round(float(cv_cat), 4),
        "train_size": len(X_tr), "test_size": len(X_te),
        "categories": sorted(df["category"].unique().tolist()),
        "priorities":  ["High","Medium","Low"],
        "total_tickets": len(df),
    }
    with open(f"{models_dir}/model_info.json","w") as f: json.dump(meta, f, indent=2)

    # ── Charts ────────────────────────────────────────────────────────────────
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13,5))
    fig.suptitle("Support Ticket Classifier — Confusion Matrices", fontsize=13, fontweight="bold")

    cat_labels = sorted(df["category"].unique())
    cm_c = confusion_matrix(yc_te, cat_preds, labels=cat_labels)
    sns.heatmap(cm_c, annot=True, fmt="d", cmap="Blues",
                xticklabels=cat_labels, yticklabels=cat_labels, ax=axes[0], linewidths=0.5)
    axes[0].set_title(f"Category (acc {cat_acc:.2%})", fontweight="bold")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual")
    axes[0].tick_params(axis="x", rotation=30)

    cm_p = confusion_matrix(yp_te, pri_preds, labels=["High","Medium","Low"])
    sns.heatmap(cm_p, annot=True, fmt="d", cmap="Greens",
                xticklabels=["High","Medium","Low"], yticklabels=["High","Medium","Low"],
                ax=axes[1], linewidths=0.5)
    axes[1].set_title(f"Priority (acc {pri_acc:.2%})", fontweight="bold")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"{reports_dir}/confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()

    # EDA chart
    fig2, axes2 = plt.subplots(1,2,figsize=(12,4))
    cat_c = df["category"].value_counts()
    axes2[0].barh(cat_c.index, cat_c.values, color=sns.color_palette("Blues_r", len(cat_c)))
    axes2[0].set_title("Category Distribution", fontweight="bold")
    for i, v in enumerate(cat_c.values): axes2[0].text(v+5, i, str(v), va="center", fontsize=9)
    pri_c = df["priority"].value_counts()
    clr = {"High":"#e74c3c","Medium":"#f39c12","Low":"#2ecc71"}
    axes2[1].bar(pri_c.index, pri_c.values, color=[clr[p] for p in pri_c.index], edgecolor="white")
    axes2[1].set_title("Priority Distribution", fontweight="bold")
    for i,v in enumerate(pri_c.values): axes2[1].text(i, v+5, str(v), ha="center")
    plt.tight_layout()
    plt.savefig(f"{reports_dir}/eda_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"  Charts → {reports_dir}/")
    return meta

if __name__ == "__main__":
    print("="*50)
    print("Training Support Ticket Classifier")
    print("="*50)
    df = generate_dataset(2000)
    meta = train_and_save(df)
    print("\nDone! Models saved to models/")
    print(json.dumps(meta, indent=2))
