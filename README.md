# TicketIQ 🎫 — Support Ticket Classifier & Dashboard

TicketIQ is an end-to-end Machine Learning web application designed to automatically classify incoming support tickets into categories and assign priority ratings based on natural language text. It features a modern, interactive web dashboard built with HTML/CSS and vanilla JS, powered by a Flask backend and trained using custom Scikit-Learn NLP pipelines.

![Confusion Matrices](reports/confusion_matrices.png)

---

## 🚀 Key Features

- **Automated Text Processing**: Custom tokenization and suffix-stemming to preprocess raw support ticket text.
- **Multi-task Classifiers**:
  - **Category Classifier**: Logistic Regression with TF-IDF vectorization (balanced classes).
  - **Priority Classifier**: Linear Support Vector Classifier (LinearSVC) with TF-IDF vectorization.
- **Dynamic Frontend Dashboard**: Beautiful responsive design with glassmorphism, charts, dark/light theme options, and instant batch/single classification interface.
- **Analytics & History**: Interactive metrics dashboard tracking category and priority distributions with historic ticket logs.

---

## 🛠️ Technology Stack

- **Machine Learning**: Python, Pandas, NumPy, Scikit-Learn, Joblib, Seaborn, Matplotlib.
- **Backend API**: Flask, Flask-CORS.
- **Frontend UI**: HTML5, Vanilla CSS3, Javascript (ES6), responsive design.

---

## 📂 Project Structure

```text
├── App.py               # Flask backend API & serving routing
├── LiveServer.py        # Python script to run static servers
├── Train model.py       # ML Pipeline for data generation, cleaning, training & validation
├── Ticketiq.html        # Interactive Frontend Dashboard
├── .gitignore           # Smart Git ignoring of large models & cache
├── README.md            # Project documentation & instructions
├── models/
│   └── model_info.json  # Metadata about trained model scores and attributes
└── reports/
    ├── confusion_matrices.png  # Saved evaluation charts
    └── eda_distributions.png   # Explanatory data analysis graphs
```

---

## ⚙️ Installation & Usage

### 1. Clone the repository
```bash
git clone https://github.com/Somnathmahat01406/FUTURE_ML_01.git
cd FUTURE_ML_01
```

### 2. Install dependencies
Ensure you have Python 3.8+ installed. Install the necessary libraries:
```bash
pip install flask flask-cors pandas numpy scikit-learn joblib matplotlib seaborn
```

### 3. Train the Models
Run the training pipeline to generate the synthetic ticket dataset (`data/support_tickets.csv`), train the Logistic Regression & LinearSVC models, output accuracy scores, and render performance evaluation graphs under `/reports`:
```bash
python "Train model.py"
```

### 4. Run the Web Application
Start the Flask application server:
```bash
python App.py
```
Open your browser and navigate to **[http://localhost:5000](http://localhost:5000)** to interact with the TicketIQ Dashboard!

---

## 📈 Model Performance & Accuracy

As defined in `models/model_info.json`, the trained pipelines achieve outstanding performance on the synthetic dataset:

- **Category Classifier**: `Logistic Regression + TF-IDF` with **100%** classification accuracy.
- **Priority Classifier**: `LinearSVC + TF-IDF` with **100%** classification accuracy.
- **Training Set Size**: 1,600 samples
- **Test Set Size**: 400 samples

---

## 📝 License

This project is open-source and available under the MIT License.
