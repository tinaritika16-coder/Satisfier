# 🍽️ Satisfier — University Mess Feedback Satisfaction Predictor

A production-ready machine learning pipeline that predicts student satisfaction based on university mess feedback. Built with Python, SQLite, Scikit-learn, and Streamlit.

---

## 📌 Problem Statement

University canteens/messes serve hundreds of students daily, yet student satisfaction often goes unmeasured or unanalysed. This project builds an ML pipeline that:

- Collects and stores student feedback on key mess parameters
- Trains and evaluates multiple classification models
- Automatically selects the best-performing model
- Provides a live dashboard for predictions and data analysis

---

## 🧠 Models Used

| Model | Description |
|---|---|
| Logistic Regression | Linear classifier, interpretable baseline |
| Random Forest | Ensemble of decision trees, handles non-linearity |
| Gradient Boosting | Boosted ensemble, high accuracy on tabular data |

The best model (by test accuracy) is automatically saved and used for predictions.

---

## 📁 Folder Structure

```
mess-iq/
│
├── data_generator.py        # Generates synthetic feedback → SQLite
├── train_model.py           # Trains 3 models, picks best, saves .pkl
├── app.py                   # Streamlit dashboard
├── requirements.txt         # Python dependencies
├── README.md                # This file
│
├── mess_feedback.db         # SQLite database (auto-created)
└── models/
    ├── best_model.pkl        # Best trained model (auto-created)
    └── model_metadata.json   # Accuracy, RMSE, train time (auto-created)
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/mess-iq.git
cd mess-iq
```

### 2. Create a Virtual Environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Project

### Step 1 — Generate Data

```bash
python data_generator.py
```

Creates `mess_feedback.db` with 500 synthetic student feedback records.

### Step 2 — Train Models

```bash
python train_model.py
```

Trains Logistic Regression, Random Forest, and Gradient Boosting. Saves the best model to `models/best_model.pkl` and metadata to `models/model_metadata.json`.

### Step 3 — Launch Dashboard

```bash
streamlit run app.py
```

Opens the dashboard at `http://localhost:8501`.

---

## 📊 Dashboard Features

- **Model Info Panel** — Shows active model name, accuracy, RMSE, training date
- **Model Comparison Table** — Accuracy and RMSE for all 3 models
- **Prediction UI** — Dropdowns to input mess conditions and get live prediction with confidence score
- **Distribution Charts** — Bar charts for all feedback feature distributions
- **Satisfaction Breakdown** — Pie chart + grouped bar chart by food quality
- **Correlation Heatmap** — Feature correlation matrix
- **Raw Data Viewer** — Last 20 rows of the database

---

## 🔄 Weekly Retraining (Model Lifecycle)

Each week:

1. Run `python data_generator.py` to append new synthetic feedback
2. Run `python train_model.py` to retrain all models on updated data
3. The best model is automatically saved and the dashboard reflects the update
4. Commit changes to GitHub with a descriptive message

---

## 🗓️ Maintenance Log

| Date | Activity |
|---|---|
| 08 Feb 2026 | Initial setup, data generator, first model training |
| 15 Feb 2026 | Weekly retraining with 500 new records |
| 22 Feb 2026 | Weekly retraining, added Gradient Boosting model |
| 01 Mar 2026 | Upgraded to multi-model pipeline with auto best-model selection |
| 08 Mar 2026 | Rebuilt dashboard (Satisfier v2.0) with Plotly visualizations |

---

## 📦 Git Commit Best Practices

```bash
git add data_generator.py train_model.py app.py requirements.txt README.md
git commit -m "feat: add gradient boosting + auto best-model selection"
git push origin main
```

> ⚠️ **Do NOT commit:** `mess_feedback.db`, `*.pkl`, `models/` — these are large binary/generated files. Add them to `.gitignore`.

### `.gitignore`

```
*.db
*.pkl
models/
__pycache__/
*.pyc
venv/
.env
```

---

## 👤 Author

- **Name:** [Your Name]  
- **Registration Number:** [Your Reg Number]  
- **Course:** [Course Name]  
- **GitHub:** [https://github.com/your-username/mess-iq](https://github.com/your-username/mess-iq)
