# 🏦 Bank Customer Churn Prediction

An end-to-end Machine Learning project that predicts whether a bank customer is likely to churn based on demographic, financial, and behavioral attributes.
The project covers **EDA → feature engineering → model selection → threshold tuning → deployment** using **Streamlit**.

---

## 📌 Project Overview

Customer churn is a critical problem for banks, as retaining existing customers is often more cost-effective than acquiring new ones.
This project aims to:

* Identify key factors contributing to customer churn
* Build and evaluate multiple ML models
* Optimize decision thresholds to reduce false negatives
* Deploy the final model as an interactive web application

---

## 🗂️ Project Structure

```
bank-churn-ml/
│
├── app/
│   └── bank_churn_app.py        # Streamlit application
│
├── data/
│   ├── Bank_Customer_Churn.csv  # Raw dataset
│   └── Bank_Churn_Final.csv     # Cleaned & engineered dataset
│
├── models/
│   ├── bank_churn_rf_pipeline.pkl   # Final trained pipeline
│   ├── churn_threshold.pkl          # Selected decision threshold
│   └── model_features.pkl           # Feature metadata
│
├── notebooks/
│   └── ml_bank_churn_final.ipynb    # Complete EDA + modeling notebook
│
└── README.md
```

---

## 📊 Dataset

* Source: Bank customer churn dataset
* Target variable: `churn` (1 = churned, 0 = retained)
* Rows: ~10,000
* Class imbalance handled via:

  * Class weights
  * Threshold tuning
  * Metric-driven evaluation

---

## 🔍 Exploratory Data Analysis (EDA)

Key insights derived from EDA:

* Customers with **higher number of products** tend to churn more
* **Inactive members** show higher churn rates
* **Zero-balance accounts** are more likely to churn
* Churn patterns vary across **countries** and **credit score buckets**

EDA plots and interpretations are documented in the notebook.

---

## 🧠 Feature Engineering

Custom features engineered based on EDA insights:

* `balance_log` – log transformation to handle skewed balance distribution
* `is_balance_zero` – flag for zero balance accounts
* `is_senior` – age ≥ 60
* `has_multiple_products` – more than one banking product

These features significantly improved model performance.

---

## 🤖 Model Building & Evaluation

### Models Tried

* Logistic Regression (baseline)
* Random Forest Classifier

### Final Model Chosen

✅ **Random Forest Classifier**

**Why Random Forest?**

* Better non-linear modeling
* Strong ROC-AUC performance
* More stable precision–recall trade-off after threshold tuning

---

## 📈 Evaluation Metrics (Final Model)

* **ROC-AUC:** ~0.86
* **Accuracy:** ~0.85
* **Recall (Churn class):** prioritized to reduce false negatives
* **F1-Score:** used to balance precision and recall

---

## 🎯 Threshold Optimization

Instead of using the default `0.5`, multiple thresholds were evaluated.

📌 **Final threshold selected:** `0.35`

This threshold provides a better balance between:

* Catching potential churners (higher recall)
* Avoiding excessive false alarms

---

## 🚀 Deployment – Streamlit App

The final model is deployed using **Streamlit**.

### App Features

* User-friendly form for customer inputs
* Real-time churn probability prediction
* Threshold-based churn decision
* Clear input reset functionality using `session_state`

Perfect. Below are **clean additions** you can directly append to your existing README, plus a **ready-to-use `requirements.txt`**.
This is written to be **recruiter-friendly and technically correct**.

---

## ▶️ How to Run the Project (Step-by-Step)

Follow these steps to run the project locally.

### 1️⃣ Clone the Repository

```bash
git clone <https://github.com/sdkharade12/bank-customer-churn>
cd bank-churn-ml
```

---

### 2️⃣ Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**macOS / Linux**

```bash
source venv/bin/activate
```

---

### 3️⃣ Install Dependencies

Make sure you are in the project root (`bank-churn-ml/`):

```bash
pip install -r requirements.txt
```

---

### 4️⃣ Run the Streamlit App

```bash
streamlit run app/bank_churn_app.py
```

The app will start locally and open in your browser at:

```
http://localhost:8501
```

---

### 5️⃣ Use the App

* Enter customer details
* Click **Predict Churn** to view:

  * Churn probability
  * Final churn decision (based on threshold = 0.35)
* Click **Clear All Inputs** to reset the form

---

## 📓 Running the Notebook (Optional)

If you want to explore the full analysis and model-building process:

```bash
jupyter notebook notebooks/ml_bank_churn_final.ipynb
```

This notebook includes:

* EDA
* Feature engineering
* Model comparison
* Threshold tuning
* Final model selection

---


### Run the App Locally

```bash
streamlit run app/bank_churn_app.py
```

---

## 🛠️ Tech Stack

* **Python**
* **Pandas, NumPy**
* **Scikit-learn**
* **Random Forest**
* **Streamlit**
* **Joblib**

---

## 📌 Key Learnings

* Accuracy alone is not sufficient for imbalanced classification problems
* Threshold tuning is crucial for business-critical decisions
* Feature engineering often has more impact than model complexity
* Deployment exposes real-world issues not visible in notebooks

---

## 📬 Future Improvements

* Add model explainability (SHAP / feature importance in UI)
* Deploy on Streamlit Cloud
* Add confidence-based churn risk categories
* Try cost-sensitive learning approaches

---

## 👤 Author

**Sarthak Kharade**
- Computer Science (AIML) Undergraduate
- Open to feedback, collaboration, and opportunities.