# 📊 Vendor Invoice Intelligence System  
### Freight Cost Prediction & Invoice Risk Flagging

---

## 📌 Table of Contents

- [Project Overview](#project-overview)
- [Business Objectives](#business-objectives)
- [Data Sources](#data-sources)
- [Exploratory Data Analysis](#exploratory-data-analysis-eda)
- [Models Used](#models-used)
- [Evaluation Metrics](#evaluation-metrics)
- [End-to-End Application](#end-to-end-application)
- [Project Structure](#project-structure)
- [How to Run This Project](#how-to-run-this-project)

---

## 📌 Project Overview

This project implements an end-to-end machine learning system designed to support finance teams by:

1. Predicting expected freight cost for vendor invoices.
2. Flagging high-risk invoices that require manual review due to abnormal cost, freight, or operational patterns.

---

## 🎯 Business Objectives

### 1️⃣ Freight Cost Prediction (Regression)

**Objective:**  
Predict the expected freight cost for a vendor invoice using quantity, invoice value, and historical behavior.

**Why it matters:**

- Freight is a non-trivial component of landed cost.
- Poor freight estimation impacts margin analysis and budgeting.
- Early prediction improves procurement planning and vendor negotiation.

---

### 📸 Freight Cost Prediction – Application UI

<p align="center">
  <img src="images/freight_prediction.png" width="800"/>
</p>

---

### 2️⃣ Invoice Risk Flagging (Classification)

**Objective:**  
Predict whether a vendor invoice should be flagged for manual approval due to abnormal cost, freight, or delivery patterns.

**Why it matters:**

- Manual invoice review does not scale.
- Financial leakage often occurs in large or complex invoices.
- Early risk detection improves audit efficiency and operational control.

---

### 📸 Invoice Risk Flagging – Application UI

<p align="center">
  <img src="images/invoice_flagging.png" width="800"/>
</p>

---

## 🗄️ Data Sources

Data is stored in a relational SQLite database (`inventory.db`) with the following tables:

- `vendor_invoice`
- `purchases`
- `purchase_prices`
- `begin_inventory`
- `end_inventory`

SQL aggregation is used to generate invoice-level features.

---

## 📊 Exploratory Data Analysis (EDA)

EDA focuses on business-driven questions such as:

- Do flagged invoices have higher financial exposure?
- Does freight scale linearly with quantity?
- Does freight cost depend on invoice value?

Statistical tests (t-tests) are used to confirm that flagged invoices differ meaningfully from normal invoices.

---

## 🤖 Models Used

### 🔹 Regression (Freight Prediction)

- Linear Regression (baseline)
- Decision Tree Regressor
- Random Forest Regressor (final model)

---

### 🔹 Classification (Invoice Flagging)

- Logistic Regression (baseline)
- Decision Tree Classifier
- Random Forest Classifier (final model with GridSearchCV)

Hyperparameter tuning is performed using **GridSearchCV with F1-score** to handle class imbalance.

---

## 📈 Evaluation Metrics

### 🚚 Freight Prediction

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score

---

### 🛑 Invoice Flagging

- Accuracy
- Precision, Recall, F1-score
- Classification Report
- Feature Importance Analysis

---

## 💻 End-to-End Application

A Streamlit application demonstrates the complete pipeline:

- Input invoice details
- Predict expected freight
- Flag invoices in real-time
- Provide human-readable explanations

---

## 📁 Project Structure

```
inventory-invoice-analytics/
│
├── data/
│   └── inventory.db
│
├── assets/
│   ├── freight_prediction.png
│   └── invoice_flagging.png
│
├── freight_cost_prediction/
│   ├── data_preprocessing.py
│   ├── model_evaluation.py
│   └── train.py
│
├── invoice_flagging/
│   ├── data_preprocessing.py
│   ├── model_evaluation.py
│   └── train.py
│
├── inference/
│   ├── predict_freight.py
│   └── predict_invoice_flag.py
│
├── models/
│   ├── predict_freight_model.pkl
│   ├── predict_flag_invoice.pkl
│   └── scaler.pkl
│
├── notebooks/
│   ├── Predict_Freight_Cost.ipynb
│   └── Invoice_Flagging.ipynb
│
├── app.py
├── README.md
└── .gitignore
```

---

## 🚀 How to Run This Project

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/yourusername/inventory-invoice-analytics.git
cd inventory-invoice-analytics
```

---

### 2️⃣ Create Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

---

### 3️⃣ Install Dependencies

```bash
pip install pandas numpy scikit-learn streamlit plotly joblib
```

---

### 4️⃣ Train and Save Models

```bash
python freight_cost_prediction/train.py
python invoice_flagging/train.py
```

---

### 5️⃣ Run the Streamlit Application

```bash
streamlit run app.py
```

Open the browser link shown in the terminal (usually:  
http://localhost:8501)

---

## ✅ You Are Now Ready!

- Predict freight cost  
- Evaluate invoice risk  
- Test real-time ML pipeline  