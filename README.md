# 💳 Credit Risk Assessment Platform

A small machine-learning-based prototype for predicting the probability of loan default.

The project uses the **Home Credit Default Risk** dataset and focuses mainly on:
Download the data through Kaggle website "Home Credit Default Risk" https://www.kaggle.com/competitions/home-credit-default-risk/data
- Exploratory Data Analysis
- Data Cleaning
- Feature Engineering
- Feature Selection
- Machine Learning Model Training
- Model Evaluation
- Credit Risk Prediction
- Expected Loss Calculation
- Streamlit-based User Interface

This is a **prototype ML project** and does not use SQL, PostgreSQL, FastAPI, Docker, or cloud deployment.

---

## 📌 Project Objective

The objective of this project is to build a machine learning model that estimates the probability that a loan applicant will default.

The model predicts:

> **Probability of Default (PD)**

Based on the predicted probability, the applicant is classified into:

| Default Probability | Risk Level | Recommendation |
|---|---|---|
| < 20% | Low | Approve |
| 20% - 50% | Medium | Manual Review |
| > 50% | High | High Risk |

The application also calculates an estimated:

> **Expected Loss**

using:

```
Expected Loss = Probability of Default × LGD × EAD
```

---

## 🛠️ Technologies Used

**Programming**
- Python

**Data Analysis**
- Pandas
- NumPy
- Matplotlib
- Seaborn

**Machine Learning**
- Scikit-learn
- XGBoost

**Model Persistence**
- Joblib

**User Interface**
- Streamlit

---

## 📊 Dataset

The project uses the Home Credit Default Risk dataset.

Important applicant features include:

- Income
- Credit amount
- Number of children
- Family size
- Age
- Employment duration
- Education
- Gender
- Car ownership
- Property ownership
- Income type
- Family status
- Housing information
- Occupation
- External credit scores
- Previous credit information

Additional datasets provide information about:

- Previous applications
- Bureau credit history
- Credit card balances
- Installment payments
- POS cash balances

---

## 🔎 Machine Learning Workflow

The project follows the following workflow:

```
Raw Dataset
     ↓
Data Understanding
     ↓
Exploratory Data Analysis
     ↓
Data Cleaning
     ↓
Feature Engineering
     ↓
Feature Selection
     ↓
Train / Test Split
     ↓
Model Training
     ↓
Model Evaluation
     ↓
Best Model Selection
     ↓
Model Saving
     ↓
Streamlit Application
```

### 1️⃣ Business Understanding

The problem is treated as a credit risk prediction problem.

The goal is to help estimate whether an applicant has a higher probability of defaulting on a loan.

The model is not intended to automatically make real-world lending decisions. It is a machine learning prototype for educational and demonstration purposes.

### 2️⃣ Exploratory Data Analysis

EDA was performed on the application dataset.

The analysis includes:

**Dataset Overview**
- Number of rows
- Number of columns
- Data types
- Duplicate records
- Missing values

**Target Analysis**

The target variable was analyzed to determine:
- Default rate
- Non-default rate
- Class imbalance

**Numerical Analysis**

Important numerical variables were analyzed using:
- Histograms
- KDE plots
- Box plots
- Violin plots

Examples:
- Income
- Credit Amount
- Loan Amount
- Age
- Employment Duration
- Family Size

**Categorical Analysis**

The relationship between categorical variables and loan default was investigated.

Examples:
- Gender vs Default
- Education vs Default
- Occupation vs Default
- Income Type vs Default
- Family Status vs Default
- Housing Type vs Default
- Organization Type vs Default
- Contract Type vs Default

### 3️⃣ Data Cleaning

The dataset contains missing values and different data types.

The cleaning process includes:

- Handling missing values
- Removing duplicates
- Handling invalid categories
- Converting data types
- Handling extreme values/outliers where appropriate

Numerical features and categorical features were treated separately. For categorical features, suitable default values were used where required.

### 4️⃣ Feature Engineering

Additional features were created from the existing applicant information.

Examples include financial and demographic ratios.

One important feature used by the application is:

**Loan-to-Income Ratio**

calculated as:

```
loan_income_ratio = AMT_CREDIT / AMT_INCOME_TOTAL
```

Other engineered features can include:

- Age in years
- Employment duration in years
- Family size categories
- Credit-to-income relationships
- Financial ratios

The purpose of feature engineering is to provide the model with more meaningful representations of the raw applicant information.

### 5️⃣ Feature Selection

Feature selection was performed to reduce unnecessary features and improve the model input.

The following techniques were considered:

- Constant feature removal
- Duplicate feature removal
- Correlation analysis
- Mutual Information
- Tree-based feature importance
- Permutation importance
- Recursive Feature Elimination

The final selected features are stored in:

```
data/selected_features.csv
```

The application loads this file to ensure that the prediction input uses the selected model features.

### 6️⃣ Model Training

Multiple machine learning models were considered.

**Logistic Regression**

Used as a baseline model.

Advantages:
- Simple
- Interpretable
- Good baseline for binary classification

**Decision Tree**

A decision tree was trained to capture non-linear relationships.

**Random Forest**

Random Forest was used as an ensemble tree-based model. It combines multiple decision trees to improve predictive performance.

**XGBoost**

XGBoost was used as one of the main gradient boosting models. It is particularly useful for structured/tabular datasets.

#### 🏆 Best Model

The final selected model is stored as:

```
models/best_model.pkl
```

The Streamlit application loads this model using:

```python
model = joblib.load("models/best_model.pkl")
```

### 7️⃣ Model Evaluation

The trained models were evaluated using classification metrics.

Important metrics include:

**Accuracy**

Measures the percentage of correctly classified observations.

```
Accuracy = Correct Predictions / Total Predictions
```

**Precision**

Measures how many applicants predicted as default actually defaulted.

```
Precision = True Positives / (True Positives + False Positives)
```

**Recall**

Measures how many actual defaulters were correctly identified.

```
Recall = True Positives / (True Positives + False Negatives)
```

**F1 Score**

The harmonic mean of precision and recall.

```
F1 = 2 × Precision × Recall / (Precision + Recall)
```

**ROC-AUC**

ROC-AUC measures the model's ability to distinguish between default and non-default applicants.

For credit risk, ROC-AUC is particularly useful because the model produces a probability rather than only a binary prediction.

### 8️⃣ Streamlit Application

The final model is integrated into a Streamlit application.

Run the application using:

```bash
streamlit run app.py
```

The application provides a simple interface where the user can enter applicant information.

---

## 👤 Applicant Inputs

The application currently accepts:

**Financial Information**
- Annual Income
- Loan Amount

**Demographic Information**
- Age
- Number of Children
- Family Members

**Employment**
- Employment Experience

**Applicant Profile**
- Education
- Gender
- Car Ownership
- Property Ownership
- Income Type
- Family Status

---

## 📈 Prediction

After entering the applicant information, click:

**🔍 Assess Credit Risk**

The model returns the estimated:

> Probability of Default

For example:

```
Default Probability: 18.42%
```

---

## 🚦 Risk Classification

The predicted probability is converted into a simple risk category.

```python
if probability < 0.20:
    risk = "LOW"
elif probability < 0.50:
    risk = "MEDIUM"
else:
    risk = "HIGH"
```

The application displays:

- LOW
- MEDIUM
- HIGH

along with a recommendation.

---

## 💰 Expected Loss

The application also provides a simplified expected loss calculation.

Formula:

```
Expected Loss = PD × LGD × EAD
```

Example:

```
PD = 20%
LGD = 45%
EAD = ₹500,000

Expected Loss = 0.20 × 0.45 × 500000
              = ₹45,000
```

This provides a simple financial interpretation of the predicted default probability.

---

## 🖥️ Application Dashboard

The Streamlit interface displays:

**Credit Risk Assessment**
- Default Probability
- Risk Level
- Expected Loss
- Recommendation

**Risk Score**
- A progress bar representing the predicted probability

**Financial Summary**
- Annual Income
- Requested Credit
- Loan-to-Income Ratio

**Expected Loss Analysis**
- Probability of Default
- Loss Given Default
- Expected Loss

---

## 📦 Model Files

The application requires:

```
models/best_model.pkl
models/feature_defaults.pkl
```

**best_model.pkl**
Contains the trained machine learning model.

**feature_defaults.pkl**
Contains default values required to construct the model input when the user provides only a subset of applicant information through the Streamlit interface.

---

## 📋 Selected Features

The file:

```
data/selected_features.csv
```

contains the features selected during the feature selection stage.

The application loads these features before constructing the prediction input.

---

## ⚙️ Installation

Clone or download the project.

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

Start Streamlit:

```bash
streamlit run app.py
```

The application will open in the browser.

---

## 📦 Requirements

The main dependencies are:

```
streamlit
pandas
numpy
scikit-learn
xgboost
joblib
matplotlib
seaborn
```

---

## 🧠 Project Learning Outcomes

This project demonstrates the complete basic machine learning workflow for a tabular credit-risk problem:

```
Business Problem
       ↓
Data Understanding
       ↓
EDA
       ↓
Data Cleaning
       ↓
Feature Engineering
       ↓
Feature Selection
       ↓
Model Training
       ↓
Model Evaluation
       ↓
Model Persistence
       ↓
Streamlit Prediction Interface
```

The main focus of the project is machine learning and financial risk analysis, rather than software deployment or enterprise architecture.
