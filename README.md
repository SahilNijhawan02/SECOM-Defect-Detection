🔬 SECOM Wafer Defect Detection

An end-to-end Machine Learning project for predicting defective semiconductor wafers using the SECOM Manufacturing Dataset.

📌 Project Overview

Semiconductor manufacturing involves hundreds of sensors monitoring the production process. A defective wafer can lead to significant financial losses if it passes through quality control undetected.

The objective of this project is to build a machine learning system capable of predicting whether a wafer will PASS or FAIL based on sensor measurements collected during manufacturing.

The solution includes:

Data preprocessing
Feature engineering
Class imbalance handling
Model comparison
Explainable AI (SHAP)
Streamlit deployment
🎯 Business Problem

In semiconductor fabrication, missing a defective wafer is often more expensive than incorrectly flagging a healthy wafer.

Therefore, the project focuses on identifying defective wafers early in the manufacturing process using machine learning techniques.

📊 Dataset

Dataset: SECOM Manufacturing Dataset

Characteristics:

1567 manufacturing instances
590 sensor features
Significant missing values
Highly imbalanced classes
Binary classification problem

Target Labels:

-1 → PASS
1 → FAIL
🔍 Exploratory Data Analysis
Missing Values Analysis

The dataset contains a large number of missing values distributed across sensor measurements.

![Missing Values](images/missing_values.png)


Class Distribution

The dataset is highly imbalanced, with the majority of wafers belonging to the PASS category.

![Class Distribution](images/class_distribution.png)


Correlation Analysis

Correlation analysis was performed to understand relationships between sensor measurements and identify redundant information.

![Correlation Heatmap](images/correlation_heatmap.png)


⚙️ Data Preprocessing

The following preprocessing pipeline was applied:

1. Missing Value Handling
Columns with excessive missing values were removed.
Remaining missing values were imputed using median values.
2. Variance Threshold

Near-constant features were removed using:

VarianceThreshold
3. Feature Selection

Top-performing features were selected using:

SelectKBest
ANOVA F-Test (f_classif)
4. Feature Scaling

Features were standardized using:

StandardScaler
5. Class Imbalance Handling

Synthetic Minority Oversampling Technique (SMOTE) was applied to balance the minority FAIL class.

🤖 Models Evaluated

The following models were trained and compared:

Logistic Regression
Baseline model
Fast and interpretable
Random Forest
Ensemble learning using bagging
Non-linear decision boundaries
XGBoost
Gradient boosting ensemble
Best performing model on the dataset
📈 Model Performance
Model	F1 Score	ROC-AUC
Logistic Regression + PCA	0.184	0.683
Random Forest + PCA	0.000	0.544
XGBoost + PCA	0.091	0.560
Random Forest (No PCA)	0.000	0.796
XGBoost (No PCA)	0.074	0.765
Logistic Regression + SelectKBest	0.160	0.666
XGBoost + SelectKBest	0.267	0.757
Best Model

✅ XGBoost + SelectKBest

Performance:

F1 Score: 0.267
ROC-AUC: 0.757
🔎 Model Explainability with SHAP

SHAP (SHapley Additive exPlanations) was used to understand the contribution of individual sensor features to model predictions.

This helps identify which sensor measurements are most influential in determining wafer quality.

![SHAP Feature Importance](images/shap_summary.png)


🚀 Streamlit Deployment

A Streamlit application was developed to provide real-time wafer defect predictions.

Features:

Upload sensor data in CSV format
Predict PASS / FAIL
Display confidence scores
Easy-to-use web interface
Application Preview

![Streamlit Application](images/streamlit_app.png)


🛠️ Tech Stack
Python
Pandas
NumPy
Scikit-Learn
XGBoost
SHAP
Streamlit
Matplotlib
Seaborn
📂 Project Structure
SECOM-Defect-Detection/
│
├── app.py
├── secom_pipeline.pkl
├── sample_data.csv
├── requirements.txt
├── README.md
│
└── images/
    ├── missing_values.png
    ├── class_distribution.png
    ├── correlation_heatmap.png
    ├── shap_summary.png
    └── streamlit_app.png
▶️ Run Locally

Install dependencies:

pip install -r requirements.txt

Start Streamlit:

streamlit run app.py

Open:

http://localhost:8501
📚 Key Learnings
Handling real-world missing data
Feature engineering and feature selection
Class imbalance handling using SMOTE
Model comparison and evaluation
Explainable AI using SHAP
End-to-end ML deployment with Streamlit