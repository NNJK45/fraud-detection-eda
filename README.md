# Exploratory Data Analysis for Credit Card Fraud Detection

## Project Overview

This project explores a highly imbalanced credit card transaction dataset in order to understand fraud patterns before moving to predictive modeling.

The work focuses on three core goals:

- understand the structure and distribution of the data
- identify the variables most associated with fraudulent transactions
- communicate the findings through clear visualizations and an interactive dashboard

Dataset source: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlgulb/creditcardfraud)

## Business Question

How can bank transaction data be analyzed to detect suspicious fraud patterns and support risk monitoring?

## Tools

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Streamlit
- Scikit-learn

## Current Project Structure

- [eda_credit_fraud.ipynb](C:\Users\Ornella\Documents\PortFolio\DataSciencePortFolio\Exploratory_Data_Analysis_for_Credit_Card_Fraud_Detection\eda_credit_fraud.ipynb): dedicated exploratory analysis notebook
- [modeling_credit_fraud.ipynb](C:\Users\Ornella\Documents\PortFolio\DataSciencePortFolio\Exploratory_Data_Analysis_for_Credit_Card_Fraud_Detection\modeling_credit_fraud.ipynb): separate notebook for feature preparation and baseline models
- [streamlit_app.py](C:\Users\Ornella\Documents\PortFolio\DataSciencePortFolio\Exploratory_Data_Analysis_for_Credit_Card_Fraud_Detection\streamlit_app.py): interactive dashboard for presenting the EDA
- [requirements.txt](C:\Users\Ornella\Documents\PortFolio\DataSciencePortFolio\Exploratory_Data_Analysis_for_Credit_Card_Fraud_Detection\requirements.txt): Python dependencies for the project

## EDA Workflow

The exploratory notebook now follows this logic:

1. Load and inspect the dataset.
2. Check missing values and duplicates.
3. Explore the target imbalance between fraud and non-fraud transactions.
4. Visualize transaction amounts and feature distributions.
5. Study correlations with the target class.
6. Summarize the key fraud signals and business insights.

The modeling notebook then extends the work with:

1. Train/test split with stratification.
2. Feature scaling for appropriate models.
3. Class rebalancing with SMOTE.
4. Baseline comparison across Logistic Regression, Random Forest, and XGBoost.

## Key Insights Already Identified

- The dataset is extremely imbalanced, which makes fraud detection challenging.
- Some PCA-transformed features such as `V17`, `V14`, `V12`, and `V10` appear strongly related to fraudulent behavior.
- Accuracy alone is not sufficient for this problem because it can hide poor fraud detection performance.
- Recall on the fraud class is especially important in a banking context, since missed frauds can translate into direct financial loss.

## What Strengthens The Project

The project is already moving in the right direction because it includes:

- data cleaning
- univariate and multivariate analysis
- class imbalance awareness
- initial business interpretation of the results

## Recommended Next Improvements

To better align the project with a strong EDA portfolio standard, the next improvements should be:

1. Expand the analysis of `Time`, `Amount`, and `Class`.
2. Add more business-oriented interpretations after each chart.
3. Separate the notebook into clearer sections: `Cleaning`, `EDA`, `Insights`, `Modeling`.
4. Use the Streamlit dashboard to present the EDA to non-technical stakeholders.
5. Add evaluation plots such as ROC-AUC and Precision-Recall in the modeling notebook.

## Run The Dashboard

Install the dependencies:

```bash
pip install -r requirements.txt
```

Launch the app:

```bash
streamlit run streamlit_app.py
```

## Portfolio Positioning

This project demonstrates:

- exploratory data analysis on a real-world fraud dataset
- data cleaning and feature understanding
- visual storytelling for business interpretation
- a first interactive presentation layer with Streamlit
