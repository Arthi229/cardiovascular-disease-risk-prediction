# Cardiovascular Disease Risk Prediction Using Machine Learning and Data Analytics

## Project Overview

This project focuses on developing a machine learning-based system for cardiovascular disease risk prediction using clinical and demographic patient data.

The project applies data science and machine learning techniques to analyze patient characteristics, identify important features, train classification models, compare their performance, and generate cardiovascular disease risk predictions.

## Objectives

- Analyze and understand cardiovascular disease-related patient data.
- Perform data cleaning and preprocessing.
- Conduct exploratory data analysis and visualization.
- Identify relationships between clinical features and cardiovascular disease.
- Train multiple machine learning classification models.
- Compare model performance using different evaluation metrics.
- Perform cross-validation and hyperparameter tuning.
- Identify important features influencing model predictions.
- Develop a final machine learning model for cardiovascular disease risk prediction.

## Dataset

The dataset contains patient-related clinical features used to predict the presence of cardiovascular disease.

### Main Features

- Age
- Sex
- Chest Pain Type
- Resting Blood Pressure
- Cholesterol
- Fasting Blood Sugar
- Resting ECG
- Maximum Heart Rate
- Exercise-Induced Angina
- Oldpeak
- Slope
- Number of Major Vessels
- Thalassemia

### Target Variable

`target`

- `0` — No cardiovascular disease
- `1` — Cardiovascular disease

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Machine Learning Models

The following classification algorithms were implemented and compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors
5. Support Vector Machine

Random Forest hyperparameters were further optimized using GridSearchCV.

## Data Science Workflow

```text
Dataset
   ↓
Data Loading
   ↓
Data Cleaning
   ↓
Duplicate Removal
   ↓
Exploratory Data Analysis
   ↓
Data Visualization
   ↓
Correlation Analysis
   ↓
Feature Preparation
   ↓
Train-Test Split
   ↓
Feature Scaling
   ↓
Machine Learning Models
   ↓
Model Comparison
   ↓
Cross-Validation
   ↓
Hyperparameter Tuning
   ↓
Final Model
   ↓
Model Evaluation
   ↓
Feature Importance
   ↓
Risk Prediction
