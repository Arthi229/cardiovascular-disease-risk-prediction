#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

import warnings
warnings.filterwarnings("ignore")


# In[3]:


df = pd.read_csv(r"C:\Users\acer\Downloads\cleaned_merged_heart_dataset.csv")

df.head()


# In[4]:


print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])


# In[5]:


df.info()


# In[6]:


df.describe()


# In[7]:


print(df.columns)


# In[8]:


df.isnull().sum()


# In[9]:


print("Total missing values:", df.isnull().sum().sum())


# In[10]:


print("Number of duplicate rows:", df.duplicated().sum())


# In[11]:


df = df.drop_duplicates()

print("Dataset shape after removing duplicates:", df.shape)


# In[12]:


print(df["target"].value_counts())


# In[13]:


plt.figure(figsize=(6, 4))

sns.countplot(x="target", data=df)

plt.title("Distribution of Cardiovascular Disease")
plt.xlabel("Target")
plt.ylabel("Number of Patients")

plt.show()


# In[14]:


target_percentage = df["target"].value_counts(normalize=True) * 100

print(target_percentage)


# In[15]:


plt.figure(figsize=(8, 5))

sns.histplot(data=df, x="age", bins=20, kde=True)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Patients")

plt.show()


# In[16]:


plt.figure(figsize=(8, 5))

sns.histplot(data=df, x="chol", bins=25, kde=True)

plt.title("Cholesterol Distribution")
plt.xlabel("Cholesterol")
plt.ylabel("Frequency")

plt.show()


# In[17]:


plt.figure(figsize=(8, 5))

sns.histplot(data=df, x="trestbps", bins=25, kde=True)

plt.title("Resting Blood Pressure Distribution")
plt.xlabel("Resting Blood Pressure")
plt.ylabel("Frequency")

plt.show()


# In[18]:


plt.figure(figsize=(12, 8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Matrix")

plt.show()


# In[19]:


plt.figure(figsize=(8, 5))

sns.boxplot(x="target", y="age", data=df)

plt.title("Age Distribution by Cardiovascular Disease Status")
plt.xlabel("Cardiovascular Disease")
plt.ylabel("Age")

plt.show()


# In[20]:


plt.figure(figsize=(8, 5))

sns.boxplot(x="target", y="chol", data=df)

plt.title("Cholesterol by Cardiovascular Disease Status")
plt.xlabel("Cardiovascular Disease")
plt.ylabel("Cholesterol")

plt.show()


# In[21]:


plt.figure(figsize=(8, 5))

sns.boxplot(x="target", y="thalachh", data=df)

plt.title("Maximum Heart Rate by Disease Status")
plt.xlabel("Cardiovascular Disease")
plt.ylabel("Maximum Heart Rate")

plt.show()


# In[22]:


X = df.drop("target", axis=1)

y = df["target"]


# In[23]:


print("Features shape:", X.shape)
print("Target shape:", y.shape)


# In[24]:


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# In[25]:


scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# In[26]:


logistic_model = LogisticRegression(random_state=42)

logistic_model.fit(X_train_scaled, y_train)

y_pred_lr = logistic_model.predict(X_test_scaled)

y_prob_lr = logistic_model.predict_proba(X_test_scaled)[:, 1]


# In[27]:


print("Logistic Regression")
print("--------------------")

print("Accuracy:",
      accuracy_score(y_test, y_pred_lr))

print("Precision:",
      precision_score(y_test, y_pred_lr))

print("Recall:",
      recall_score(y_test, y_pred_lr))

print("F1 Score:",
      f1_score(y_test, y_pred_lr))

print("ROC-AUC:",
      roc_auc_score(y_test, y_prob_lr))


# In[28]:


decision_tree = DecisionTreeClassifier(
    random_state=42,
    max_depth=5
)

decision_tree.fit(X_train, y_train)

y_pred_dt = decision_tree.predict(X_test)

y_prob_dt = decision_tree.predict_proba(X_test)[:, 1]


# In[29]:


print("Decision Tree")
print("--------------------")

print("Accuracy:",
      accuracy_score(y_test, y_pred_dt))

print("Precision:",
      precision_score(y_test, y_pred_dt))

print("Recall:",
      recall_score(y_test, y_pred_dt))

print("F1 Score:",
      f1_score(y_test, y_pred_dt))

print("ROC-AUC:",
      roc_auc_score(y_test, y_prob_dt))


# In[30]:


random_forest = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

random_forest.fit(X_train, y_train)

y_pred_rf = random_forest.predict(X_test)

y_prob_rf = random_forest.predict_proba(X_test)[:, 1]


# In[31]:


print("Random Forest")
print("--------------------")

print("Accuracy:",
      accuracy_score(y_test, y_pred_rf))

print("Precision:",
      precision_score(y_test, y_pred_rf))

print("Recall:",
      recall_score(y_test, y_pred_rf))

print("F1 Score:",
      f1_score(y_test, y_pred_rf))

print("ROC-AUC:",
      roc_auc_score(y_test, y_prob_rf))


# In[32]:


knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train_scaled, y_train)

y_pred_knn = knn.predict(X_test_scaled)

y_prob_knn = knn.predict_proba(X_test_scaled)[:, 1]


# In[33]:


print("K-Nearest Neighbors")
print("--------------------")

print("Accuracy:",
      accuracy_score(y_test, y_pred_knn))

print("Precision:",
      precision_score(y_test, y_pred_knn))

print("Recall:",
      recall_score(y_test, y_pred_knn))

print("F1 Score:",
      f1_score(y_test, y_pred_knn))

print("ROC-AUC:",
      roc_auc_score(y_test, y_prob_knn))


# In[34]:


svm_model = SVC(
    probability=True,
    random_state=42
)

svm_model.fit(X_train_scaled, y_train)

y_pred_svm = svm_model.predict(X_test_scaled)

y_prob_svm = svm_model.predict_proba(X_test_scaled)[:, 1]


# In[35]:


print("Support Vector Machine")
print("--------------------")

print("Accuracy:",
      accuracy_score(y_test, y_pred_svm))

print("Precision:",
      precision_score(y_test, y_pred_svm))

print("Recall:",
      recall_score(y_test, y_pred_svm))

print("F1 Score:",
      f1_score(y_test, y_pred_svm))

print("ROC-AUC:",
      roc_auc_score(y_test, y_prob_svm))


# In[36]:


results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "KNN",
        "SVM"
    ],

    "Accuracy": [
        accuracy_score(y_test, y_pred_lr),
        accuracy_score(y_test, y_pred_dt),
        accuracy_score(y_test, y_pred_rf),
        accuracy_score(y_test, y_pred_knn),
        accuracy_score(y_test, y_pred_svm)
    ],

    "Precision": [
        precision_score(y_test, y_pred_lr),
        precision_score(y_test, y_pred_dt),
        precision_score(y_test, y_pred_rf),
        precision_score(y_test, y_pred_knn),
        precision_score(y_test, y_pred_svm)
    ],

    "Recall": [
        recall_score(y_test, y_pred_lr),
        recall_score(y_test, y_pred_dt),
        recall_score(y_test, y_pred_rf),
        recall_score(y_test, y_pred_knn),
        recall_score(y_test, y_pred_svm)
    ],

    "F1 Score": [
        f1_score(y_test, y_pred_lr),
        f1_score(y_test, y_pred_dt),
        f1_score(y_test, y_pred_rf),
        f1_score(y_test, y_pred_knn),
        f1_score(y_test, y_pred_svm)
    ],

    "ROC-AUC": [
        roc_auc_score(y_test, y_prob_lr),
        roc_auc_score(y_test, y_prob_dt),
        roc_auc_score(y_test, y_prob_rf),
        roc_auc_score(y_test, y_prob_knn),
        roc_auc_score(y_test, y_prob_svm)
    ]
})

results


# In[37]:


plt.figure(figsize=(10, 6))

sns.barplot(
    data=results,
    x="Model",
    y="Accuracy"
)

plt.title("Machine Learning Model Accuracy Comparison")
plt.xticks(rotation=20)
plt.ylim(0, 1)

plt.show()


# In[38]:


cm = confusion_matrix(y_test, y_pred_rf)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()


# In[39]:


print(classification_report(
    y_test,
    y_pred_rf
))


# In[40]:


fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
fpr_dt, tpr_dt, _ = roc_curve(y_test, y_prob_dt)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
fpr_knn, tpr_knn, _ = roc_curve(y_test, y_prob_knn)
fpr_svm, tpr_svm, _ = roc_curve(y_test, y_prob_svm)

plt.figure(figsize=(9, 6))

plt.plot(
    fpr_lr,
    tpr_lr,
    label="Logistic Regression"
)

plt.plot(
    fpr_dt,
    tpr_dt,
    label="Decision Tree"
)

plt.plot(
    fpr_rf,
    tpr_rf,
    label="Random Forest"
)

plt.plot(
    fpr_knn,
    tpr_knn,
    label="KNN"
)

plt.plot(
    fpr_svm,
    tpr_svm,
    label="SVM"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve Comparison")

plt.legend()

plt.show()


# In[41]:


feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": random_forest.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

feature_importance


# In[42]:


plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest Feature Importance")

plt.show()


# In[43]:


def predict_cardiovascular_risk(
    age,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalachh,
    exang,
    oldpeak,
    slope,
    ca,
    thal
):

    patient = pd.DataFrame([[
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalachh,
        exang,
        oldpeak,
        slope,
        ca,
        thal
    ]], columns=X.columns)

    patient_scaled = scaler.transform(patient)

    prediction = logistic_model.predict(patient_scaled)[0]
    probability = logistic_model.predict_proba(patient_scaled)[0][1]

    if prediction == 1:
        result = "Higher predicted cardiovascular disease risk"
    else:
        result = "Lower predicted cardiovascular disease risk"

    print("Prediction:", result)
    print("Estimated probability:", round(probability * 100, 2), "%")


# In[44]:


predict_cardiovascular_risk(
    age=55,
    sex=1,
    cp=2,
    trestbps=140,
    chol=250,
    fbs=0,
    restecg=1,
    thalachh=150,
    exang=0,
    oldpeak=1.2,
    slope=1,
    ca=0,
    thal=2
)


# In[45]:


import joblib

joblib.dump(
    random_forest,
    "cardiovascular_disease_random_forest.pkl"
)

joblib.dump(
    scaler,
    "cardiovascular_scaler.pkl"
)

print("Model saved successfully.")


# In[47]:


from sklearn.model_selection import cross_val_score, StratifiedKFold


# In[48]:


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# In[49]:


lr_cv = cross_val_score(
    logistic_model,
    X_train_scaled,
    y_train,
    cv=cv,
    scoring="accuracy"
)

print("Logistic Regression CV Accuracy:")
print(lr_cv)
print("Mean:", lr_cv.mean())


# In[50]:


rf_cv = cross_val_score(
    random_forest,
    X_train,
    y_train,
    cv=cv,
    scoring="accuracy"
)

print("Random Forest CV Accuracy:")
print(rf_cv)
print("Mean:", rf_cv.mean())


# In[51]:


svm_cv = cross_val_score(
    svm_model,
    X_train_scaled,
    y_train,
    cv=cv,
    scoring="accuracy"
)

print("SVM CV Accuracy:")
print(svm_cv)
print("Mean:", svm_cv.mean())


# In[52]:


cv_results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "SVM"
    ],
    "Mean CV Accuracy": [
        lr_cv.mean(),
        rf_cv.mean(),
        svm_cv.mean()
    ]
})

cv_results


# In[53]:


plt.figure(figsize=(8, 5))

sns.barplot(
    data=cv_results,
    x="Model",
    y="Mean CV Accuracy"
)

plt.title("Cross-Validation Accuracy Comparison")
plt.ylabel("Mean Accuracy")
plt.xlabel("Model")
plt.ylim(0, 1)

plt.show()


# In[54]:


from sklearn.model_selection import GridSearchCV


# In[55]:


param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 5, 10, 15],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}


# In[56]:


grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)


# In[57]:


print("Best Parameters:")
print(grid_search.best_params_)


# In[58]:


print("Best Cross-Validation ROC-AUC:")
print(grid_search.best_score_)


# In[59]:


best_rf = grid_search.best_estimator_

print(best_rf)


# In[60]:


y_pred_best = best_rf.predict(X_test)

y_prob_best = best_rf.predict_proba(X_test)[:, 1]


# In[61]:


print("Tuned Random Forest Performance")
print("--------------------------------")

print("Accuracy:",
      accuracy_score(y_test, y_pred_best))

print("Precision:",
      precision_score(y_test, y_pred_best))

print("Recall:",
      recall_score(y_test, y_pred_best))

print("F1 Score:",
      f1_score(y_test, y_pred_best))

print("ROC-AUC:",
      roc_auc_score(y_test, y_prob_best))


# In[62]:


comparison = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ],

    "Original Random Forest": [
        accuracy_score(y_test, y_pred_rf),
        precision_score(y_test, y_pred_rf),
        recall_score(y_test, y_pred_rf),
        f1_score(y_test, y_pred_rf),
        roc_auc_score(y_test, y_prob_rf)
    ],

    "Tuned Random Forest": [
        accuracy_score(y_test, y_pred_best),
        precision_score(y_test, y_pred_best),
        recall_score(y_test, y_pred_best),
        f1_score(y_test, y_pred_best),
        roc_auc_score(y_test, y_prob_best)
    ]
})

comparison


# In[63]:


cm = confusion_matrix(y_test, y_pred_best)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix - Tuned Random Forest")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.show()


# In[64]:


print(
    classification_report(
        y_test,
        y_pred_best,
        target_names=[
            "No Cardiovascular Disease",
            "Cardiovascular Disease"
        ]
    )
)


# In[65]:


fpr, tpr, thresholds = roc_curve(
    y_test,
    y_prob_best
)

auc_score = roc_auc_score(
    y_test,
    y_prob_best
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {auc_score:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve - Cardiovascular Disease Prediction")

plt.legend()

plt.show()


# In[66]:


final_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_rf.feature_importances_
})

final_importance = final_importance.sort_values(
    by="Importance",
    ascending=False
)

final_importance


# In[67]:


plt.figure(figsize=(10, 6))

sns.barplot(
    data=final_importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance - Tuned Random Forest")

plt.xlabel("Importance")
plt.ylabel("Feature")

plt.show()


# In[68]:


final_results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "KNN",
        "SVM",
        "Tuned Random Forest"
    ],

    "Accuracy": [
        accuracy_score(y_test, y_pred_lr),
        accuracy_score(y_test, y_pred_dt),
        accuracy_score(y_test, y_pred_rf),
        accuracy_score(y_test, y_pred_knn),
        accuracy_score(y_test, y_pred_svm),
        accuracy_score(y_test, y_pred_best)
    ],

    "Precision": [
        precision_score(y_test, y_pred_lr),
        precision_score(y_test, y_pred_dt),
        precision_score(y_test, y_pred_rf),
        precision_score(y_test, y_pred_knn),
        precision_score(y_test, y_pred_svm),
        precision_score(y_test, y_pred_best)
    ],

    "Recall": [
        recall_score(y_test, y_pred_lr),
        recall_score(y_test, y_pred_dt),
        recall_score(y_test, y_pred_rf),
        recall_score(y_test, y_pred_knn),
        recall_score(y_test, y_pred_svm),
        recall_score(y_test, y_pred_best)
    ],

    "F1 Score": [
        f1_score(y_test, y_pred_lr),
        f1_score(y_test, y_pred_dt),
        f1_score(y_test, y_pred_rf),
        f1_score(y_test, y_pred_knn),
        f1_score(y_test, y_pred_svm),
        f1_score(y_test, y_pred_best)
    ],

    "ROC-AUC": [
        roc_auc_score(y_test, y_prob_lr),
        roc_auc_score(y_test, y_prob_dt),
        roc_auc_score(y_test, y_prob_rf),
        roc_auc_score(y_test, y_prob_knn),
        roc_auc_score(y_test, y_prob_svm),
        roc_auc_score(y_test, y_prob_best)
    ]
})

final_results.sort_values(
    by="ROC-AUC",
    ascending=False
)


# In[69]:


plt.figure(figsize=(11, 6))

sns.barplot(
    data=final_results,
    x="Model",
    y="ROC-AUC"
)

plt.title("Final Model Comparison Using ROC-AUC")
plt.xlabel("Machine Learning Model")
plt.ylabel("ROC-AUC")

plt.xticks(rotation=25)
plt.ylim(0, 1)

plt.show()


# In[70]:


import joblib

joblib.dump(
    best_rf,
    "cardiovascular_disease_prediction_model.pkl"
)

print("Final model saved successfully!")


# In[71]:


def predict_cardiovascular_risk(
    age,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalachh,
    exang,
    oldpeak,
    slope,
    ca,
    thal
):

    patient = pd.DataFrame([[
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalachh,
        exang,
        oldpeak,
        slope,
        ca,
        thal
    ]], columns=X.columns)

    prediction = best_rf.predict(patient)[0]

    probability = best_rf.predict_proba(patient)[0][1]

    if prediction == 1:
        result = "Higher predicted cardiovascular disease risk"
    else:
        result = "Lower predicted cardiovascular disease risk"

    print("Prediction:", result)
    print("Estimated probability:", round(probability * 100, 2), "%")



# In[72]:


predict_cardiovascular_risk(
    age=55,
    sex=1,
    cp=2,
    trestbps=140,
    chol=250,
    fbs=0,
    restecg=1,
    thalachh=150,
    exang=0,
    oldpeak=1.2,
    slope=1,
    ca=0,
    thal=2
)


# In[73]:


joblib.dump(
    list(X.columns),
    "cardiovascular_feature_names.pkl"
)

print("Feature names saved successfully!")


# In[74]:


final_results.sort_values(
    by="ROC-AUC",
    ascending=False
)


# In[ ]:




