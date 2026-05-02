import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.title("🏦 Bankruptcy Prediction Dashboard")

# Load Dataset
@st.cache_data
def load_data():
    path = os.path.join(BASE_DIR, "Bankruptcy-Prevention.xlsx")
    data = pd.read_excel(path, sheet_name="bankruptcy-prevention")
    data.columns = data.columns.str.strip()
    return data

df = load_data()

st.subheader("Dataset Preview")
st.write(df.head())

st.subheader("Bottom 5 Rows:\n")
st.write(df.tail())

# Dataset info
st.subheader("Dataset Information")
st.write("Shape:", df.shape)
st.write("Data Types")
st.write(df.dtypes)

st.subheader("Duplicate Values")
st.write(df.duplicated().sum())

# Missing values
st.subheader("Missing Values")
st.write(df.isnull().sum())

# -----------------------------
# Visualization
# -----------------------------

st.subheader("Class Distribution")

fig, ax = plt.subplots()
sns.countplot(x='class', data=df, ax=ax)
st.pyplot(fig)


# Feature vs class plots
st.subheader("Feature vs Class Distribution")

for col in df.columns[:-1]:
    fig, ax = plt.subplots()
    sns.countplot(x=col, hue='class', data=df, ax=ax)
    ax.set_title(f"{col} vs Class")
    st.pyplot(fig)


# Correlation Heatmap
st.subheader("Correlation Heatmap")

numeric_df = df.select_dtypes(include=[np.number])

if numeric_df.shape[1] > 1:
    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)


# -----------------------------
# Data Encoding & Model Training
# -----------------------------

@st.cache_resource
def train_all_models(_df):
    df_encoded = _df.copy()
    # Fix: use a separate LabelEncoder per column so each can be reproduced
    encoders = {}
    for col in df_encoded.columns:
        encoders[col] = LabelEncoder()
        df_encoded[col] = encoders[col].fit_transform(df_encoded[col])

    X = df_encoded.drop('class', axis=1)
    y = df_encoded['class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(probability=True),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = accuracy_score(y_test, pred)

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    return rf, X, X_train, X_test, y_train, y_test, results

rf, X, X_train, X_test, y_train, y_test, results = train_all_models(df)

st.subheader("Model Accuracy Comparison")
st.write(results)

pred = rf.predict(X_test)

accuracy = accuracy_score(y_test, pred)

st.subheader("Model Accuracy")
st.success(f"Random Forest Accuracy: {accuracy:.4f}")


st.subheader("Classification Report (Scores)")

report = classification_report(y_test, pred, output_dict=True)

report_df = pd.DataFrame(report).transpose()

st.dataframe(report_df)

# -----------------------------
# Confusion Matrix
# -----------------------------

st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d", ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)

# -----------------------------
# Feature Importance
# -----------------------------

st.subheader("Feature Importance")

importance = rf.feature_importances_
features = X.columns

fig, ax = plt.subplots()
sns.barplot(x=importance, y=features, ax=ax)
ax.set_title("Feature Importance (Random Forest)")
st.pyplot(fig)

# Save model
joblib.dump(rf, os.path.join(BASE_DIR, "bankruptcy_model.pkl"))
st.success("Random Forest model saved successfully!")
