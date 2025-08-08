import streamlit as st
import joblib
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path

# --- Path Setup ---
BASE_DIR = Path(__file__).parent.parent
MODEL_PATH = BASE_DIR / "models" / "final_pipeline.pkl"
FEATURES_PATH = BASE_DIR / "models" / "feature_list.json"
DATA_PATH = BASE_DIR / "data" / "heart_disease_cleaned.csv"

# --- Model Loading ---
@st.cache_resource
def load_artifacts():
    try:
        pipeline = joblib.load(MODEL_PATH)
        with open(FEATURES_PATH) as f:
            features = json.load(f)
        return pipeline, features
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.stop()

pipeline, FEATURES = load_artifacts()

# --- UI Setup ---
st.title("Heart Disease Risk Prediction")

# --- Input Form ---
with st.form("patient_form"):
    st.header("Patient Information")
    
    # Create dynamic input fields
    input_values = {}
    for feature in FEATURES:
        if feature == 'age':
            input_values[feature] = st.number_input("Age", min_value=20, max_value=100, value=50)
        elif feature == 'trestbps':
            input_values[feature] = st.number_input("Resting BP (mm Hg)", 70, 200, value=120)
        elif feature == 'chol':
            input_values[feature] = st.number_input("Cholesterol (mg/dl)", 100, 600, value=200)
        elif feature == 'thalach':
            input_values[feature] = st.number_input("Max Heart Rate", 60, 220, value=150)
        elif feature == 'sex':
            input_values[feature] = 1 if st.radio("Sex", ["Female", "Male"], index=1) == "Male" else 0
        elif feature == 'cp':
            input_values[feature] = st.selectbox("Chest Pain Type", [0, 1, 2, 3], index=0)
        elif feature == 'exang':
            input_values[feature] = 1 if st.checkbox("Exercise Induced Angina") else 0
        else:
            # Set safe defaults for other features
            if 'thal' in feature:
                input_values[feature] = 3  # Default for thalassemia
            elif 'slope' in feature:
                input_values[feature] = 1  # Default for slope
            else:
                input_values[feature] = 0  # Binary features
    
    submit = st.form_submit_button("Predict Risk")

# --- Prediction ---
if submit:
    try:
        input_data = pd.DataFrame([input_values], columns=FEATURES)
        proba = pipeline.predict_proba(input_data)[0][1]
        risk = "High Risk" if proba >= 0.5 else "Low Risk"
        
        st.subheader(f"Result: {risk}")
        st.metric("Probability", f"{proba*100:.1f}%")
        
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.barh(['Risk'], [proba], color='#ff6b6b' if proba >= 0.5 else '#51cf66')
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(['0%', '50%', '100%'])
        st.pyplot(fig)
        
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        st.write("Debug Info - Input Data:")
        st.dataframe(input_data)

# --- Data Exploration ---
st.header("Data Trends")
try:
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        
        # Convert boolean columns to int if needed
        for col in df.select_dtypes(include='bool'):
            df[col] = df[col].astype(int)
            
        # Only show numeric features for visualization
        numeric_features = [f for f in FEATURES 
                          if f in df.columns and pd.api.types.is_numeric_dtype(df[f])]
        
        if numeric_features:
            selected_feature = st.selectbox("Select Feature", numeric_features)
            
            fig, ax = plt.subplots()
            df[selected_feature].hist(bins=20, ax=ax)
            ax.set_title(f"Distribution of {selected_feature}")
            st.pyplot(fig)
        else:
            st.warning("No numeric features found for visualization")
    else:
        st.warning("Data file not found at: " + str(DATA_PATH))
        
except Exception as e:
    st.warning(f"Data visualization error: {str(e)}")
    st.write("Showing sample distribution instead")
    fig, ax = plt.subplots()
    pd.Series(np.random.normal(size=100)).hist(bins=20, ax=ax)
    ax.set_title("Sample Normal Distribution")
    st.pyplot(fig)