# ------------------------------------------------------------
# Streamlit App: Disease Prediction Through ML Algorithms
# Developed by: Prasanna A., Kanish K S Karan, and Gokul M
# ------------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Load Model and Dataset ---
@st.cache_resource
def load_artifacts():
    # Load trained Multinomial Naive Bayes model
    model = joblib.load("mnb_refit.joblib")
    
    # Load training data
    df = pd.read_csv("training_data.csv")
    
    # Drop any unnamed or target columns (keep only features)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    if 'prognosis' in df.columns:
        symptom_list = df.drop('prognosis', axis=1).columns.tolist()
    else:
        symptom_list = df.columns.tolist()

    return model, symptom_list

model, symptom_list = load_artifacts()

# --- Streamlit Page Setup ---
st.set_page_config(page_title="Disease Prediction", page_icon="🩺", layout="centered")

# --- Title and Description ---
st.title("🩺 Disease Prediction Using Machine Learning")

# --- Symptom Input Section ---
st.subheader("Select Your Symptoms")
selected_symptoms = st.multiselect(
    "Choose the symptoms you are experiencing:",
    options=symptom_list
)

# --- Predict Button ---
if st.button("🔍 Predict Disease"):
    if not selected_symptoms:
        st.warning("Please select at least one symptom to get a prediction.")
    else:
        # Create input vector of 0s and 1s for symptom presence
        input_vector = np.zeros(len(symptom_list))
        for symptom in selected_symptoms:
            index = symptom_list.index(symptom)
            input_vector[index] = 1

        # Ensure correct shape (reshape for 132 features)
        input_vector = np.array(input_vector).reshape(1, -1)

        # Predict using trained model
        prediction = model.predict(input_vector)[0]

        # Display result
        st.success(f"### 🧬 Predicted Disease: **{prediction}**")
        st.markdown("This prediction is based on symptom analysis using a trained machine learning model. Please consult a doctor for confirmation.")

# --- Footer ---
st.markdown("---")
st.caption("© 2025 Disease Prediction System | Developed for Educational and Research Purposes Only")
