import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Load Model and Dataset ---
@st.cache_resource
def load_artifacts():
    model = joblib.load("mnb_refit.joblib")  # Load your trained Naive Bayes model
    train_data = pd.read_csv("training_data.csv")  # Load dataset to get symptom columns
    symptom_list = train_data.columns[:-1].tolist()  # all columns except 'prognosis'
    return model, symptom_list

model, symptom_list = load_artifacts()

# --- Streamlit Page Setup ---
st.set_page_config(page_title="Disease Prediction", page_icon="🩺", layout="centered")

# --- Title and Description ---
st.title("🩺 Disease Prediction Using Machine Learning")
st.markdown("""
### Developed by Prasanna A., Kanish K S Karan, and Gokul M  
Predict the most likely disease based on selected symptoms using a trained **Multinomial Naive Bayes** model.
""")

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
        # Create binary input vector for symptoms
        input_vector = np.zeros(len(symptom_list))
        for symptom in selected_symptoms:
            index = symptom_list.index(symptom)
            input_vector[index] = 1

        # Predict using trained model
        prediction = model.predict([input_vector])[0]

        # Display result
        st.success(f"### 🧬 Predicted Disease: **{prediction}**")
        st.markdown("This prediction is based on symptom analysis using a trained machine learning model. Please consult a doctor for confirmation.")

# --- Footer ---
st.markdown("---")
st.caption("© 2025 Disease Prediction System | Developed for Educational and Research Purposes Only")
