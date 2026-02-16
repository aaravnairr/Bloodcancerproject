import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Page Configuration
st.set_page_config(
    page_title="Blood Cancer Risk Prediction (Prototype)",
    page_icon="🩸",
    layout="centered"
)

# Title and Introduction
st.title("🩸 Blood Cancer Risk Prediction")
st.markdown("""
This is a **prototype** application demonstrating a Machine Learning model for blood cancer risk assessment based on symptoms.
*Note: This utilizes a synthetic dataset generated on-the-fly.*
""")

# --- 1. DATA GENERATION & MODEL TRAINING ---
@st.cache_resource
def train_model():
    # 1. CREATE A SYNTHETIC DATASET
    # 0 = No/Absent, 1 = Yes/Present
    np.random.seed(42)
    n_samples = 1000

    data = {
        'Persistent_Fatigue': np.random.randint(0, 2, n_samples),
        'Unexplained_Weight_Loss': np.random.randint(0, 2, n_samples),
        'Frequent_Infections': np.random.randint(0, 2, n_samples),
        'Easy_Bruising_Bleeding': np.random.randint(0, 2, n_samples),
        'Night_Sweats': np.random.randint(0, 2, n_samples),
        'Swollen_Lymph_Nodes': np.random.randint(0, 2, n_samples),
        'Bone_Joint_Pain': np.random.randint(0, 2, n_samples)
    }

    df = pd.DataFrame(data)

    # Logic to generate a "Target" (Risk) based on symptoms
    # If a patient has 4 or more symptoms, we label them High Risk (1), else Low Risk (0)
    df['Risk_Label'] = (df.sum(axis=1) >= 4).astype(int)

    # 2. PREPARE THE DATA
    X = df.drop('Risk_Label', axis=1) # The symptoms (Features)
    y = df['Risk_Label']              # The result we want to predict

    # Split data: 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. TRAIN THE MODEL
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 4. EVALUATE THE MODEL
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    return model, accuracy, X.columns

# Train the model
model, accuracy, feature_names = train_model()

# Display Model status
st.sidebar.success("Model Trained Successfully!")
st.sidebar.info(f"Model Accuracy on Test Data: {accuracy * 100:.2f}%")

# --- 2. USER INTERFACE ---
st.header("Patient Assessment")
st.write("Please answer the following questions regarding the patient's symptoms:")

# Create a form
with st.form("risk_assessment_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        p1 = st.radio("Persistent Fatigue?", (0, 1), format_func=lambda x: "Yes" if x == 1 else "No", horizontal=True)
        p2 = st.radio("Unexplained Weight Loss?", (0, 1), format_func=lambda x: "Yes" if x == 1 else "No", horizontal=True)
        p3 = st.radio("Frequent Infections?", (0, 1), format_func=lambda x: "Yes" if x == 1 else "No", horizontal=True)
        p4 = st.radio("Easy Bruising/Bleeding?", (0, 1), format_func=lambda x: "Yes" if x == 1 else "No", horizontal=True)

    with col2:
        p5 = st.radio("Night Sweats?", (0, 1), format_func=lambda x: "Yes" if x == 1 else "No", horizontal=True)
        p6 = st.radio("Swollen Lymph Nodes?", (0, 1), format_func=lambda x: "Yes" if x == 1 else "No", horizontal=True)
        p7 = st.radio("Bone/Joint Pain?", (0, 1), format_func=lambda x: "Yes" if x == 1 else "No", horizontal=True)

    submitted = st.form_submit_button("Analyze Risk", type="primary")

# --- 3. PREDICTION LOGIC ---
if submitted:
    # Create DataFrame for the single new patient
    user_data = pd.DataFrame([[p1, p2, p3, p4, p5, p6, p7]], columns=feature_names)
    
    # Predict
    prediction = model.predict(user_data)[0]
    probability = model.predict_proba(user_data)[0][1]
    
    st.divider()
    st.subheader("Results")
    
    if prediction == 1:
        st.error(f"### ⚠️ HIGH RISK DETECTED")
        st.write(f"**Risk Probability:** {probability * 100:.2f}%")
        st.warning("**Recommendation:** Consult a specialist immediately.")
    else:
        st.success(f"### ✅ LOW RISK")
        st.write(f"**Risk Probability:** {probability * 100:.2f}%")
        st.info("**Recommendation:** Continue regular checkups.")
    
    # Explain logic based on symptom count (since that's how the synthetic data was generated)
    symptom_count = sum([p1, p2, p3, p4, p5, p6, p7])
    st.caption(f"Number of reported symptoms: {symptom_count}")
