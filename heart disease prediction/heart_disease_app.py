import streamlit as st
import numpy as np
import pickle

# Load model and scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# App title
st.title('💖 Heart Disease Prediction ')

st.write("Fill the details below to predict your heart disease risk:")

# Take inputs
age = st.number_input('Age', min_value=1, max_value=120)
sex = st.selectbox('Sex (0: Female, 1: Male)', [0, 1])
cp = st.selectbox('Chest Pain Type (0-3)', [0, 1, 2, 3])
trestbps = st.number_input('Resting Blood Pressure (mm Hg)', min_value=50, max_value=250)
chol = st.number_input('Cholesterol Level (mg/dl)', min_value=100, max_value=600)
fbs = st.selectbox('Fasting Blood Sugar > 120 mg/dl (1: True, 0: False)', [0, 1])
restecg = st.selectbox('Resting ECG Results (0-2)', [0, 1, 2])
thalach = st.number_input('Max Heart Rate Achieved', min_value=60, max_value=250)
exang = st.selectbox('Exercise Induced Angina (1: Yes, 0: No)', [0, 1])
oldpeak = st.number_input('Oldpeak (ST depression)', min_value=0.0, max_value=10.0, format="%.1f")
slope = st.selectbox('Slope of Peak Exercise (0-2)', [0, 1, 2])
ca = st.selectbox('Number of Major Vessels Colored (0-3)', [0, 1, 2, 3])
thal = st.selectbox('Thalassemia (1 = normal; 2 = fixed defect; 3 = reversible defect)', [1, 2, 3])

# Prediction
if st.button('🔍 Predict Heart Disease'):
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                            thalach, exang, oldpeak, slope, ca, thal]])
    
    scaled_input = scaler.transform(input_data)
    prediction = model.predict(scaled_input)
    probability = model.predict_proba(scaled_input)[0][1] * 100  # probability of class 1 (Heart disease)

    if prediction[0] == 1:
        st.error(f'⚠ Diagnosis: Potential presence of Heart Disease.')
        st.write(f"🩺 **Predicted Risk Score:** {probability:.2f}%")
        st.warning('**Recommended Actions:**')
        st.markdown("""
        - Consult a cardiologist immediately.
        - Adopt a heart-healthy diet (low-fat, low-salt).
        - Exercise regularly (as per doctor advice).
        - Monitor blood pressure and cholesterol levels.
        - Avoid smoking and limit alcohol intake.
        """)
    else:
        st.success(f'✅ Diagnosis: No Heart Disease detected.')
        st.write(f"🩺 **Predicted Risk Score:** {probability:.2f}%")
        st.info('**Health Maintenance Tips:**')
        st.markdown("""
        - Maintain a balanced diet.
        - Regular health screenings.
        - Stay physically active.
        - Manage stress and sleep well.
        """)

