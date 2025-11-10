import streamlit as st
import pickle
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Diabetes Risk Predictor", 
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        height: 3em;
        border-radius: 10px;
        font-size: 18px;
        font-weight: bold;
        border: none;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #FF6B6B;
        box-shadow: 0 6px 8px rgba(0, 0, 0, 0.15);
        transform: translateY(-2px);
    }
    div[data-testid="stMetricValue"] {
        font-size: 28px;
    }
    .info-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    h1 {
        color: #FF4B4B;
        text-align: center;
        padding: 1rem 0;
    }
    h2 {
        color: #262730;
        border-bottom: 2px solid #FF4B4B;
        padding-bottom: 10px;
    }
    h3 {
        color: #FF4B4B;
    }
    </style>
    """, unsafe_allow_html=True)

# Load model and scaler
model = pickle.load(open('diabetes_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Header
st.title("🩺 Diabetes Risk Prediction System")
st.markdown("""
    <div style='text-align: center; padding: 10px; background-color: #f0f2f6; border-radius: 10px; margin-bottom: 20px;'>
        <p style='font-size: 18px; margin: 0;'>
            AI-powered health assessment tool to evaluate your diabetes risk based on clinical indicators
        </p>
    </div>
    """, unsafe_allow_html=True)

# Define input feature names (must match dataset order)
columns = [
    'HighBP','HighChol','CholCheck','BMI','Smoker','Stroke',
    'HeartDiseaseorAttack','PhysActivity','Fruits','Veggies',
    'HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','GenHlth',
    'MentHlth','PhysHlth','DiffWalk','Sex','Age','Education','Income'
]

# Sidebar for information
with st.sidebar:
    st.header("ℹ️ About This Tool")
    st.markdown("""
    This application uses machine learning to predict diabetes risk based on health indicators from the BRFSS 2015 dataset.
    
    **How to use:**
    1. Fill in your health information
    2. Click the Predict button
    3. View your risk assessment
    4. Explore feature explanations
    
    **Disclaimer:** This tool is for educational purposes only and should not replace professional medical advice.
    """)
    
    st.header("📊 Risk Factors")
    st.markdown("""
    Key indicators evaluated:
    - Blood pressure & cholesterol
    - Body Mass Index (BMI)
    - Physical activity levels
    - General health status
    - Age and lifestyle factors
    """)

# Create user input fields
st.header("📋 Health Assessment Form")
st.markdown("Please provide accurate information for the best prediction results.")

# Create tabs for better organization
tab1, tab2, tab3 = st.tabs(["👤 Demographics", "🏥 Medical History", "🏃 Lifestyle"])

with tab1:
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.slider("Age (Years)", 18, 80, 30, help="Your current age")
        sex = st.selectbox("Sex", ["Male", "Female"], help="Biological sex")
        
    with col2:
        education = st.slider("Education Level", 1, 6, 4, 
                            help="1=Elementary, 6=College Graduate")
        income = st.slider("Income Level", 1, 8, 4,
                         help="1=Less than $10k, 8=More than $75k")
    
    with col3:
        bmi = st.slider("Body Mass Index (BMI)", 10.0, 60.0, 25.0,
                       help="BMI = weight(kg) / height(m)²")

with tab2:
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Cardiovascular Health")
        highbp = st.radio("High Blood Pressure?", [0, 1], 
                         format_func=lambda x: "No" if x == 0 else "Yes",
                         horizontal=True)
        highchol = st.radio("High Cholesterol?", [0, 1],
                           format_func=lambda x: "No" if x == 0 else "Yes",
                           horizontal=True)
        
        st.markdown("#### General Health")
        genhlth = st.select_slider("General Health", 
                                   options=[1, 2, 3, 4, 5],
                                   value=3,
                                   format_func=lambda x: ["Excellent", "Very Good", "Good", "Fair", "Poor"][x-1])
    
    with col2:
        st.markdown("#### Recent Health Issues (Days in past 30)")
        menthlth = st.slider("Mental Health (bad days)", 0, 30, 0,
                            help="Days when mental health was not good")
        physhlth = st.slider("Physical Health (bad days)", 0, 30, 0,
                            help="Days when physical health was not good")

with tab3:
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("#### Physical Activity")
        physactivity = st.radio("Physically Active?", [0, 1],
                               format_func=lambda x: "No" if x == 0 else "Yes",
                               horizontal=True,
                               help="Regular physical activity in past 30 days")
    
    with col2:
        st.markdown("#### Diet")
        fruits = st.radio("Eat Fruits Daily?", [0, 1],
                         format_func=lambda x: "No" if x == 0 else "Yes",
                         horizontal=True)
        veggies = st.radio("Eat Vegetables Daily?", [0, 1],
                          format_func=lambda x: "No" if x == 0 else "Yes",
                          horizontal=True)
    
    with col3:
        st.markdown("#### Other Habits")
        smoker = st.radio("Smoker?", [0, 1],
                         format_func=lambda x: "No" if x == 0 else "Yes",
                         horizontal=True,
                         help="Have you smoked at least 100 cigarettes?")

# Fixed or default variables
cholcheck = 1
stroke = 0
heartdisease = 0
hvyalcohol = 0
anyhealthcare = 1
nodoccost = 0
diffwalk = 0
sex_val = 1 if sex == "Male" else 0

# Prepare input in correct column order
input_data = pd.DataFrame([[
    highbp, highchol, cholcheck, bmi, smoker, stroke,
    heartdisease, physactivity, fruits, veggies,
    hvyalcohol, anyhealthcare, nodoccost, genhlth,
    menthlth, physhlth, diffwalk, sex_val, age, education, income
]], columns=columns)

# Scale input
input_scaled = scaler.transform(input_data)

# Predict Button with better spacing
st.markdown("<br>", unsafe_allow_html=True)
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button("🔍 Analyze Diabetes Risk", use_container_width=True)

if predict_button:
    with st.spinner("Analyzing your health data..."):
        pred = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0][1] if hasattr(model, "predict_proba") else None
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Display results in a more visual way
    if pred == 1:
        st.error("### ⚠️ High Diabetes Risk Detected")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Risk Level", "HIGH", delta="⚠️")
        with col2:
            st.metric("Confidence Score", f"{prob:.1%}" if prob else "N/A")
        with col3:
            st.metric("Recommendation", "Consult Doctor")
        
        st.markdown("""
        <div class='info-box'>
            <strong>⚠️ Important:</strong> Your health indicators suggest an elevated risk for diabetes. 
            We strongly recommend consulting with a healthcare professional for proper evaluation and guidance.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.success("### ✅ Low Diabetes Risk")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Risk Level", "LOW", delta="✅")
        with col2:
            st.metric("Confidence Score", f"{(1-prob):.1%}" if prob else "N/A")
        with col3:
            st.metric("Status", "Healthy Range")
        
        st.markdown("""
        <div class='info-box'>
            <strong>✅ Good News:</strong> Your health indicators suggest a lower risk for diabetes. 
            Continue maintaining a healthy lifestyle with regular exercise and balanced nutrition.
        </div>
        """, unsafe_allow_html=True)
    
    # Add SHAP explanation
    st.markdown("<br>", unsafe_allow_html=True)
    st.header("� AI Model Explanation")
    st.markdown("Understanding how different health factors influenced this prediction:")
    
    with st.spinner("Generating feature explanations..."):
        try:
            # Create SHAP explainer for Logistic Regression
            # Use LinearExplainer for linear models or Explainer as universal option
            explainer = shap.LinearExplainer(model, input_scaled, feature_names=columns)
            shap_values = explainer.shap_values(input_scaled)
            
            # For binary classification with LinearExplainer, shap_values is typically an array
            # Get the base value
            base_value = explainer.expected_value
            
            # If shap_values is a list (for multi-class), use the positive class
            if isinstance(shap_values, list):
                shap_values_to_plot = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            else:
                shap_values_to_plot = shap_values
            
            # Handle base_value if it's an array
            if isinstance(base_value, (list, np.ndarray)):
                base_value = base_value[1] if len(base_value) > 1 else base_value[0]
            
            # Create two columns for visualizations
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 Waterfall Plot")
                st.markdown("*Shows how each feature pushes the prediction higher or lower*")
                fig, ax = plt.subplots(figsize=(10, 8))
                shap.waterfall_plot(
                    shap.Explanation(
                        values=shap_values_to_plot[0],
                        base_values=base_value,
                        data=input_data.values[0],
                        feature_names=columns
                    ),
                    show=False
                )
                st.pyplot(fig)
                plt.close()
            
            with col2:
                st.subheader("📈 Feature Importance")
                st.markdown("*Most influential factors for your prediction*")
                fig2, ax2 = plt.subplots(figsize=(10, 8))
                shap.plots.bar(
                    shap.Explanation(
                        values=shap_values_to_plot[0],
                        base_values=base_value,
                        data=input_data.values[0],
                        feature_names=columns
                    ),
                    show=False
                )
                st.pyplot(fig2)
                plt.close()
            
            # Add explanation
            st.markdown("""
            <div class='info-box'>
                <strong>💡 How to interpret:</strong>
                <ul>
                    <li><strong>Red bars/values:</strong> Factors that increase diabetes risk</li>
                    <li><strong>Blue bars/values:</strong> Factors that decrease diabetes risk</li>
                    <li><strong>Bar length:</strong> Indicates the strength of each factor's influence</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
        except Exception as e:
            st.warning(f"⚠️ Could not generate SHAP explanation: {str(e)}")
            st.info("Tip: Make sure the model and data are compatible.")

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p><strong>Disclaimer:</strong> This is an educational AI tool and should not replace professional medical advice.</p>
        <p>Always consult with healthcare professionals for accurate diagnosis and treatment.</p>
        <p style='margin-top: 10px;'><em>Powered by Machine Learning • BRFSS 2015 Dataset</em></p>
    </div>
    """, unsafe_allow_html=True)
