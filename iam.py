import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import time

# --- 1. Page Configuration & Theme ---
st.set_page_config(
    page_title="RetailPulse AI | Sales Forecaster",
    page_icon="📈",
    layout="wide"
)

# Custom CSS for a professional look
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { border: 1px solid #e1e4e8; padding: 15px; border-radius: 10px; background-color: white; }
    footer {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)

# --- 2. Model Loading ---
@st.cache_resource
def load_prediction_model():
    try:
        # Aapki file ka wahi naam jo joblib.dump mein rakha tha
        model = joblib.load('sales_model.sav')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_prediction_model()

# --- 3. Sidebar Navigation ---
with st.sidebar:
    st.title("📊 RetailPulse AI")
    st.markdown("---")
    app_mode = st.radio("Navigate to:", ["🏠 Home & Workflow", "📈 Model Insights", "🔮 Sales Predictor"])
    st.markdown("---")
    st.info("Built for Walmart Weekly Sales Forecasting.")

# --- 4. TAB 1: HOME & WORKFLOW ---
if app_mode == "🏠 Home & Workflow":
    st.title("Retail Sales Forecasting Project")
    st.subheader("Welcome! This app predicts future sales using Machine Learning.")
    
    col1, col2 = st.columns()
    with col1:
        st.markdown("""
        ### 🛠 Project Stages:
        * **Data Cleaning:** Handled missing timestamps and outliers.
        * **Feature Engineering:** Created **Lag Features** and **Rolling Means** to help the model see past trends.
        * **Model Selection:** Utilized a Regression model (Random Forest/Linear) trained on historical Walmart data.
        * **Verification:** Used Residual Analysis to ensure unbiased predictions.
        
        ### 📑 Instructions:
        Use the **Sales Predictor** tab to input data manually or upload a CSV file to get immediate forecasts for the upcoming week.
        """)
    with col2:
        st.image("https://cdn-icons-png.flaticon.com/512/3081/3081559.png", caption="Smart Retail Analytics")

# --- 5. TAB 2: MODEL INSIGHTS (GRAPHS) ---
elif app_mode == "📈 Model Insights":
    st.title("Performance & Accuracy Metrics")
    
    tab_dist, tab_line = st.tabs(["Error Distribution", "Sales Trends"])
    
    with tab_dist:
        st.subheader("Residual Distribution (Error Analysis)")
        # Aapka wo red graph jo 0 par peak karta hai
        fig, ax = plt.subplots(figsize=(10, 4))
        # Placeholder data to show the shape - in real app, use your test residuals
        res = np.random.normal(0, 1000, 5000) 
        sns.histplot(res, kde=True, color='red', ax=ax)
        ax.set_title("How close are we to zero error?")
        st.pyplot(fig)
        st.write("**Analysis:** A centered peak at zero signifies high predictive precision.")

    with tab_line:
        st.subheader("Actual vs Predicted Comparison")
        st.info("This section visualizes how well the model follows seasonal spikes.")
        # 

# --- 6. TAB 3: SALES PREDICTOR (DUAL MODE) ---
elif app_mode == "🔮 Sales Predictor":
    st.title("Generate Future Forecasts")
    
    if model is None:
        st.warning("Please make sure 'sales_model.sav' is in the same folder as this app.")
    else:
        input_choice = st.radio("Choose Input Method:", ["Type Values Manually", "Upload CSV File"])
        
        final_lag1, final_roll4 = 0, 0
        is_ready = False

        if input_choice == "Type Values Manually":
            col1, col2 = st.columns(2)
            with col1:
                s1 = st.number_input("Last Week's Sales ($)", value=15000.0)
                s2 = st.number_input("Sales 2 Weeks Ago ($)", value=14000.0)
            with col2:
                s3 = st.number_input("Sales 3 Weeks Ago ($)", value=16000.0)
                s4 = st.number_input("Sales 4 Weeks Ago ($)", value=15500.0)
            
            # Backend logic
            final_lag1 = s1
            final_roll4 = np.mean([s1, s2, s3, s4])
            is_ready = True

        else:
            uploaded_file = st.file_uploader("Upload CSV (Must have 'Weekly_Sales' column)", type=['csv'])
            if uploaded_file:
                u_df = pd.read_csv(uploaded_file)
                if 'Weekly_Sales' in u_df.columns:
                    final_lag1 = u_df['Weekly_Sales'].iloc[-1]
                    final_roll4 = u_df['Weekly_Sales'].tail(4).mean()
                    st.success("File processed! Features extracted.")
                    is_ready = True
                else:
                    st.error("Error: CSV must contain 'Weekly_Sales' column.")

        if is_ready:
            st.divider()
            is_holiday = st.toggle("Target Week is a Holiday (Thanksgiving/Christmas/SuperBowl)?")
            holiday_val = 1 if is_holiday else 0

            if st.button("🚀 Predict Next Week's Sales"):
                with st.spinner('AI is analyzing trends...'):
                    time.sleep(1)
                    
                    # Preparing data for model
                    # Note: Ensure the order of features matches your training data!
                    # Example: [Lag_1, Rolling_Mean_4, IsHoliday]
                    input_features = np.array([[final_lag1, final_roll4, holiday_val]])
                    prediction = model.predict(input_features)
                    
                    st.metric(label="Estimated Sales for Next Week", value=f"${prediction:,.2f}")
                    st.balloons()
                    
                    with st.expander("Technical Feature Details"):
                        st.write(f"Feature: Lag_1 = **${final_lag1:,.2f}**")
                        st.write(f"Feature: Rolling_Mean_4 = **${final_roll4:,.2f}**")
                        st.write(f"Feature: Holiday Status = **{holiday_val}**")