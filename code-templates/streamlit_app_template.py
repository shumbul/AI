"""
Streamlit Web App Template for ML Models
Quick deployment of ML models with interactive UI
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ============================================
# CONFIGURATION
# ============================================
MODEL_PATH = 'models/model.pkl'
SCALER_PATH = 'models/scaler.pkl'

# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="AI Model Demo",  # TODO: Change title
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# LOAD MODEL
# ============================================
@st.cache_resource
def load_model():
    """Load the trained model"""
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    except:
        st.error("Model not found! Please train a model first.")
        return None, None

# ============================================
# SIDEBAR
# ============================================
def sidebar():
    """Create sidebar with navigation"""
    st.sidebar.title("🤖 AI Model Demo")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Navigation",
        ["Home", "Make Prediction", "Batch Prediction", "Model Info", "About"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info(
        "This is a demo app for showcasing ML models. "
        "Upload your data or enter values to get predictions."
    )
    
    return page

# ============================================
# HOME PAGE
# ============================================
def home_page():
    """Landing page"""
    st.title("🚀 Welcome to AI Model Demo")
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Model Type", "Classification")  # TODO: Change
        
    with col2:
        st.metric("Accuracy", "95%")  # TODO: Change
        
    with col3:
        st.metric("Training Data", "10,000 samples")  # TODO: Change
    
    st.markdown("---")
    
    st.subheader("📊 What This Model Does")
    st.write("""
    TODO: Describe your model here
    
    This model predicts [target] based on [features].
    
    **Use Cases:**
    - Use case 1
    - Use case 2
    - Use case 3
    """)
    
    st.subheader("🎯 How to Use")
    st.write("""
    1. Go to **Make Prediction** for single predictions
    2. Go to **Batch Prediction** to upload CSV file
    3. Check **Model Info** for technical details
    """)

# ============================================
# PREDICTION PAGE
# ============================================
def prediction_page(model, scaler):
    """Single prediction interface"""
    st.title("🔮 Make a Prediction")
    st.markdown("---")
    
    st.subheader("Enter Feature Values")
    
    # TODO: Customize input fields based on your features
    col1, col2 = st.columns(2)
    
    with col1:
        feature1 = st.number_input("Feature 1", value=0.0)
        feature2 = st.number_input("Feature 2", value=0.0)
        feature3 = st.number_input("Feature 3", value=0.0)
    
    with col2:
        feature4 = st.number_input("Feature 4", value=0.0)
        feature5 = st.number_input("Feature 5", value=0.0)
        feature6 = st.selectbox("Feature 6", ["Option A", "Option B"])
    
    # Prepare input
    # TODO: Adjust based on your features
    input_data = np.array([[feature1, feature2, feature3, feature4, feature5, 
                           1 if feature6 == "Option B" else 0]])
    
    if st.button("Predict", type="primary"):
        with st.spinner("Making prediction..."):
            # Scale and predict
            input_scaled = scaler.transform(input_data)
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]
            
            st.markdown("---")
            st.subheader("📊 Prediction Result")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Prediction", prediction)
            
            with col2:
                st.metric("Confidence", f"{probability.max():.1%}")
            
            # Probability chart
            fig = go.Figure(data=[
                go.Bar(x=["Class 0", "Class 1"], y=probability)
            ])
            fig.update_layout(title="Prediction Probabilities")
            st.plotly_chart(fig, use_container_width=True)

# ============================================
# BATCH PREDICTION PAGE
# ============================================
def batch_prediction_page(model, scaler):
    """Batch prediction from CSV"""
    st.title("📁 Batch Predictions")
    st.markdown("---")
    
    st.info("Upload a CSV file with the same features as training data")
    
    uploaded_file = st.file_uploader("Choose CSV file", type=['csv'])
    
    if uploaded_file is not None:
        # Load data
        df = pd.read_csv(uploaded_file)
        
        st.subheader("📊 Uploaded Data Preview")
        st.dataframe(df.head())
        
        if st.button("Generate Predictions", type="primary"):
            with st.spinner("Processing..."):
                # TODO: Preprocess data as needed
                X = df.values
                X_scaled = scaler.transform(X)
                
                # Predict
                predictions = model.predict(X_scaled)
                probabilities = model.predict_proba(X_scaled)
                
                # Add to dataframe
                df['Prediction'] = predictions
                df['Confidence'] = probabilities.max(axis=1)
                
                st.success("✅ Predictions completed!")
                
                # Show results
                st.subheader("📊 Results")
                st.dataframe(df)
                
                # Download button
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results",
                    data=csv,
                    file_name="predictions.csv",
                    mime="text/csv"
                )
                
                # Statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Predictions", len(df))
                with col2:
                    st.metric("Class 0", (predictions == 0).sum())
                with col3:
                    st.metric("Class 1", (predictions == 1).sum())

# ============================================
# MODEL INFO PAGE
# ============================================
def model_info_page(model):
    """Display model information"""
    st.title("ℹ️ Model Information")
    st.markdown("---")
    
    st.subheader("🤖 Model Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Model Type:**", type(model).__name__)
        st.write("**Features:**", "TODO")  # TODO: Add feature names
        st.write("**Classes:**", "TODO")  # TODO: Add class names
    
    with col2:
        st.write("**Training Date:**", "2025-10-28")  # TODO: Add actual date
        st.write("**Accuracy:**", "95%")  # TODO: Add actual accuracy
        st.write("**F1 Score:**", "0.94")  # TODO: Add actual score
    
    st.markdown("---")
    
    st.subheader("📈 Performance Metrics")
    # TODO: Add your actual metrics
    metrics_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
        'Score': [0.95, 0.94, 0.96, 0.95]
    })
    
    fig = px.bar(metrics_df, x='Metric', y='Score', title='Model Performance')
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    st.subheader("🔧 Hyperparameters")
    st.json(model.get_params())

# ============================================
# ABOUT PAGE
# ============================================
def about_page():
    """About page"""
    st.title("📖 About")
    st.markdown("---")
    
    st.subheader("🎯 Project Information")
    st.write("""
    **Project Name:** AI Model Demo
    
    **Description:** 
    TODO: Add your project description
    
    **Technologies Used:**
    - Python
    - Scikit-learn
    - Streamlit
    - Pandas
    - Plotly
    
    **Author:** Your Name
    
    **Date:** October 2025
    
    **GitHub:** [Your GitHub Link]
    """)
    
    st.markdown("---")
    
    st.subheader("📞 Contact")
    st.write("""
    - 📧 Email: your.email@example.com
    - 💼 LinkedIn: [Your LinkedIn]
    - 🐙 GitHub: [Your GitHub]
    """)

# ============================================
# MAIN APP
# ============================================
def main():
    """Main application"""
    # Load model
    model, scaler = load_model()
    
    if model is None:
        st.stop()
    
    # Sidebar navigation
    page = sidebar()
    
    # Route to pages
    if page == "Home":
        home_page()
    elif page == "Make Prediction":
        prediction_page(model, scaler)
    elif page == "Batch Prediction":
        batch_prediction_page(model, scaler)
    elif page == "Model Info":
        model_info_page(model)
    elif page == "About":
        about_page()

if __name__ == "__main__":
    main()
