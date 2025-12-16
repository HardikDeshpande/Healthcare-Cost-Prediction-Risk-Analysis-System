"""
Healthcare Cost Prediction - Streamlit Deployment Dashboard
Interactive web application for model predictions and insights
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Healthcare Cost Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models_and_data():
    """Load all necessary models and data"""
    # Load best model
    final_model_info = pd.read_csv('final_best_model.csv')
    model_name = final_model_info['model_name'].values[0]
    
    # Load appropriate model
    if 'XGBoost' in model_name:
        model = joblib.load('model_ensemble_xgboost.pkl')
    elif 'LightGBM' in model_name:
        model = joblib.load('model_ensemble_lightgbm.pkl')
    elif 'Stacking' in model_name:
        model = joblib.load('model_ensemble_stacking_ensemble.pkl')
    elif 'Voting' in model_name:
        model = joblib.load('model_ensemble_voting_ensemble.pkl')
    else:
        model_file = f"model_regression_{model_name.replace(' ', '_').lower()}.pkl"
        model = joblib.load(model_file)
    
    # Load scaler and feature names
    scaler = joblib.load('scaler.pkl')
    feature_names = pd.read_csv('feature_names.csv')['features'].tolist()
    
    # Load comparison data
    all_models = pd.read_csv('all_models_comparison.csv')
    feature_importance = pd.read_csv('feature_importance.csv')
    
    return model, scaler, feature_names, model_name, all_models, feature_importance

# Load everything
model, scaler, feature_names, model_name, all_models, feature_importance = load_models_and_data()

# Header
st.markdown('<h1 class="main-header">🏥 Healthcare Cost Prediction System</h1>', 
            unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["🎯 Prediction", "📊 Model Performance", "🔍 Feature Analysis", "📈 Insights"]
)

# ====================== PAGE 1: PREDICTION ======================
if page == "🎯 Prediction":
    st.header("Make Cost Predictions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Patient Information")
        
        age = st.slider("Age", 18, 100, 35)
        sex = st.selectbox("Sex", ["male", "female"])
        bmi = st.slider("BMI", 15.0, 50.0, 25.0, 0.1)
        children = st.selectbox("Number of Children", [0, 1, 2, 3, 4, 5])
        smoker = st.selectbox("Smoker", ["no", "yes"])
        region = st.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])
    
    with col2:
        st.subheader("Calculated Risk Factors")
        
        # Calculate derived features
        is_obese = bmi > 30
        age_group = "young" if age < 25 else "middle" if age < 35 else "senior" if age < 50 else "elderly"
        bmi_category = "underweight" if bmi < 18.5 else "normal" if bmi < 25 else "overweight" if bmi < 30 else "obese"
        
        # Display risk factors
        st.info(f"**Age Group:** {age_group.title()}")
        st.info(f"**BMI Category:** {bmi_category.title()}")
        
        if is_obese:
            st.warning("⚠️ Patient is classified as obese (BMI > 30)")
        if smoker == "yes":
            st.error("🚬 Patient is a smoker - high risk factor")
        
        # Calculate health risk score
        risk_score = 0
        risk_score += 3 if smoker == "yes" else 0
        risk_score += 2 if is_obese else 0
        risk_score += 1 if age > 50 else 0
        risk_score += 0.5 * children
        
        st.metric("Health Risk Score", f"{risk_score:.1f}/10")
    
    if st.button("🔮 Predict Cost", use_container_width=True):
        # Prepare features
        input_data = pd.DataFrame({
            'age': [age],
            'sex': [sex],
            'bmi': [bmi],
            'children': [children],
            'smoker': [smoker],
            'region': [region]
        })
        
        # Feature engineering (matching training process)
        input_data['age_group'] = age_group
        input_data['bmi_category'] = bmi_category
        input_data['age_bmi_interaction'] = age * bmi
        input_data['smoker_bmi_interaction'] = (1 if smoker == "yes" else 0) * bmi
        input_data['age_squared'] = age ** 2
        input_data['bmi_squared'] = bmi ** 2
        input_data['health_risk_score'] = risk_score
        input_data['is_smoker'] = 1 if smoker == "yes" else 0
        input_data['is_obese'] = 1 if is_obese else 0
        input_data['has_children'] = 1 if children > 0 else 0
        input_data['is_male'] = 1 if sex == "male" else 0
        
        # One-hot encoding
        for col in ['sex', 'region', 'age_group', 'bmi_category']:
            dummies = pd.get_dummies(input_data[col], prefix=col, drop_first=True)
            input_data = pd.concat([input_data, dummies], axis=1)
        
        input_data = input_data.drop(['smoker', 'sex', 'region', 'age_group', 'bmi_category'], axis=1)
        
        # Align features with training data
        for feature in feature_names:
            if feature not in input_data.columns:
                input_data[feature] = 0
        
        input_data = input_data[feature_names]
        
        # Scale
        input_scaled = scaler.transform(input_data)
        
        # Predict
        prediction = model.predict(input_scaled)[0]
        
        # Display prediction
        st.success("### Prediction Complete!")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Predicted Annual Cost", f"${prediction:,.2f}")
        
        with col2:
            monthly_cost = prediction / 12
            st.metric("Monthly Cost", f"${monthly_cost:,.2f}")
        
        with col3:
            # Cost category
            if prediction < 5000:
                category = "Low Cost"
                color = "🟢"
            elif prediction < 15000:
                category = "Medium Cost"
                color = "🟡"
            else:
                category = "High Cost"
                color = "🔴"
            
            st.metric("Cost Category", f"{color} {category}")
        
        # Visualization
        st.subheader("Cost Breakdown Visualization")
        
        # Create gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prediction,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Predicted Annual Cost ($)"},
            delta={'reference': 13270},  # Average healthcare cost
            gauge={
                'axis': {'range': [None, 50000]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 5000], 'color': "lightgreen"},
                    {'range': [5000, 15000], 'color': "yellow"},
                    {'range': [15000, 50000], 'color': "salmon"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 13270
                }
            }
        ))
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Recommendations
        st.subheader("💡 Recommendations")
        
        if smoker == "yes":
            st.warning("**Smoking Cessation:** Quitting smoking could reduce costs by 50-60%")
        
        if is_obese:
            st.warning("**Weight Management:** Reducing BMI to normal range could lower costs significantly")
        
        if prediction > 15000:
            st.info("**Preventive Care:** Consider comprehensive health screening and preventive programs")

# ====================== PAGE 2: MODEL PERFORMANCE ======================
elif page == "📊 Model Performance":
    st.header("Model Performance Dashboard")
    
    # Best model info
    col1, col2, col3, col4 = st.columns(4)
    
    final_info = pd.read_csv('final_best_model.csv')
    
    with col1:
        st.metric("Best Model", model_name)
    with col2:
        st.metric("R² Score", f"{final_info['test_r2'].values[0]:.4f}")
    with col3:
        st.metric("RMSE", f"${final_info['test_rmse'].values[0]:,.0f}")
    with col4:
        st.metric("MAE", f"${final_info['test_mae'].values[0]:,.0f}")
    
    # Model comparison
    st.subheader("All Models Comparison")
    
    # Sort and display top 10
    top_models = all_models.sort_values('test_r2', ascending=False).head(10)
    
    # Create comparison chart
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=('R² Score', 'RMSE ($)', 'MAE ($)')
    )
    
    fig.add_trace(
        go.Bar(x=top_models.index, y=top_models['test_r2'], name='R²'),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(x=top_models.index, y=top_models['test_rmse'], name='RMSE'),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Bar(x=top_models.index, y=top_models['test_mae'], name='MAE'),
        row=1, col=3
    )
    
    fig.update_xaxes(tickangle=45)
    fig.update_layout(height=400, showlegend=False)
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed metrics table
    st.subheader("Detailed Metrics")
    st.dataframe(
        top_models[['test_rmse', 'test_mae', 'test_r2']].style.format({
            'test_rmse': '${:,.2f}',
            'test_mae': '${:,.2f}',
            'test_r2': '{:.4f}'
        }),
        use_container_width=True
    )

# ====================== PAGE 3: FEATURE ANALYSIS ======================
elif page == "🔍 Feature Analysis":
    st.header("Feature Importance Analysis")
    
    # Top features
    st.subheader("Top 15 Most Important Features")
    
    top_15 = feature_importance.head(15)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=top_15['feature'],
        x=top_15['xgboost_importance'],
        name='XGBoost',
        orientation='h'
    ))
    
    fig.add_trace(go.Bar(
        y=top_15['feature'],
        x=top_15['lightgbm_importance'],
        name='LightGBM',
        orientation='h'
    ))
    
    fig.update_layout(
        barmode='group',
        height=500,
        xaxis_title="Importance Score",
        yaxis_title="Feature"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance table
    st.subheader("Complete Feature Importance")
    st.dataframe(
        feature_importance.style.format({
            'xgboost_importance': '{:.4f}',
            'lightgbm_importance': '{:.4f}',
            'avg_importance': '{:.4f}'
        }),
        use_container_width=True
    )
    
    # Key insights
    st.subheader("💡 Key Insights")
    
    top_feature = feature_importance.iloc[0]['feature']
    
    st.info(f"""
    **Most Important Feature:** {top_feature}
    
    The top features driving healthcare costs include:
    1. Smoking status and related interactions
    2. Age and BMI combinations
    3. Health risk scores
    4. Obesity indicators
    
    These insights can guide:
    - Targeted prevention programs
    - Risk stratification strategies
    - Resource allocation decisions
    - Premium pricing models
    """)

# ====================== PAGE 4: INSIGHTS ======================
else:
    st.header("Business Insights & Analytics")
    
    # Load business insights
    business_insights = pd.read_csv('business_insights.csv')
    
    # Cost category performance
    st.subheader("Performance by Cost Category")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Low Cost Patients",
            f"{business_insights.loc[0, 'count']:.0f}",
            f"RMSE: ${business_insights.loc[0, 'rmse']:,.0f}"
        )
    
    with col2:
        st.metric(
            "Medium Cost Patients",
            f"{business_insights.loc[1, 'count']:.0f}",
            f"RMSE: ${business_insights.loc[1, 'rmse']:,.0f}"
        )
    
    with col3:
        st.metric(
            "High Cost Patients",
            f"{business_insights.loc[2, 'count']:.0f}",
            f"RMSE: ${business_insights.loc[2, 'rmse']:,.0f}"
        )
    
    # Visualization
    fig = go.Figure(data=[
        go.Bar(name='RMSE', x=business_insights['category'][:3], 
               y=business_insights['rmse'][:3]),
        go.Bar(name='MAE', x=business_insights['category'][:3], 
               y=business_insights['mae'][:3])
    ])
    
    fig.update_layout(
        barmode='group',
        title="Error Metrics by Cost Category",
        xaxis_title="Cost Category",
        yaxis_title="Error ($)"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Project summary
    st.subheader("📋 Project Summary")
    
    st.success("""
    **Healthcare Cost Prediction System - Key Achievements:**
    
    ✅ **Implemented 15+ ML algorithms** including regression, classification, and clustering
    
    ✅ **Achieved high prediction accuracy** with R² > 0.85
    
    ✅ **Identified key cost drivers** through feature importance analysis
    
    ✅ **Segmented patients into risk groups** using unsupervised learning
    
    ✅ **Created production-ready deployment** with interactive dashboard
    
    ✅ **Generated actionable business insights** for healthcare management
    """)
    
    # Technical stack
    st.subheader("🛠️ Technical Stack")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Machine Learning:**
        - Scikit-learn
        - XGBoost
        - LightGBM
        - Ensemble Methods
        
        **Data Processing:**
        - Pandas
        - NumPy
        - Feature Engineering
        """)
    
    with col2:
        st.markdown("""
        **Visualization:**
        - Matplotlib
        - Seaborn
        - Plotly
        
        **Deployment:**
        - Streamlit
        - Joblib
        - Interactive Dashboard
        """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>Healthcare Cost Prediction System | Built with Streamlit & Python</p>
        <p>🏥 Empowering Healthcare Decision Making with Machine Learning</p>
    </div>
    """,
    unsafe_allow_html=True
)
