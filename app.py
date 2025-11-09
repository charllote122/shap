# diabetes_app_enhanced.py
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import json
import shap
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

# Set page config
st.set_page_config(
    page_title="Diabetes Risk Assessment Pro",
    page_icon="🩺",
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
    .risk-high {
        background: linear-gradient(45deg, #ff6b6b, #ff8e8e);
        padding: 25px;
        border-radius: 15px;
        color: white;
        text-align: center;
    }
    .risk-medium {
        background: linear-gradient(45deg, #ffa726, #ffb74d);
        padding: 25px;
        border-radius: 15px;
        color: white;
        text-align: center;
    }
    .risk-low {
        background: linear-gradient(45deg, #66bb6a, #81c784);
        padding: 25px;
        border-radius: 15px;
        color: white;
        text-align: center;
    }
    .recommendation-card {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        margin: 10px 0;
    }
    .warning-card {
        background-color: #fff3cd;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #ffc107;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Load model and assets
@st.cache_resource
def load_assets():
    """Load the trained model and explainer"""
    try:
        model = joblib.load('best_diabetes_model.pkl')
        explainer = joblib.load('shap_explainer.pkl')
        
        with open('feature_columns.json', 'r') as f:
            feature_columns = json.load(f)
            
        return model, explainer, feature_columns
    except Exception as e:
        st.error(f"Error loading model files: {e}")
        return None, None, None

# Load assets
model, explainer, feature_columns = load_assets()

# App header
st.markdown('<div class="main-header">🩺 AI-Powered Diabetes Risk Assessment</div>', unsafe_allow_html=True)
st.markdown("**Advanced Analytics with Personalized AI Recommendations**")

# Function to calculate engineered features
def calculate_engineered_features(input_data):
    """Calculate the engineered features that your model expects"""
    
    # Calculate Risk_Factor_Count (0 to 4)
    risk_factors = [
        input_data['HighBP'],
        input_data['HighChol'], 
        input_data['HeartDiseaseorAttack'],
        input_data['Stroke']
    ]
    risk_factor_count = sum(risk_factors)
    
    # Calculate Lifestyle_Score (0 to 3)
    lifestyle_score = 0
    if input_data['PhysActivity'] == 1:
        lifestyle_score += 1
    if input_data['Smoker'] == 0:
        lifestyle_score += 1
    if input_data['HvyAlcoholConsump'] == 0:
        lifestyle_score += 1
    
    # Calculate Healthcare_Score (-1 to 1)
    healthcare_score = 0
    if input_data['AnyHealthcare'] == 1:
        healthcare_score += 1
    if input_data['NoDocbcCost'] == 1:
        healthcare_score -= 1
    
    return risk_factor_count, lifestyle_score, healthcare_score

# Function to safely extract SHAP values
def get_shap_values(explainer, input_df, feature_columns):
    """Safely extract SHAP values handling different formats"""
    try:
        shap_values = explainer.shap_values(input_df)
        
        # Handle different SHAP output formats
        if isinstance(shap_values, list):
            # Binary classification - use positive class (index 1)
            if len(shap_values) == 2:
                shap_array = shap_values[1]  # Positive class
            else:
                shap_array = shap_values[0]
        elif len(shap_values.shape) == 3:
            # Multi-class format - use positive class
            shap_array = shap_values[:, :, 1]
        else:
            # Single array
            shap_array = shap_values
        
        # Ensure we have the right shape for single prediction
        if len(shap_array.shape) == 2 and shap_array.shape[0] == 1:
            return shap_array[0]  # Return first sample
        else:
            return shap_array
            
    except Exception as e:
        st.error(f"Error calculating SHAP values: {e}")
        return np.zeros(len(feature_columns))

# AI Recommendation Engine
def generate_ai_recommendations(patient_data, probability, shap_impacts, risk_factors):
    """Generate AI-powered personalized recommendations"""
    
    recommendations = {
        "urgent": [],
        "high_priority": [],
        "medium_priority": [],
        "lifestyle": [],
        "monitoring": []
    }
    
    # URGENT recommendations
    if probability > 0.7:
        recommendations["urgent"].append("🚨 **Immediate medical consultation recommended** - High diabetes risk detected")
    
    if patient_data['HighBP'] == 1 and patient_data['HighChol'] == 1:
        recommendations["urgent"].append("💊 **Cardiovascular risk management** - Combined high BP and cholesterol requires attention")
    
    # HIGH PRIORITY based on SHAP top features
    top_risk_factors = [impact for impact in shap_impacts if impact['impact'] > 0][:3]
    
    for factor in top_risk_factors:
        feature = factor['feature']
        impact = factor['impact']
        
        if feature == 'GenHlth' and patient_data['GenHlth'] >= 4:
            recommendations["high_priority"].append(
                "🏥 **Comprehensive health assessment** - Poor self-rated health significantly increases risk"
            )
        
        elif feature == 'BMI' and patient_data['BMI'] >= 30:
            recommendations["high_priority"].append(
                "⚖️ **Structured weight management program** - Obesity is a major diabetes risk factor"
            )
        
        elif feature == 'HighBP' and patient_data['HighBP'] == 1:
            recommendations["high_priority"].append(
                "🩸 **Blood pressure control program** - Target <130/80 mmHg with regular monitoring"
            )
    
    # MEDIUM PRIORITY
    if patient_data['Age'] >= 45:
        recommendations["medium_priority"].append(
            "📅 **Annual diabetes screening** - Age increases risk, regular monitoring advised"
        )
    
    if risk_factors['count'] >= 2:
        recommendations["medium_priority"].append(
            "🔄 **Multi-factorial intervention** - Address multiple risk factors simultaneously"
        )
    
    # LIFESTYLE recommendations
    if patient_data['PhysActivity'] == 0:
        recommendations["lifestyle"].append(
            "🏃‍♂️ **Increase physical activity** - Aim for 150 minutes of moderate exercise weekly"
        )
    
    if patient_data['Smoker'] == 1:
        recommendations["lifestyle"].append(
            "🚭 **Smoking cessation program** - Smoking increases diabetes and cardiovascular risk"
        )
    
    if patient_data['BMI'] >= 25:
        recommendations["lifestyle"].append(
            "🍎 **Nutrition counseling** - 5-10% weight loss can reduce diabetes risk by 58%"
        )
    
    # MONITORING recommendations
    recommendations["monitoring"].append(
        "📊 **Regular health tracking** - Monitor weight, BP, and lifestyle factors monthly"
    )
    
    if probability > 0.3:
        recommendations["monitoring"].append(
            "🩸 **Quarterly blood glucose testing** - Early detection of pre-diabetes"
        )
    
    return recommendations

# Create interactive charts
def create_interactive_charts(patient_data, probability, shap_impacts, risk_factors):
    """Create interactive Plotly charts for visualization"""
    
    charts = {}
    
    # 1. Risk Gauge Chart
    fig_gauge = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = probability * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Diabetes Risk Score"},
        delta = {'reference': 50},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 20], 'color': "lightgreen"},
                {'range': [20, 50], 'color': "yellow"},
                {'range': [50, 100], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    fig_gauge.update_layout(height=300)
    charts['gauge'] = fig_gauge
    
    # 2. SHAP Impact Bar Chart
    top_10_impacts = sorted(shap_impacts, key=lambda x: abs(x['impact']), reverse=True)[:10]
    features = [impact['feature'] for impact in top_10_impacts]
    values = [impact['impact'] for impact in top_10_impacts]
    colors = ['red' if x > 0 else 'green' for x in values]
    
    fig_shap = go.Figure(go.Bar(
        x=values,
        y=features,
        orientation='h',
        marker_color=colors,
        text=[f"{x:.4f}" for x in values],
        textposition='auto',
    ))
    fig_shap.update_layout(
        title="Top 10 Feature Impacts on Diabetes Risk",
        xaxis_title="SHAP Impact Value",
        yaxis_title="Features",
        height=400
    )
    charts['shap'] = fig_shap
    
    # 3. Risk Factor Radar Chart
    categories = ['Age Risk', 'BMI Risk', 'BP Risk', 'Lifestyle', 'Health Status']
    
    # Calculate scores for each category (0-100 scale)
    age_score = min(100, (patient_data['Age'] - 18) * 1.2)  # Higher age = higher risk
    bmi_score = min(100, (patient_data['BMI'] - 18) * 3)    # Higher BMI = higher risk
    bp_score = patient_data['HighBP'] * 100                 # BP present = high risk
    lifestyle_score = 100 - (risk_factors['lifestyle'] / 3 * 100)  # Inverse of lifestyle score
    health_score = (patient_data['GenHlth'] - 1) * 25       # Poor health = higher risk
    
    values = [age_score, bmi_score, bp_score, lifestyle_score, health_score]
    
    fig_radar = go.Figure(go.Scatterpolar(
        r=values + [values[0]],  # Close the radar
        theta=categories + [categories[0]],
        fill='toself',
        fillcolor='rgba(255, 0, 0, 0.3)',
        line=dict(color='red')
    ))
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100])
        ),
        showlegend=False,
        title="Diabetes Risk Profile Radar",
        height=400
    )
    charts['radar'] = fig_radar
    
    # 4. Progress Tracking Timeline
    milestones = [
        {"stage": "Initial Assessment", "status": "Current", "time": "Now"},
        {"stage": "Lifestyle Changes", "status": "Next", "time": "1-4 weeks"},
        {"stage": "Medical Consultation", "status": "Next", "time": "2-8 weeks"},
        {"stage": "Follow-up Testing", "status": "Future", "time": "3 months"},
        {"stage": "Long-term Maintenance", "status": "Future", "time": "6+ months"}
    ]
    
    fig_timeline = go.Figure()
    
    for i, milestone in enumerate(milestones):
        color = "blue" if milestone["status"] == "Current" else "lightblue"
        fig_timeline.add_trace(go.Scatter(
            x=[i], y=[1],
            mode="markers+text",
            marker=dict(size=20, color=color),
            text=[f"● {milestone['stage']}<br>{milestone['time']}"],
            textposition="middle right",
            hoverinfo="text"
        ))
    
    fig_timeline.update_layout(
        title="Recommended Action Timeline",
        xaxis=dict(showticklabels=False),
        yaxis=dict(showticklabels=False),
        showlegend=False,
        height=200
    )
    charts['timeline'] = fig_timeline
    
    return charts

# Main application
def main():
    # Sidebar for quick info
    with st.sidebar:
        st.header("📊 Quick Stats")
        if model:
            st.success(f"✅ Model: {type(model).__name__}")
            st.info(f"📈 Features: {len(feature_columns)}")
        
        st.header("🎯 Risk Categories")
        st.write("**Low**: < 20%")
        st.write("**Moderate**: 20-50%")  
        st.write("**High**: > 50%")
        
        st.header("💡 Tips")
        st.write("• Complete all fields for accurate assessment")
        st.write("• Consult healthcare provider for medical advice")
        st.write("• Regular monitoring improves outcomes")
    
    # Main input form
    if model is not None:
        with st.form("patient_assessment_form"):
            st.header("👤 Patient Health Assessment")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("Demographics")
                age = st.slider("Age", 18, 100, 45)
                sex = st.radio("Sex", [1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
                income = st.selectbox("Income Level", options=[1, 2, 3, 4, 5, 6, 7, 8], index=3,
                                     help="1 = Lowest, 8 = Highest")
            
            with col2:
                st.subheader("Health Metrics")
                bmi = st.slider("Body Mass Index (BMI)", 15.0, 50.0, 25.0, 0.1,
                               help="<18.5: Underweight, 18.5-25: Normal, 25-30: Overweight, >30: Obese")
                gen_hlth = st.selectbox("General Health", options=[1, 2, 3, 4, 5], index=2,
                                       format_func=lambda x: ["Excellent", "Very Good", "Good", "Fair", "Poor"][x-1])
                ment_hlth = st.slider("Poor Mental Health Days (last 30 days)", 0, 30, 0)
            
            with col3:
                st.subheader("Health Conditions")
                high_bp = st.radio("High Blood Pressure", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
                high_chol = st.radio("High Cholesterol", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
                heart_disease = st.radio("Heart Disease or Attack", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
                stroke = st.radio("History of Stroke", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            
            # Lifestyle factors
            st.subheader("🏃‍♂️ Lifestyle Factors")
            col4, col5, col6 = st.columns(3)
            
            with col4:
                phys_activity = st.radio("Physical Activity", [0, 1], 
                                        format_func=lambda x: "No" if x == 0 else "Yes",
                                        help="Any physical activity or exercise in past 30 days")
            
            with col5:
                smoker = st.radio("Smoker", [0, 1], 
                                 format_func=lambda x: "No" if x == 0 else "Yes",
                                 help="Smoked at least 100 cigarettes in life")
            
            with col6:
                alcohol = st.radio("Heavy Alcohol Consumption", [0, 1], 
                                  format_func=lambda x: "No" if x == 0 else "Yes",
                                  help=">14 drinks/week for men, >7 for women")
            
            # Healthcare access
            st.subheader("🏥 Healthcare Access")
            col7, col8 = st.columns(2)
            
            with col7:
                any_healthcare = st.radio("Has Healthcare Coverage", [0, 1], 
                                         format_func=lambda x: "No" if x == 0 else "Yes", 
                                         index=1)
            
            with col8:
                no_doc_cost = st.radio("Couldn't See Doctor Due to Cost", [0, 1], 
                                      format_func=lambda x: "No" if x == 0 else "Yes")
            
            # Submit button
            submitted = st.form_submit_button("🎯 Generate Comprehensive Risk Assessment", 
                                           use_container_width=True)

        # Process results when submitted
        if submitted:
            st.markdown("---")
            
            # Prepare input data
            input_data = {
                'HighBP': high_bp, 'HighChol': high_chol, 'CholCheck': 1,
                'BMI': bmi, 'Smoker': smoker, 'Stroke': stroke,
                'HeartDiseaseorAttack': heart_disease, 'PhysActivity': phys_activity,
                'HvyAlcoholConsump': alcohol, 'AnyHealthcare': any_healthcare,
                'NoDocbcCost': no_doc_cost, 'GenHlth': gen_hlth, 'MentHlth': ment_hlth,
                'Sex': sex, 'Age': age, 'Income': income
            }
            
            # Calculate engineered features
            risk_factor_count, lifestyle_score, healthcare_score = calculate_engineered_features(input_data)
            
            # Add engineered features
            input_data['Risk_Factor_Count'] = risk_factor_count
            input_data['Lifestyle_Score'] = lifestyle_score
            input_data['Healthcare_Score'] = healthcare_score
            
            # Convert to DataFrame
            input_df = pd.DataFrame([input_data])[feature_columns]
            
            # Make prediction
            probability = model.predict_proba(input_df)[0][1]
            
            # Get SHAP values
            shap_array = get_shap_values(explainer, input_df, feature_columns)
            
            # Calculate feature impacts
            shap_impacts = []
            for i, feature in enumerate(feature_columns):
                if i < len(shap_array):
                    impact = shap_array[i]
                    shap_impacts.append({
                        'feature': feature,
                        'impact': impact,
                        'abs_impact': abs(impact)
                    })
            
            # Risk factors summary
            risk_factors = {
                'count': risk_factor_count,
                'lifestyle': lifestyle_score,
                'healthcare': healthcare_score
            }
            
            # Display comprehensive results
            st.header("🎯 Comprehensive Risk Assessment Results")
            
            # Risk Score Section
            col_risk1, col_risk2, col_risk3 = st.columns([2, 1, 1])
            
            with col_risk1:
                # Interactive gauge chart
                charts = create_interactive_charts(input_data, probability, shap_impacts, risk_factors)
                st.plotly_chart(charts['gauge'], use_container_width=True)
            
            with col_risk2:
                st.subheader("Risk Factors")
                st.metric("Total Risk Factors", risk_factor_count)
                st.metric("Lifestyle Score", f"{lifestyle_score}/3")
                st.metric("Healthcare Score", healthcare_score)
            
            with col_risk3:
                st.subheader("Key Metrics")
                st.metric("Age", age)
                st.metric("BMI", f"{bmi:.1f}")
                st.metric("Health Rating", ["Excellent", "Very Good", "Good", "Fair", "Poor"][gen_hlth-1])
            
            # Charts Section
            st.header("📊 Interactive Analytics")
            
            col_chart1, col_chart2 = st.columns(2)
            
            with col_chart1:
                st.plotly_chart(charts['shap'], use_container_width=True)
            
            with col_chart2:
                st.plotly_chart(charts['radar'], use_container_width=True)
            
            # AI-Powered Recommendations
            st.header("🤖 AI-Powered Personalized Recommendations")
            
            recommendations = generate_ai_recommendations(input_data, probability, shap_impacts, risk_factors)
            
            # Urgent recommendations
            if recommendations["urgent"]:
                st.error("## 🚨 Urgent Actions Required")
                for rec in recommendations["urgent"]:
                    st.markdown(f'<div class="warning-card">{rec}</div>', unsafe_allow_html=True)
            
            # High priority
            if recommendations["high_priority"]:
                st.warning("## 🔴 High Priority Recommendations")
                for rec in recommendations["high_priority"]:
                    st.markdown(f'<div class="recommendation-card">{rec}</div>', unsafe_allow_html=True)
            
            # Medium priority
            if recommendations["medium_priority"]:
                st.info("## 🟡 Medium Priority Recommendations")
                for rec in recommendations["medium_priority"]:
                    st.markdown(f'<div class="recommendation-card">{rec}</div>', unsafe_allow_html=True)
            
            # Lifestyle recommendations
            if recommendations["lifestyle"]:
                st.success("## 🟢 Lifestyle Modifications")
                for rec in recommendations["lifestyle"]:
                    st.markdown(f'<div class="recommendation-card">{rec}</div>', unsafe_allow_html=True)
            
            # Monitoring recommendations
            if recommendations["monitoring"]:
                st.info("## 📈 Monitoring & Follow-up")
                for rec in recommendations["monitoring"]:
                    st.markdown(f'<div class="recommendation-card">{rec}</div>', unsafe_allow_html=True)
            
            # Action Timeline
            st.header("⏰ Recommended Action Timeline")
            st.plotly_chart(charts['timeline'], use_container_width=True)
            
            # Export option
            st.header("💾 Export Results")
            col_export1, col_export2 = st.columns(2)
            
            with col_export1:
                if st.button("📄 Generate PDF Report", use_container_width=True):
                    st.success("PDF report generation feature would be implemented here")
            
            with col_export2:
                if st.button("📧 Email Summary", use_container_width=True):
                    st.success("Email feature would be implemented here")
            
            # Disclaimer
            st.markdown("---")
            st.warning("""
            **Medical Disclaimer**: This AI-powered tool provides risk assessment based on statistical models 
            and should not replace professional medical advice. Always consult qualified healthcare providers 
            for medical decisions, diagnosis, and treatment.
            """)

    else:
        st.error("""
        ❌ Model files not found. Please ensure the following files are in the same directory:
        - `best_diabetes_model.pkl`
        - `shap_explainer.pkl` 
        - `feature_columns.json`
        """)

# Run the app
if __name__ == "__main__":
    main()