import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import traceback
import plotly.graph_objects as go

st.set_page_config(
    page_title="Lung Cancer Risk Predictor",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_artifacts():
    model    = joblib.load('model.pkl')
    scaler   = joblib.load('scaler.pkl')
    le       = joblib.load('label_encoder.pkl')
    features = joblib.load('feature_names.pkl')
    return model, scaler, le, features

st.title("🫁 Lung Cancer Risk Prediction")
st.markdown("#### ML-powered risk assessment using patient health attributes")
st.divider()

with st.sidebar:
    st.header("ℹ️ About")
    st.info("""
    **Model:** Random Forest (tuned)\n
    **Dataset:** 1,000 patients, 23 features\n
    **Imbalance fix:** SMOTE oversampling\n
    **Models compared:** 5 (LR, DT, RF, GB, SVM)
    """)
    st.divider()
    st.warning("⚠️ For educational purposes only. Not a medical diagnosis tool.")

if not os.path.exists('model.pkl'):
    st.error("❌ model.pkl not found. Run the notebook first to generate model files.")
    st.stop()

model, scaler, le, feature_names = load_artifacts()

# ── DEBUG: show what columns the model expects ────────────────────────────────
with st.expander("🔧 Debug Info — Model expects these columns (click to expand)"):
    st.write(feature_names)

st.subheader("📋 Patient Health Information")
st.caption("Scale: 1 = lowest severity,  9 = highest")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**👤 Demographics**")
    age            = st.slider("Age", 14, 73, 40)
    gender         = st.selectbox("Gender", [1, 2], format_func=lambda x: "Male" if x == 1 else "Female")
    obesity        = st.slider("Obesity", 1, 9, 3)

with c2:
    st.markdown("**🚬 Lifestyle**")
    smoking        = st.slider("Smoking", 1, 9, 3)
    alcohol        = st.slider("Alcohol Use", 1, 9, 2)
    balanced_diet  = st.slider("Balanced Diet", 1, 9, 5)
    passive_smoker = st.slider("Passive Smoker", 1, 9, 2)

with c3:
    st.markdown("**🌫️ Environment**")
    air_pollution  = st.slider("Air Pollution", 1, 9, 3)
    dust_allergy   = st.slider("Dust Allergy", 1, 9, 3)
    occ_hazards    = st.slider("Occupational Hazards", 1, 9, 3)

c4, c5, c6 = st.columns(3)
with c4:
    st.markdown("**🏥 Medical History**")
    genetic_risk   = st.slider("Genetic Risk", 1, 9, 3)
    chronic_lung   = st.slider("Chronic Lung Disease", 1, 9, 2)
    chest_pain     = st.slider("Chest Pain", 1, 9, 2)

with c5:
    st.markdown("**😮 Symptoms**")
    coughing_blood   = st.slider("Coughing of Blood", 1, 9, 2)
    fatigue          = st.slider("Fatigue", 1, 9, 3)
    weight_loss      = st.slider("Weight Loss", 1, 9, 2)
    shortness_breath = st.slider("Shortness of Breath", 1, 9, 2)

with c6:
    st.markdown("**🔍 Other Indicators**")
    wheezing       = st.slider("Wheezing", 1, 9, 2)
    swallow_diff   = st.slider("Swallowing Difficulty", 1, 9, 2)
    clubbing       = st.slider("Clubbing of Nails", 1, 9, 2)
    frequent_cold  = st.slider("Frequent Cold", 1, 9, 2)
    dry_cough      = st.slider("Dry Cough", 1, 9, 2)
    snoring        = st.slider("Snoring", 1, 9, 2)

st.divider()

if st.button("🔍 Predict Risk Level", use_container_width=True, type="primary"):
    try:
        # Build input — keys must EXACTLY match feature_names from training
        input_dict = {
            'Age': age,
            'Gender': gender,
            'Air Pollution': air_pollution,
            'Alcohol use': alcohol,
            'Dust Allergy': dust_allergy,
            'OccuPational Hazards': occ_hazards,
            'Genetic Risk': genetic_risk,
            'chronic Lung Disease': chronic_lung,
            'Balanced Diet': balanced_diet,
            'Obesity': obesity,
            'Smoking': smoking,
            'Passive Smoker': passive_smoker,
            'Chest Pain': chest_pain,
            'Coughing of Blood': coughing_blood,
            'Fatigue': fatigue,
            'Weight Loss': weight_loss,
            'Shortness of Breath': shortness_breath,
            'Wheezing': wheezing,
            'Swallowing Difficulty': swallow_diff,
            'Clubbing of Finger Nails': clubbing,
            'Frequent Cold': frequent_cold,
            'Dry Cough': dry_cough,
            'Snoring': snoring
        }

        input_df = pd.DataFrame([input_dict])

        # Show any mismatched columns in debug
        missing_in_input  = [c for c in feature_names if c not in input_df.columns]
        extra_in_input    = [c for c in input_df.columns if c not in feature_names]

        if missing_in_input or extra_in_input:
            with st.expander("⚠️ Column mismatch detected — click to see details"):
                if missing_in_input:
                    st.warning(f"Missing from input (filled with 0): {missing_in_input}")
                if extra_in_input:
                    st.warning(f"Extra columns in input (ignored): {extra_in_input}")

        # Fill any missing columns with 0 and reorder
        for col in feature_names:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[feature_names]

        input_scaled = scaler.transform(input_df)
        prediction   = model.predict(input_scaled)[0]
        proba        = model.predict_proba(input_scaled)[0]
        risk_label   = le.inverse_transform([prediction])[0]

        # ── Results ────────────────────────────────────────────────────────────
        st.subheader("📊 Prediction Result")

        m1, m2, m3 = st.columns(3)
        for col_widget, cls, prob in zip([m1, m2, m3], le.classes_, proba):
            col_widget.metric(label=f"{cls} Risk", value=f"{prob*100:.1f}%")

        st.markdown("")

        if risk_label == "High":
            st.error(f"⚠️  HIGH RISK   |   Confidence: {max(proba)*100:.1f}%\n\nPlease consult a medical professional immediately.")
        elif risk_label == "Medium":
            st.warning(f"⚡  MEDIUM RISK   |   Confidence: {max(proba)*100:.1f}%\n\nConsider a medical check-up and lifestyle adjustments.")
        else:
            st.success(f"✅  LOW RISK   |   Confidence: {max(proba)*100:.1f}%\n\nMaintain a healthy lifestyle and go for regular check-ups.")

        # ── Bar chart ──────────────────────────────────────────────────────────
        st.markdown("#### Confidence Breakdown")
        prob_values = [round(p * 100, 1) for p in proba]
        bar_colors  = ['#2ecc71', '#f39c12', '#e74c3c']

        fig = go.Figure(go.Bar(
            x=list(le.classes_),
            y=prob_values,
            marker_color=bar_colors[:len(le.classes_)],
            text=[f"{v}%" for v in prob_values],
            textposition='outside',
            textfont=dict(size=16)
        ))
        fig.update_layout(
            yaxis=dict(range=[0, 115], title='Probability (%)', ticksuffix='%'),
            xaxis=dict(title='Risk Level'),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            height=380,
            margin=dict(t=30, b=40, l=20, r=20)
        )
        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error("❌ An error occurred during prediction. See details below:")
        st.code(traceback.format_exc())

st.divider()
st.caption("Model: Random Forest (GridSearchCV tuned)  |  Dataset: 1,000 patients  |  Class balancing: SMOTE")