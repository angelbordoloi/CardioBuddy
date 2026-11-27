import streamlit as st
import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="HeartCare AI Ecosystem", page_icon="❤️", layout="wide")

st.title("❤️ HeartCare AI: 3-Tier Preventive & Crisis System")
st.markdown("### First-Year Hackathon Working Prototype")

@st.cache_resource 
def train_heart_model():
    try:
        df = pd.read_csv("heart.csv") 
        
        feature_cols = ['age', 'chol', 'thalach', 'trestbps']
        
        X = df[feature_cols] 
        y = df['target'] 
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        model = LogisticRegression()
        model.fit(X_scaled, y)
        
        return model, scaler, True, "Success"
    except Exception as e:
        return None, None, False, str(e)

ml_model, data_scaler, model_success, error_msg = train_heart_model()

if model_success:
    st.sidebar.success("✅ Real Dataset 'heart.csv' Loaded & Model Trained!")
else:
    st.sidebar.error(f"⚠️ Running in Demo Simulation Mode.\nMake sure 'heart.csv' is in this exact folder. Error: {error_msg}")

st.header("🔍 Tier 1 & 2: Patient Risk Predictor & Lifestyle Engine")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Enter Patient Clinical Data")
    input_age = st.number_input("Age", min_value=1, max_value=120, value=45)
    input_chol = st.number_input("Serum Cholesterol (mg/dl) [chol]", min_value=100, max_value=600, value=210)
    input_thalach = st.number_input("Maximum Heart Rate Achieved [thalach]", min_value=60, max_value=220, value=150)
    input_trestbps = st.number_input("Resting Blood Pressure (mm Hg) [trestbps]", min_value=80, max_value=220, value=120)

    if st.button("Predict Health Status", type="secondary"):
        if model_success and ml_model is not None:
            user_data = pd.DataFrame([[input_age, input_chol, input_thalach, input_trestbps]], 
                                     columns=['age', 'chol', 'thalach', 'trestbps'])
            user_data_scaled = data_scaler.transform(user_data)
            
            probability = ml_model.predict_proba(user_data_scaled) 
            risk_score = int(probability[0][1] * 100) 
        else:
            risk_score = 0
            if input_age > 50: risk_score += 25
            if input_chol > 240: risk_score += 35
            if input_thalach > 160: risk_score += 20
            if input_trestbps > 140: risk_score += 20
        
        st.session_state['risk'] = risk_score
        st.session_state['chol'] = input_chol
        st.session_state['trestbps'] = input_trestbps

with col2:
    st.subheader("AI Health Diagnostics & Recommendations")
    if 'risk' in st.session_state:
        risk = st.session_state['risk']
        st.metric(label="Cardiovascular Risk Probability", value=f"{risk}%")
        
        if risk >= 50:
            st.error("⚠️ HIGH RISK DETECTED")
            st.markdown("### 🥗 Tailored Diet & Lifestyle Recommendations:")
            st.markdown("- **Diet Plan:** Low-Sodium, Mediterranean Diet Focus.")
            st.markdown("- **Foods to Include:** Oats, garlic, olive oil, and Omega-3 rich fatty fish.")
            if st.session_state['chol'] > 240:
                st.markdown("- **Specific Cholesterol Alert:** Strictly avoid trans-fats, processed meats, and deep-fried items.")
            if st.session_state['trestbps'] > 130:
                st.markdown("- **High Blood Pressure Guidance:** Limit daily sodium intake to under 1,500 mg and increase magnesium-rich leafy greens.")
        else:
            st.success("✅ LOW / MODERATE RISK")
            st.markdown("### 🍏 General Wellness Tips:")
            st.markdown("- Maintain 150 minutes of moderate cardiovascular physical exercise per week.")
            st.markdown("- Keep a balanced, clean intake of leafy greens and complex whole grains.")
    else:
        st.info("Input patient parameters on the left to generate automated lifestyle recommendations.")

st.divider()

st.header("🚨 Tier 3: Autonomous Emergency & Voice-Triggered Bystander Paramedic")

st.subheader("🎙️ Live Bystander Voice Activation Loop")
st.write("Test Environment: Shout **'HELP'** or **'HEART ATTACK'** near your microphone to trigger the audio paramedic instructions.")

voice_trigger_html = """
<script>
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRecognition) {
        const recognition = new SpeechRecognition();
        recognition.continuous = true;
        recognition.lang = 'en-US';
        recognition.onresult = function(event) {
            const transcript = event.results[event.resultIndex].transcript.toLowerCase();
            if (transcript.includes("help") || transcript.includes("heart attack") || transcript.includes("emergency")) {
                const msg = new SpeechSynthesisUtterance("Emergency activated. This is an automated paramedic guide. Stay calm. Check if the patient is breathing. If unresponsive, start chest compressions to the steady beat of the song Staying Alive.");
                msg.rate = 0.9;
                window.speechSynthesis.speak(msg);
                alert("🔴 DISTRESS COMMAND DETECTED: App triggered via keyword -> " + transcript);
            }
        };
        recognition.start();
    }
</script>
"""
st.components.v1.html(voice_trigger_html, height=0)

st.subheader("📱 Fall Detection Sensor Simulation (False-Alarm Protection Test)")
c1, c2 = st.columns(2)

with c1:
    if st.button("⚠️ Simulate Normal Phone Drop (False Alarm Test)", use_container_width=True):
        st.warning("💥 Impact registered... Monitoring sensor stability values...")
        time.sleep(1.5)
        st.success("🔄 Motion Restored! User successfully handled the phone. System standby reset safely.")

with c2:
    if st.button("🚨 Simulate Real Patient Collapse (Unconscious Test)", type="primary", use_container_width=True):
        st.error("💥 Severe Impact Detected! Zero coordinate variance registered.")
        
        countdown_place = st.empty()
        for i in range(5, 0, -1):
            countdown_place.metric(label="⚠️ PATIENT UNRESPONSIVE - BROADCSTING EMERGENCY AUDIO IN", value=f"{i}s")
            time.sleep(1)
        
        countdown_place.empty()
        st.error("🔴 SOS PROTOCOL EXECUTED! Activating high-volume hands-free broadcasting.")
        
        st.components.v1.html("""
            <script>
                const msg = new SpeechSynthesisUtterance("Emergency loop initiated. Hands-free automated guidance active. Call emergency services immediately. Loosen tight clothing around the patient neck.");
                msg.rate = 0.85;
                window.speechSynthesis.speak(msg);
            </script>
        """, height=0)
        
        st.info("📲 Outbound Alert Route: Emergency GPS coordinates compiled and pushed to designated emergency network channels.")
