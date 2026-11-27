import streamlit as st
import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(
    page_title="HeartCare AI Ecosystem",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ HeartCare AI: 3-Tier Preventive & Crisis System")
st.markdown("### First-Year Hackathon Working Prototype")

st.info(
    "⚠️ Prototype Notice: This application is an educational hackathon "
    "prototype. It does not provide a medical diagnosis or replace a "
    "qualified healthcare professional."
)


@st.cache_resource
def train_heart_model():

    try:
        df = pd.read_csv("heart.csv")

        feature_cols = [
            "age",
            "chol",
            "thalach",
            "trestbps"
        ]

        required_cols = feature_cols + ["target"]

        missing_cols = [
            col for col in required_cols
            if col not in df.columns
        ]

        if missing_cols:
            return (
                None,
                None,
                False,
                "Missing columns in heart.csv: "
                + ", ".join(missing_cols),
                None,
                None
            )

        df = df[required_cols].dropna()

        if len(df) < 20:
            return (
                None,
                None,
                False,
                "Not enough valid rows in heart.csv.",
                None,
                None
            )

        X = df[feature_cols]

        y = df["target"]

    
        if y.nunique() < 2:
            return (
                None,
                None,
                False,
                "The target column needs more than one class "
                "for the model to learn patterns.",
                None,
                None
            )


        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )


        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)


        model = LogisticRegression(
            C=0.5,
            max_iter=1000,
            random_state=42
        )

        model.fit(X_train_scaled, y_train)


        test_predictions = model.predict(X_test_scaled)

        accuracy = accuracy_score(
            y_test,
            test_predictions
        )


        return (
            model,
            scaler,
            True,
            "Success",
            accuracy,
            len(df)
        )

    except FileNotFoundError:

        return (
            None,
            None,
            False,
            "heart.csv was not found. "
            "Place heart.csv in the same folder as this Python file.",
            None,
            None
        )

    except Exception as e:

        return (
            None,
            None,
            False,
            str(e),
            None,
            None
        )


(
    ml_model,
    data_scaler,
    model_success,
    error_msg,
    model_accuracy,
    dataset_size
) = train_heart_model()



if model_success:

    st.sidebar.success(
        "✅ Real Dataset 'heart.csv' Loaded & Model Trained!"
    )

    st.sidebar.markdown("### 📊 Prototype Model Information")

    st.sidebar.write(
        f"Dataset rows used: **{dataset_size}**"
    )

    st.sidebar.write(
        f"Test-set accuracy: **{model_accuracy * 100:.1f}%**"
    )

    st.sidebar.caption(
        "Accuracy is calculated on a held-out portion of the "
        "dataset and should not be interpreted as clinical accuracy."
    )

else:

    st.sidebar.error(
        "⚠️ Running in Demo Simulation Mode."
    )

    st.sidebar.write(
        "Make sure 'heart.csv' is in the same folder "
        "as this Python file."
    )

    st.sidebar.caption(
        f"Error: {error_msg}"
    )


st.header(
    "🔍 Tier 1 & 2: Patient Risk Screening & Lifestyle Engine"
)

col1, col2 = st.columns(2)

with col1:

    st.subheader("Enter Patient Clinical Data")

    input_age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=45
    )

    input_chol = st.number_input(
        "Serum Cholesterol (mg/dl) [chol]",
        min_value=100,
        max_value=600,
        value=210
    )

    input_thalach = st.number_input(
        "Maximum Heart Rate Achieved [thalach]",
        min_value=60,
        max_value=220,
        value=150
    )

    input_trestbps = st.number_input(
        "Resting Blood Pressure (mm Hg) [trestbps]",
        min_value=80,
        max_value=220,
        value=120
    )


    if st.button(
        "Predict Health Status",
        type="secondary"
    ):


        if input_age <= 0:

            st.warning(
                "Please enter a valid age."
            )

        elif input_chol <= 0:

            st.warning(
                "Please enter a valid cholesterol value."
            )

        elif input_thalach <= 0:

            st.warning(
                "Please enter a valid maximum heart rate."
            )

        elif input_trestbps <= 0:

            st.warning(
                "Please enter a valid blood pressure value."
            )

        else:

            if model_success and ml_model is not None:

                user_data = pd.DataFrame(
                    [[
                        input_age,
                        input_chol,
                        input_thalach,
                        input_trestbps
                    ]],
                    columns=[
                        "age",
                        "chol",
                        "thalach",
                        "trestbps"
                    ]
                )

                
                user_data_scaled = data_scaler.transform(
                    user_data
                )

                model_prediction = ml_model.predict(
                    user_data_scaled
                )[0]

                probabilities = ml_model.predict_proba(
                    user_data_scaled
                )[0]


                classes = list(
                    ml_model.classes_
                )

                if model_prediction in classes:

                    predicted_index = classes.index(
                        model_prediction
                    )

                    model_score = probabilities[
                        predicted_index
                    ]

                else:

                    model_score = 0.5

                risk_score = int(
                    model_score * 100
                )

            
            else:

                risk_score = 0

                if input_age > 50:
                    risk_score += 25

                if input_chol > 240:
                    risk_score += 35

                if input_thalach > 160:
                    risk_score += 20

                if input_trestbps > 140:
                    risk_score += 20

                # Keep score between 0 and 100
                risk_score = min(
                    risk_score,
                    100
                )


            st.session_state["risk"] = risk_score

            st.session_state["chol"] = input_chol

            st.session_state["trestbps"] = input_trestbps

            st.session_state["model_prediction_ready"] = True


with col2:

    st.subheader(
        "AI Health Screening & Recommendations"
    )

    if "risk" in st.session_state:

        risk = st.session_state["risk"]


        st.metric(
            label="Prototype Cardiovascular Screening Score",
            value=f"{risk}%"
        )

        st.caption(
            "This percentage is a model/demo screening score, "
            "not a diagnosis or clinically validated probability."
        )


        if risk >= 50:

            st.error(
                "⚠️ HIGHER SCREENING SCORE"
            )

            st.markdown(
                "### 🥗 General Diet & Lifestyle Information:"
            )

            st.markdown(
                "- **Diet:** Consider a balanced, "
                "lower-sodium eating pattern with plenty of "
                "vegetables, fruits, whole grains and lean proteins."
            )

            st.markdown(
                "- **Foods to Include:** Oats, vegetables, "
                "fruits, legumes, nuts, olive oil and fish "
                "can be part of a heart-healthy diet."
            )

            if st.session_state["chol"] > 240:

                st.markdown(
                    "- **Cholesterol Notice:** Consider limiting "
                    "trans fats and heavily processed foods and "
                    "discuss cholesterol management with a "
                    "healthcare professional."
                )

            if st.session_state["trestbps"] > 130:

                st.markdown(
                    "- **Blood Pressure Notice:** Reducing "
                    "excess sodium and maintaining a balanced "
                    "diet may support healthy blood pressure. "
                    "Discuss persistent high readings with a "
                    "healthcare professional."
                )

            st.warning(
                "If the person has concerning symptoms such as "
                "chest pain, severe breathing difficulty, fainting, "
                "or sudden weakness, seek emergency medical care."
            )


        else:

            st.success(
                "✅ LOWER / MODERATE SCREENING SCORE"
            )

            st.markdown(
                "### 🍏 General Wellness Information:"
            )

            st.markdown(
                "- Maintain regular physical activity appropriate "
                "for your health and fitness level."
            )

            st.markdown(
                "- Eat a balanced diet containing vegetables, "
                "fruits, whole grains and suitable protein sources."
            )

            st.markdown(
                "- Maintain healthy sleep habits and manage "
                "stress where possible."
            )

            st.info(
                "A lower prototype score does not guarantee that "
                "a person has no cardiovascular condition."
            )

    else:

        st.info(
            "Input patient parameters on the left to generate "
            "the prototype screening result and lifestyle information."
        )

st.divider()



st.header(
    "🚨 Tier 3: Emergency & Voice-Triggered Bystander Assistant"
)

st.subheader(
    "🎙️ Live Bystander Voice Activation Loop"
)

st.write(
    "Test Environment: Shout **'HELP'**, **'HEART ATTACK'**, "
    "or **'EMERGENCY'** near your microphone to trigger "
    "the emergency guidance."
)

st.caption(
    "Microphone access and speech recognition depend on browser "
    "support and user permissions."
)



voice_trigger_html = """
<script>

const SpeechRecognition =
    window.SpeechRecognition ||
    window.webkitSpeechRecognition;

if (SpeechRecognition) {

    const recognition = new SpeechRecognition();

    recognition.continuous = true;
    recognition.interimResults = false;
    recognition.lang = "en-US";

    recognition.onresult = function(event) {

        const transcript =
            event.results[event.resultIndex][0]
            .transcript
            .toLowerCase();

        if (
            transcript.includes("help") ||
            transcript.includes("heart attack") ||
            transcript.includes("emergency")
        ) {

            const msg = new SpeechSynthesisUtterance(
                "Emergency activated. "
                + "Call emergency services immediately. "
                + "Stay with the patient. "
                + "If the patient is unresponsive and not breathing normally, "
                + "start CPR and use an AED if available. "
                + "Follow the emergency dispatcher's instructions."
            );

            msg.rate = 0.9;

            window.speechSynthesis.speak(msg);

            alert(
                "🔴 DISTRESS COMMAND DETECTED: "
                + "App triggered via keyword -> "
                + transcript
            );
        }
    };

    recognition.onerror = function(event) {

        console.log(
            "Speech recognition error:",
            event.error
        );

    };

    recognition.start();

} else {

    console.log(
        "Speech recognition is not supported by this browser."
    );

}

</script>
"""

st.components.v1.html(
    voice_trigger_html,
    height=0
)



st.subheader(
    "📱 Fall Detection Sensor Simulation "
    "(False-Alarm Protection Test)"
)

c1, c2 = st.columns(2)



with c1:

    if st.button(
        "⚠️ Simulate Normal Phone Drop "
        "(False Alarm Test)",
        use_container_width=True
    ):

        st.warning(
            "💥 Impact registered... "
            "Monitoring sensor stability values..."
        )

        time.sleep(1.5)

        st.success(
            "🔄 Motion Restored! "
            "User successfully handled the phone. "
            "System standby reset safely."
        )



with c2:

    if st.button(
        "🚨 Simulate Real Patient Collapse "
        "(Unconscious Test)",
        type="primary",
        use_container_width=True
    ):

        st.error(
            "💥 Severe Impact Detected! "
            "Zero coordinate variance registered."
        )

        countdown_place = st.empty()

        for i in range(5, 0, -1):

            countdown_place.metric(
                label=(
                    "⚠️ PATIENT UNRESPONSIVE - "
                    "BROADCASTING EMERGENCY AUDIO IN"
                ),
                value=f"{i}s"
            )

            time.sleep(1)

        countdown_place.empty()

        st.error(
            "🔴 SOS PROTOCOL EXECUTED! "
            "Activating hands-free emergency guidance."
        )


        st.components.v1.html(
            """
            <script>

            const msg = new SpeechSynthesisUtterance(
                "Emergency guidance initiated. "
                + "Call emergency services immediately. "
                + "Check whether the patient is responsive "
                + "and breathing normally. "
                + "If the patient is unresponsive and not breathing normally, "
                + "begin CPR and use an AED if one is available. "
                + "Follow emergency dispatcher instructions."
            );

            msg.rate = 0.85;

            window.speechSynthesis.speak(msg);

            </script>
            """,
            height=0
        )


        st.info(
            "📲 Demo Alert Route: "
            "In a real deployment, emergency location and "
            "designated-contact information could be sent through "
            "an authorized emergency-service integration."
        )

        st.caption(
            "Current hackathon version: emergency location "
            "transmission is simulated and does not actually "
            "contact emergency services."
        )


st.divider()

st.caption(
    "❤️ HeartCare AI — First-Year CSE Hackathon Prototype | "
    "Educational Demonstration Only"
)