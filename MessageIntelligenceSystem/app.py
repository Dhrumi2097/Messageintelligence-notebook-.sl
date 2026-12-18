import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
META_PATH = BASE_DIR / "models" / "model_metadata.pkl"

st.set_page_config(page_title="Message Intelligence System", page_icon="📩", layout="centered")
st.title("📩 Message Intelligence System")
st.write("Classify a message as **Legitimate** or **Spam** using the trained machine-learning model.")

@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    metadata = joblib.load(META_PATH)
    return model, metadata

try:
    model, metadata = load_assets()
except Exception as exc:
    st.error("Could not load the trained model. Check that the models folder is included.")
    st.exception(exc)
    st.stop()

with st.form("message_form"):
    message = st.text_area("Enter message text", placeholder="Type or paste a message here...")
    st.subheader("Message and sender details")
    col1, col2 = st.columns(2)
    with col1:
        message_length = st.number_input("Message length", min_value=0, value=0)
        word_count = st.number_input("Word count", min_value=0, value=0)
        num_urls = st.number_input("Number of URLs", min_value=0, value=0)
        num_digits = st.number_input("Number of digits", min_value=0, value=0)
        num_special_chars = st.number_input("Special characters", min_value=0, value=0)
        spam_keyword_score = st.number_input("Spam keyword score", min_value=0, value=0)
    with col2:
        legit_keyword_score = st.number_input("Legitimate keyword score", min_value=0, value=0)
        sender_activity_score = st.number_input("Sender activity score", min_value=0.0, value=0.0)
        sender_account_age_days = st.number_input("Sender account age (days)", min_value=0.0, value=0.0)
        messages_sent_last_24h = st.number_input("Messages sent in last 24 hours", min_value=0.0, value=0.0)
        hour_of_day = st.slider("Hour of day", min_value=0, max_value=23, value=12)
        day_of_week = st.selectbox("Day of week (0 = Monday)", list(range(7)), index=0)

    submitted = st.form_submit_button("🔍 Analyse Message", use_container_width=True)

if submitted:
    if not message.strip():
        st.warning("Please enter a message before analysing.")
    else:
        record = {
            "message_text": message,
            "message_length": message_length if message_length else len(message),
            "word_count": word_count if word_count else len(message.split()),
            "num_urls": num_urls,
            "num_digits": num_digits,
            "num_special_chars": num_special_chars,
            "spam_keyword_score": spam_keyword_score,
            "legit_keyword_score": legit_keyword_score,
            "sender_activity_score": sender_activity_score,
            "sender_account_age_days": sender_account_age_days,
            "messages_sent_last_24h": messages_sent_last_24h,
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week
        }
        input_df = pd.DataFrame([record])
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])

        st.divider()
        if prediction == 1:
            st.error("🚨 Prediction: SPAM MESSAGE")
        else:
            st.success("✅ Prediction: LEGITIMATE MESSAGE")
        st.metric("Estimated spam probability", f"{probability:.1%}")
        st.progress(probability)
        st.caption("This is a machine-learning prediction, not a guarantee. Review important messages manually.")
