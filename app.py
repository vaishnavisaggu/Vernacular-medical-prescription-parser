import streamlit as st
import pytesseract
import cv2
import numpy as np
import pandas as pd
import re
from gtts import gTTS
from deep_translator import GoogleTranslator
from PIL import Image
import io

# ---------------- CONFIG ----------------
st.set_page_config(
    page_title="Vernacular Medical Prescription Parser",
    page_icon="💊",
    layout="wide"
)

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------------- BACKGROUND + PREMIUM CSS ----------------
st.markdown("""
<style>

/* Background Image */
.stApp {
    background-image: url("https://images.unsplash.com/photo-1588776814546-1ffcf47267a5");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

/* Light overlay for readability */
.stApp::before {
    content: "";
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: rgba(248, 250, 252, 0.90);
    z-index: 0;
}

/* Ensure content stays above overlay */
.block-container {
    position: relative;
    z-index: 1;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Title */
.main-title {
    font-size: 42px;
    font-weight: 700;
    text-align: center;
    color: #1F2937;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #4B5563;
    margin-bottom: 40px;
}

/* Card Design */
.card {
    background: rgba(255, 255, 255, 0.95);
    padding: 25px;
    border-radius: 20px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.08);
    margin-bottom: 25px;
}

/* Highlight Box */
.highlight-box {
    background: #E8F6F3;
    border-left: 6px solid #27AE60;
    padding: 15px;
    border-radius: 12px;
    font-size: 16px;
}

/* Buttons */
.stButton>button {
    background-color: #2E86C1;
    color: white;
    border-radius: 10px;
    padding: 12px 20px;
    font-size: 16px;
    font-weight: 600;
    border: none;
    transition: 0.3s ease;
}

.stButton>button:hover {
    background-color: #1F6FB2;
}

/* Section Titles */
.section-title {
    font-size: 22px;
    font-weight: 600;
    margin-top: 30px;
    margin-bottom: 15px;
    color: #1F2937;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    return pd.read_csv("data/medicine_dataset.csv")

df = load_data()

freq_map = {
    "bd": "twice daily after food",
    "tds": "three times daily after food",
    "od": "once daily after food",
    "1-0-1": "morning and night after food",
    "1-1-1": "morning afternoon and night",
}

# ---------------- PARSER ----------------
def parse_prescription(text):
    medicines = []
    lines = text.lower().split("\n")
    choices = df['name'].str.lower().tolist()

    for line in lines:
        dose_match = re.search(r"\d+\s?mg|\d+\s?iu", line)
        if not dose_match:
            continue

        dosage = dose_match.group()

        for med_name in choices:
            if med_name in line:
                med_row = df[df['name'].str.lower() == med_name].iloc[0]

                freq = "once daily"
                for key in freq_map:
                    if key in line:
                        freq = freq_map[key]
                        break

                instruction = (
                    f"Take 1 {med_row['standard_name']} tablet "
                    f"({dosage}) {freq}."
                )

                medicines.append({
                    "name": med_row['standard_name'],
                    "dosage": dosage,
                    "image": med_row['image_url'],
                    "instruction": instruction
                })

    return medicines

# ---------------- TRANSLATE + SPEAK ----------------
def speak(text, lang):
    translated = text
    if lang != "en":
        translated = GoogleTranslator(source='auto', target=lang).translate(text)

    tts = gTTS(text=translated, lang=lang)
    audio_bytes = io.BytesIO()
    tts.write_to_fp(audio_bytes)

    return audio_bytes.getvalue(), translated


# ---------------- HEADER ----------------
st.markdown('<div class="main-title">🏥 Vernacular Medical Prescription Parser</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered multilingual prescription assistant</div>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 1])

with col1:
    language = st.selectbox(
        "Select Language",
        ["English", "Telugu", "Hindi"]
    )

    lang_map = {
        "English": "en",
        "Telugu": "te",
        "Hindi": "hi"
    }

    uploaded = st.file_uploader(
        "Upload Prescription Image",
        type=["png", "jpg", "jpeg"]
    )

# ---------------- PROCESS ----------------
if uploaded:
    image = Image.open(uploaded)

    with col1:
        st.image(image, use_column_width=True)

    img = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    extracted_text = pytesseract.image_to_string(gray)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Extracted Text")
        st.write(extracted_text)
        st.markdown('</div>', unsafe_allow_html=True)

    meds = parse_prescription(extracted_text)

    if meds:
        st.markdown('<div class="section-title">Identified Medicines</div>', unsafe_allow_html=True)

        full_voice_text = ""

        for med in meds:
            st.markdown('<div class="card">', unsafe_allow_html=True)

            c1, c2 = st.columns([1, 3])

            with c1:
                st.image(med["image"], width=150)

            with c2:
                st.markdown(f"### {med['name']}")
                st.write(f"Dosage: {med['dosage']}")
                st.markdown(f'<div class="highlight-box">{med["instruction"]}</div>', unsafe_allow_html=True)

                full_voice_text += med["instruction"] + " "

            st.markdown('</div>', unsafe_allow_html=True)

        if full_voice_text:
            st.markdown('<div class="section-title">Voice Assistant</div>', unsafe_allow_html=True)

            audio, translated_text = speak(
                full_voice_text,
                lang_map[language]
            )

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.write(translated_text)
            st.audio(audio)
            st.markdown('</div>', unsafe_allow_html=True)

    else:
        st.warning("No valid medicines detected.")