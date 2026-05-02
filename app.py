import streamlit as st
from PIL import Image
import time
import numpy as np
import tensorflow as tf
import cv2

# Load the trained model
model = tf.keras.models.load_model('/content/model.h5')

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Face Mask Detection",
    page_icon="😷",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main {
    background: linear-gradient(to right, #1e3c72, #2a5298); /* Deep blue gradient */
    color: white;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
.title {
    text-align: center;
    font-size: 45px;
    font-weight: bold;
    color: #f0f2f6; /* Light grey */
    text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
    margin-bottom: 20px;
}
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #c9d6df; /* Muted light blue */
    margin-bottom: 30px;
}
.result-box {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    margin-top: 30px;
    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.4);
    transition: all 0.3s ease-in-out;
}
.mask {
    background-color: #2ECC71; /* Emerald Green */
    color: white;
    border: 2px solid #28A745;
}
.no-mask {
    background-color: #E74C3C; /* Alizarin Red */
    color: white;
    border: 2px solid #DC3545;
}
.stRadio > label {
    font-size: 18px;
    font-weight: bold;
    color: #f0f2f6;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<p class="title">😷 Face Mask Detection System</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload an image or use camera to detect mask</p>', unsafe_allow_html=True)

st.divider()

# ---------------- INPUT OPTIONS ----------------
option = st.radio("Choose Input Method:", ["Upload Image", "Use Camera"])

image = None

if option == "Upload Image":
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])
    if uploaded_file:
        image = Image.open(uploaded_file)

elif option == "Use Camera":
    camera_image = st.camera_input("Take a Picture")
    if camera_image:
        image = Image.open(camera_image)

# ---------------- DISPLAY IMAGE ----------------
if image:
    st.image(image, caption="Input Image", use_container_width=True)

    # ---------------- LOADING ----------------
    with st.spinner("Analyzing Image..."):
        time.sleep(2)

        # Preprocess the image for model prediction
        image = image.resize((128,128)) # Resize using PIL for consistency with training
        image = image.convert('RGB') # Ensure image is in RGB format
        input_image_array = np.array(image)
        input_image_scaled = input_image_array / 255
        input_image_reshaped = np.reshape(input_image_scaled, [1,128,128,3])

        # Make prediction
        prediction = model.predict(input_image_reshaped)
        st.write(f"Raw Prediction Output: {prediction}") # Debugging line
        prediction_label = np.argmax(prediction)

        # Determine result based on prediction
        if prediction_label == 1:
            result = "Mask"
        else:
            result = "No Mask"

    # ---------------- RESULT ----------------
    if result == "Mask":
        st.markdown('<div class="result-box mask">✅ Mask Detected</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="result-box no-mask">❌ No Mask Detected</div>', unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("📌 About")
st.sidebar.info(
    "This AI app detects whether a person is wearing a face mask using a CNN model."
)

st.sidebar.title("👨‍💻 Developer")
st.sidebar.write("Laraib Qandeel | ML Engineer")

st.sidebar.title("⚙️ Instructions")
st.sidebar.write("1. Upload image or use camera\n2. Wait for result\n3. See prediction")
