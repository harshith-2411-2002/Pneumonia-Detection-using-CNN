import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

from util_without_filter import classify, set_background  # keep if you actually use set_background
from utilrandom import find_out

st.set_page_config(page_title="Pneumonia classification", layout="centered")
st.title('Pneumonia classification')
st.header('Please upload a chest X-ray image')

# ---- Load labels safely ----
try:
    with open('./labels.txt', 'r', encoding='utf-8') as f:
        # lines like: "0 NORMAL" or "1 PNEUMONIA" etc.
        class_names = [line.strip().split(maxsplit=1)[-1] for line in f if line.strip()]
except FileNotFoundError:
    class_names = []

# ---- Cache the model (important for Streamlit) ----
@st.cache_resource
def get_model():
    # compile=False avoids old 'reduction="auto"' configs embedded in legacy .h5
    return load_model('./CNN_imageclassifier.h5', compile=False)

# attempt to load model once
try:
    model = get_model()
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

# ---- File input ----
file = st.file_uploader('', type=['jpeg', 'jpg', 'png'])

if file is not None:
    try:
        image = Image.open(file).convert('RGB')
    except Exception as e:
        st.error(f"Could not read image: {e}")
        st.stop()

    st.image(image, use_container_width=True)

    # pre-check from your util
    find_name = find_out(image)
    st.write(f"## it is {find_name}")

    # classify() should internally handle preprocess + model.predict
    try:
        class_name = classify(image, model, class_names)
        st.write(f"## CNN Classifier predicted it as {class_name}")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
