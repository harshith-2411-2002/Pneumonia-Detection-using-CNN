import base64

import streamlit as st
from PIL import ImageOps, Image
import numpy as np
def set_background(image_file):
    with open(image_file, "rb") as f:
        img_data = f.read()
    b64_encoded = base64.b64encode(img_data).decode()
    style = f"""
        <style>
        .stApp {{
            background-image: url(data:image/png;base64,{b64_encoded});
            background-size: cover;
        }}
        </style>
    """
    st.markdown(style, unsafe_allow_html=True)
def classify(image, model, class_names):
    # convert image to (224, 224)
    #image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
    image = ImageOps.fit(image, (256, 256), Image.Resampling.LANCZOS)
    image_array = np.asarray(image)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
    data = np.ndarray(shape=(1, 256, 256, 3), dtype=np.float32)
    data[0] = normalized_image_array
    prediction1 = model.predict(data)
    index = 0 if prediction1[0][0] > 0.5 else 1
    class_name = class_names[index]
    #confidence_score = prediction1[0][index]
    return class_name#confidence_score
