
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import time

from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input

# Page configuration
st.set_page_config(
    page_title="E-Waste Image Classification",
    page_icon="♻️",
    layout="wide"
)

# Load class names
with open("class_names.json", "r") as f:
    class_names = json.load(f)

# Load trained model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "resnet50_final.keras",
        custom_objects={
            "preprocess_input": preprocess_input
        },
        compile=False
    )
    return model

# Dashboard title
st.title("♻️ E-Waste Image Classification")
st.write(
    "Upload an e-waste image to identify its category "
    "using the trained ResNet50 deep learning model."
)

st.divider()

# Load model
try:
    model = load_model()
    st.success("ResNet50 model loaded successfully.")
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# Image upload
uploaded_file = st.file_uploader(
    "Upload an e-waste image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        # Read and convert image
        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Uploaded Image")
            st.image(image, use_container_width=True)

        # Preprocess image
        resized_image = image.resize((224, 224))
        image_array = np.array(resized_image).astype("float32")
        image_array = np.expand_dims(image_array, axis=0)

        # Perform prediction
        with st.spinner("Classifying image..."):
            start_time = time.perf_counter()

            predictions = model.predict(
                image_array,
                verbose=0
            )

            end_time = time.perf_counter()

        # Calculate results
        inference_time = (end_time - start_time) * 1000

        predicted_index = int(np.argmax(predictions[0]))
        predicted_class = class_names[predicted_index]
        confidence = float(predictions[0][predicted_index]) * 100

        with col2:
            st.subheader("Classification Results")

            st.metric(
                "Predicted Category",
                predicted_class
            )

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

            st.metric(
                "Inference Time",
                f"{inference_time:.2f} ms"
            )

        # Display confidence for all classes
        st.divider()
        st.subheader("Class Confidence")

        confidence_data = {
            class_names[i]: float(predictions[0][i])
            for i in range(len(class_names))
        }

        st.bar_chart(confidence_data)

    except Exception as e:
        st.error(
            "The uploaded file could not be processed. "
            "Please upload a valid JPG, JPEG or PNG image."
        )
        st.caption(f"Error details: {e}")

else:
    st.info("Please upload an image to start classification.")
