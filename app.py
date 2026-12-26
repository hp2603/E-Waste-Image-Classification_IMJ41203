
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import time
import io
import html

from datetime import datetime
from PIL import Image as PILImage

from tensorflow.keras.applications.resnet50 import preprocess_input

# PDF generation
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as PDFImage
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="E-Waste Image Classification",
    page_icon="♻️",
    layout="wide"
)

# --------------------------------------------------
# LOAD CLASS NAMES
# --------------------------------------------------

with open("class_names.json", "r") as f:
    class_names = json.load(f)


# --------------------------------------------------
# LOAD TRAINED RESNET50 MODEL
# --------------------------------------------------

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


# --------------------------------------------------
# PDF REPORT GENERATION FUNCTION
# --------------------------------------------------

def generate_pdf_report(
    image,
    filename,
    predicted_class,
    confidence,
    inference_time,
    confidence_scores,
    prediction_datetime
):

    pdf_buffer = io.BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=19,
        leading=24,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#176B45"),
        spaceAfter=8
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=10,
        alignment=TA_CENTER,
        textColor=colors.grey,
        spaceAfter=18
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#176B45"),
        spaceBefore=12,
        spaceAfter=8
    )

    normal_style = styles["BodyText"]

    elements = []

    # Report title
    elements.append(
        Paragraph(
            "E-WASTE IMAGE CLASSIFICATION REPORT",
            title_style
        )
    )

    elements.append(
        Paragraph(
            "Deep Learning Prediction Results using ResNet50",
            subtitle_style
        )
    )

    elements.append(Spacer(1, 5))

    # Uploaded image
    elements.append(
        Paragraph("1. Uploaded Image", heading_style)
    )

    image_buffer = io.BytesIO()
    image.save(image_buffer, format="PNG")
    image_buffer.seek(0)

    pdf_image = PDFImage(
        image_buffer,
        width=65 * mm,
        height=65 * mm,
        kind="proportional"
    )

    elements.append(pdf_image)
    elements.append(Spacer(1, 8))

    # Prediction results
    elements.append(
        Paragraph("2. Classification Results", heading_style)
    )

    safe_filename = html.escape(filename)

    result_data = [
        ["Information", "Result"],
        ["Image Filename", safe_filename],
        ["Predicted Category", predicted_class],
        ["Prediction Confidence", f"{confidence:.2f}%"],
        ["Inference Time", f"{inference_time:.2f} ms"],
        ["Model Used", "ResNet50"],
        ["Prediction Date and Time", prediction_datetime]
    ]

    result_table = Table(
        result_data,
        colWidths=[65 * mm, 95 * mm]
    )

    result_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#176B45")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
            ("BACKGROUND", (0, 1), (-1, -1),
             colors.HexColor("#F2F6F3")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 8)
        ])
    )

    elements.append(result_table)
    elements.append(Spacer(1, 12))

    # Confidence scores for all classes
    elements.append(
        Paragraph("3. Confidence Scores for All Categories",
                  heading_style)
    )

    score_data = [
        ["Category", "Confidence"]
    ]

    sorted_scores = sorted(
        confidence_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    for category, score in sorted_scores:
        score_data.append([
            category,
            f"{score * 100:.2f}%"
        ])

    score_table = Table(
        score_data,
        colWidths=[95 * mm, 65 * mm]
    )

    score_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#176B45")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("BACKGROUND", (0, 1), (-1, -1),
             colors.HexColor("#F2F6F3")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (1, 0), (1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6)
        ])
    )

    elements.append(score_table)
    elements.append(Spacer(1, 15))

    # Report notes
    elements.append(
        Paragraph("4. Report Notes", heading_style)
    )

    elements.append(
        Paragraph(
            "This report was automatically generated by the "
            "E-Waste Image Classification Dashboard. The ResNet50 "
            "deep learning model was used to predict the category "
            "of the uploaded image. The confidence score represents "
            "the model's predicted probability for each category. "
            "Inference time measures the model prediction operation "
            "and does not include the complete application processing time.",
            normal_style
        )
    )

    elements.append(Spacer(1, 12))

    elements.append(
        Paragraph(
            "End of Report",
            ParagraphStyle(
                "EndNote",
                parent=styles["Normal"],
                alignment=TA_CENTER,
                textColor=colors.grey,
                fontSize=9
            )
        )
    )

    # Generate PDF
    document.build(elements)

    pdf_buffer.seek(0)

    return pdf_buffer.getvalue()


# --------------------------------------------------
# DASHBOARD TITLE
# --------------------------------------------------

st.title("♻️ E-Waste Image Classification")

st.write(
    "Upload an e-waste image to identify its category "
    "using the trained ResNet50 deep learning model."
)

st.caption(
    "Supported categories: Battery, Keyboard, Microwave, "
    "Mobile, Mouse, PCB, Player, Printer, Television "
    "and Washing Machine."
)

st.divider()


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

try:

    model = load_model()

    st.success("ResNet50 model loaded successfully.")

except Exception as e:

    st.error(f"Unable to load model: {e}")
    st.stop()


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload an e-waste image",
    type=["jpg", "jpeg", "png"]
)

input_method = st.radio(
    "Select Image Input Method",
    ["Upload Image", "Camera Capture"],
    horizontal=True,
    key="input_method"
)

if input_method == "Upload Image":
    uploaded_file = st.file_uploader(
        "Upload an e-waste image",
        type=["jpg", "jpeg", "png"],
        key="image_uploader"
    )

else:
    uploaded_file = st.camera_input(
        "Capture an e-waste image",
        key="camera_capture"
    )


# --------------------------------------------------
# IMAGE CLASSIFICATION
# --------------------------------------------------

if uploaded_file is not None:

    try:

        # Read uploaded image
        image = PILImage.open(
            uploaded_file
        ).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Uploaded Image")

            st.image(
                image,
                use_container_width=True
            )

        # Preprocess image
        resized_image = image.resize((224, 224))

        image_array = np.array(
            resized_image
        ).astype("float32")

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # Perform prediction
        with st.spinner("Classifying image..."):

            start_time = time.perf_counter()

            predictions = model.predict(
                image_array,
                verbose=0
            )

            end_time = time.perf_counter()

        # Calculate inference time
        inference_time = (
            end_time - start_time
        ) * 1000

        # Validate prediction output
        if (
            predictions.ndim != 2
            or predictions.shape[0] != 1
            or predictions.shape[1] != len(class_names)
            or not np.all(np.isfinite(predictions))
        ):
            st.error("The model returned an invalid prediction.")
            st.stop()

        # Get predicted category
        predicted_index = int(
            np.argmax(predictions[0])
        )

        predicted_class = class_names[
            predicted_index
        ]

        confidence = float(
            predictions[0][predicted_index]
        ) * 100

        # Confidence scores
        confidence_data = {
            class_names[i]: float(predictions[0][i])
            for i in range(len(class_names))
        }

        prediction_datetime = datetime.now().astimezone().strftime(
            "%d %B %Y, %I:%M:%S %p %Z"
        )

        # Display results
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

        # Display confidence chart
        st.divider()

        st.subheader("Class Confidence")

        st.bar_chart(confidence_data)

        # --------------------------------------------------
        # PDF DOWNLOAD
        # --------------------------------------------------

        st.divider()

        st.subheader("Download Classification Report")

        st.write(
            "Download a PDF report containing the uploaded "
            "image and its classification results."
        )

        pdf_report = generate_pdf_report(
            image=image,
            filename=uploaded_file.name,
            predicted_class=predicted_class,
            confidence=confidence,
            inference_time=inference_time,
            confidence_scores=confidence_data,
            prediction_datetime=prediction_datetime
        )

        st.download_button(
            label="📄 Download PDF Report",
            data=pdf_report,
            file_name="E_Waste_Classification_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

    except Exception as e:

        st.error(
            "The uploaded file could not be processed. "
            "Please upload a valid JPG, JPEG or PNG image."
        )

        st.caption(f"Error details: {e}")

else:

    st.info(
        "Please upload an image to start classification."
    )
