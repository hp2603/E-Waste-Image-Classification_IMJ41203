# E-Waste Image Classification Using Deep Learning

## 1. Project Description

This project develops an image classification system for identifying different types of electronic waste (e-waste) using deep learning techniques.

Three deep learning models are implemented, trained and evaluated:

- Custom Convolutional Neural Network (CNN)
- VGG16
- ResNet50

The models are compared based on their classification performance, model size and inference time. ResNet50 is selected as the final model and deployed through a Streamlit web application.

## 2. Dataset

**Dataset Name:** E-Waste Image Dataset  
**Source:** Kaggle  
**Dataset URL:** https://www.kaggle.com/datasets/akshat103/e-waste-image-dataset

The dataset contains 10 e-waste categories:

1. Battery
2. Keyboard
3. Microwave
4. Mobile
5. Mouse
6. PCB
7. Player
8. Printer
9. Television
10. Washing Machine

**Dataset split:**

| Dataset | Number of Images |
|---|---:|
| Training | 2,400 |
| Validation | 300 |
| Testing | 300 |
| **Total** | **3,000** |

Download the dataset from Kaggle and follow the dataset preparation instructions in the Jupyter Notebook.

## 3. Repository Contents

| File | Description |
|---|---|
| `AI_assignment2_LHP.ipynb` | Implementation, training and evaluation of the three deep learning models |
| `app.py` | Streamlit dashboard source code |
| `resnet50_final.keras` | Trained ResNet50 model |
| `class_names.json` | Classification category names |
| `requirements.txt` | Required Python libraries |
| `.gitattributes` | Git configuration for large files |

## 4. Installation

Clone this repository:

```bash
git clone https://github.com/hp2603/E-Waste-Image-Classification_IMJ41203.git
cd E-Waste-Image-Classification_IMJ41203
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 5. Running the Deep Learning Notebook

Open `AI_assignment2_LHP.ipynb` using Google Colab or Jupyter Notebook.

Download and prepare the Kaggle dataset according to the notebook instructions. Run the notebook cells to implement, train and evaluate the Custom CNN, VGG16 and ResNet50 models.

## 6. Running the Streamlit Dashboard

After installing the dependencies and ensuring the trained model file is available in the project directory, run:

```bash
streamlit run app.py
```

The dashboard supports image upload and camera capture for e-waste classification.

It displays:
- Predicted e-waste category
- Prediction confidence
- Inference time
- Confidence scores
- PDF classification report download

## 7. Live Dashboard

Access the deployed application here:

https://e-waste-image-classificationimj41203.streamlit.app/

## 8. Selected Model

ResNet50 was selected as the final model based on its evaluation performance.

| Model | Test Accuracy |
|---|---:|
| Custom CNN | 53.00% |
| VGG16 | 91.33% |
| ResNet50 | 96.00% |

