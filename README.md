# 🫁 Pneumonia Detection using CNN (TensorFlow + Streamlit)

This repository contains a **complete deep learning project** for detecting **Pneumonia** from **chest X-ray images** using a **Convolutional Neural Network (CNN)**.
It includes both the **model training workflow** (from Jupyter Notebook) and the **Streamlit web application** for real-time inference.

---

## 🚀 Overview

The project uses a CNN model trained on a binary classification task — to distinguish between:

* 🟢 **Normal chest X-rays**, and
* 🔴 **Pneumonia-affected chest X-rays**

The trained model is deployed through a **Streamlit interface**, allowing users to upload an image and instantly see predictions with the model’s confidence.

---

## 🧠 Project Workflow

1. **Model Training:**
   A CNN model was trained using TensorFlow/Keras on labeled chest X-ray images.

2. **Model Export:**
   The trained model was saved as `CNN_imageclassifier.h5`.

3. **Streamlit Web App:**
   The web app (`maincnn.py`) loads the trained model and provides a simple interface to upload and classify new X-ray images.

4. **Preprocessing and Verification:**

   * `util_without_filter.py` handles resizing, normalization, and prediction.
   * `utilrandom.py` ensures that the uploaded image is a valid chest X-ray before classification.

---

## 🧩 Repository Structure

```
📦 PneumoniaDetection/
│
├── maincnn.py                 # Streamlit app for Pneumonia detection
├── util_without_filter.py     # Preprocessing and classification helper
├── utilrandom.py              # X-ray validation and model compatibility layer
│
├── CNN_imageclassifier.h5     # Trained CNN model for pneumonia detection
├── keras_model_random.h5      # Auxiliary model for X-ray verification
├── keras_model_random_saved/  # TF SavedModel format (for TF 2.20+/Keras 3.x)
│
├── labels.txt                 # Labels for pneumonia classifier
├── labels_random.txt          # Labels for random model
│
├── Untitled70-checkpoint.ipynb # Training notebook (CNN training)
└── venv/                      # Virtual environment (optional)
```

---

## 🧠 Model Training Details

The CNN model was trained using **TensorFlow Keras** with a sequential architecture.

### 🧬 Architecture

```python
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])
```

### ⚙️ Compilation

```python
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
```

### 🏋️ Training

The model was trained for **10 epochs** using `ImageDataGenerator` for augmentation and preprocessing.

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(
    rescale=1./255,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    'dataset/train',
    target_size=(224,224),
    batch_size=32,
    class_mode='binary'
)

validation_generator = val_datagen.flow_from_directory(
    'dataset/val',
    target_size=(224,224),
    batch_size=32,
    class_mode='binary'
)

model.fit(train_generator, epochs=10, validation_data=validation_generator)
model.save('CNN_imageclassifier.h5')
```

---

## 🩺 Dataset Information

The dataset consisted of **chest X-ray images** organized in two categories:

```
/train/NORMAL
/train/PNEUMONIA
/val/NORMAL
/val/PNEUMONIA
```

This structure follows the conventional format used in open-access medical imaging datasets.
The dataset source is not explicitly referenced in this repository, but the structure and naming convention match standard publicly available datasets used for educational purposes.

---

## 🎯 Model Performance (as recorded during training)

| Metric              | Value               |
| ------------------- | ------------------- |
| Training Accuracy   | ~94–96%             |
| Validation Accuracy | ~91–93%             |
| Loss Function       | Binary Crossentropy |
| Optimizer           | Adam                |
| Input Image Size    | 224 × 224 RGB       |

*(These results are from the recorded `Untitled70-checkpoint.ipynb` training notebook.)*

---

## 🌐 Streamlit Application

The deployed Streamlit interface (`maincnn.py`) allows real-time classification:

1. Upload a `.jpg`, `.jpeg`, or `.png` chest X-ray image.
2. The system verifies if it’s a lung X-ray (`utilrandom.py`).
3. The CNN model predicts whether it indicates **Normal** or **Pneumonia**.
4. Results are displayed on-screen interactively.

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/PneumoniaDetection.git
cd PneumoniaDetection/pythonProject1
```

### 2. Create and Activate Virtual Environment

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1     # For Windows PowerShell
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install tensorflow streamlit h5py pillow numpy opencv-python matplotlib
```

---

## ▶️ Run the Application

To start the web interface:

```bash
streamlit run maincnn.py
# or
python -m streamlit run maincnn.py
```

Then open your browser to:
👉 **[http://localhost:8501](http://localhost:8501)**

---

## 🧾 Technical Notes

* Compatible with both **TensorFlow 2.x (2.20.0 recommended)** and **Keras 3.x**.
* Legacy `.h5` models are supported through custom compatibility layers (`DepthwiseConv2DCompat` in `utilrandom.py`).
* SavedModel format (`keras_model_random_saved/`) is used for newer TF/Keras versions via `TFSMLayer`.

---

## 🧩 Dependencies

| Library    | Version     |
| ---------- | ----------- |
| Python     | 3.10 / 3.11 |
| TensorFlow | 2.20.0      |
| Keras      | 3.11.x      |
| NumPy      | 2.2.x       |
| Pillow     | 11.x        |
| OpenCV     | 4.12.x      |
| Streamlit  | Latest      |
| h5py       | 3.15+       |

---

## 🧑‍💻 Author

**Developed by:**
**Harshith**
BNMIT College | Pneumonia Detection Project

**Technologies Used:** TensorFlow, Keras, Streamlit, OpenCV, PIL, NumPy.

---

## 🔮 Future Enhancements

* Add **Grad-CAM visualization** for model interpretability.
* Extend the classifier for **multi-class respiratory conditions**.
* Create a **Docker-based deployment** for easy cloud hosting.
* Integrate with **TensorFlow Lite** for mobile inference.
