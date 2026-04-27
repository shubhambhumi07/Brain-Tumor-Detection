## 🧠 Brain Tumor Detection with Deep Learning

A web application built with **TensorFlow**, **Keras**, and **Streamlit** that detects brain tumors from MRI images using a fine-tuned **MobileNetV2** model.

---

### ✨ Features

* Upload any MRI image (`.jpg`, `.jpeg`, `.png`)
* Instant prediction with confidence score and visual bar
* MRI validation gate — rejects non-MRI uploads
* Built using **MobileNetV2** transfer learning (frozen → fine-tuned)
* Class-weight balancing for imbalanced datasets
* AUC-ROC, F1, sensitivity & specificity reported at training time
* Lightweight and ready for deployment

---

### 🧰 Tech Stack

* Python 3.9+
* TensorFlow / Keras
* Streamlit
* MobileNetV2 (pretrained on ImageNet)
* scikit-learn
* OpenCV / PIL / NumPy

---

### 📁 Project Structure

```
.
├── app.py                            # Streamlit web app
├── train_model.py                    # Training script
├── split_dataset.py                  # Train/val/test split
├── combine_datasets.py               # Merge Figshare + Kaggle datasets
├── mat_to_jpg.py                     # Convert .mat MRI files to .jpg
├── trained_models/
│   └── brain_tumor_model.keras       # Trained model (modern format)
├── datasets/
│   └── combined_dataset_split/       # Split dataset (train/val/test)
├── requirements.txt
└── README.md
```

---

### 🔧 Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/shubhambhumi07/Brain_Tumor_Detection.git
   cd Brain_Tumor_Detection
   ```

2. **Create and activate virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare datasets** (first-time setup only)
   ```bash
   python mat_to_jpg.py         # Convert Figshare .mat → .jpg
   python combine_datasets.py   # Merge both datasets
   python split_dataset.py      # Create train/val/test split
   ```

5. **Train the model**
   ```bash
   python train_model.py
   ```

6. **Run the app**
   ```bash
   streamlit run app.py
   ```
   > To use a custom model path: `MODEL_PATH=path/to/model.keras streamlit run app.py`

---

### 🏋️ Training Details

| Setting | Value |
|---|---|
| Base Model | MobileNetV2 (ImageNet weights) |
| Phase 1 Epochs | Up to 50 (EarlyStopping, patience=5) |
| Phase 2 Epochs | Up to 30 (EarlyStopping, patience=5) |
| Optimizer | Adam → Adam(1e-5) for fine-tuning |
| Class Balancing | compute_class_weight (sklearn) |
| Augmentation | Rotation, zoom, flip, shifts |
| Saved Format | `.keras` (TF2 modern format) |

---

### 📦 Requirements

See `requirements.txt`. Key packages:

```
tensorflow>=2.9
streamlit
numpy
pillow
opencv-python
scikit-learn
```

---

### 🌐 Deployment

To deploy on **Streamlit Cloud**:

1. Push to GitHub
2. Go to [https://streamlit.io/cloud](https://streamlit.io/cloud)
3. Connect repo and set `MODEL_PATH` as a secret environment variable

---

### 🤝 Acknowledgements

* MRI dataset from Kaggle & Figshare
* MobileNetV2 by Google
* Inspired by medical image classification research

---

### 📬 Contact

**Shubham Singh** — [shubhamsinghbhumi@gmail.com](mailto:shubhamsinghbhumi@gmail.com) — [@shubhambhumi07](https://github.com/shubhambhumi07)
