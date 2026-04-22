![Python](https://img.shields.io/badge/Python-3.9-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![Status](https://img.shields.io/badge/Status-Production--Level-brightgreen)
![AI](https://img.shields.io/badge/AI-Healthcare-blueviolet)

# 🧠 DermaAI – AI-Powered Skin Cancer Detection System
### 🚀 End-to-End Deep Learning + Explainable AI + Full Stack Web Application

---

# 🎥 LIVE DEMO

👉 **[▶️ Watch Full Working Demo](https://drive.google.com/file/d/1L_Xb0QQlw8TY5RfXA9CyDGAYY5a0lTmJ/view?usp=sharing)**

---

# 🚨 1. PROBLEM STATEMENT (REAL-WORLD CONTEXT)

Skin cancer is one of the most dangerous and fast-growing diseases globally. Early detection is critical, but real-world challenges include:

- 👨‍⚕️ Limited availability of dermatologists  
- ⏳ Slow manual diagnosis process  
- 💰 High consultation costs  
- 🌍 Lack of healthcare access in rural areas  
- ❌ Human error in visual inspection  

👉 Therefore, a need exists for an **AI-based automated diagnostic system** that is:

✔ Fast  
✔ Accurate  
✔ Scalable  
✔ Explainable  
✔ Accessible  

---

# 🎯 2. PROJECT OBJECTIVE

The goal of **DermaAI** is to build a **real-world medical AI system** that:

- Detects 7 types of skin diseases  
- Provides instant predictions  
- Outputs confidence scores  
- Explains predictions using visual AI  
- Works through a full-stack web application  

---

# 🏗️ 3. SYSTEM ARCHITECTURE

```text
Frontend (HTML/CSS/JS)
        ↓
Image Upload Interface
        ↓
FastAPI Backend (/predict)
        ↓
Preprocessing (224x224 normalization)
        ↓
Deep Learning Model (ResNet50)
        ↓
Prediction + Confidence Score
        ↓
Grad-CAM Heatmap Generation
        ↓
Response sent to UI
```

---

# 🧬 4. DATASET INFORMATION

Dataset used: **HAM10000**

- 10,000 dermatoscopic images  
- 7 skin disease categories  

## 📥 Dataset Download

👉 **[⬇️ Download Dataset (Click Here)](https://drive.google.com/drive/folders/1OYYckMkPIIvbiCcprA0-2XuNO9tiPW7y)**

---

## 📁 Dataset Setup

```text
Place dataset inside:
DermaAI_Skin_Cancer_Detection_System/Data/

Final structure:

Data/
 ├── HAM10000_metadata.csv
 └── images/
```

---

# 🧹 5. DATA PREPROCESSING

- Image Resize → 224 × 224  
- Normalization (ImageNet mean/std)  

### Data Augmentation:

- Random Rotation  
- Horizontal Flip  
- Random Crop  

👉 Improves generalization + reduces overfitting  

---

# 🧠 6. DEEP LEARNING MODEL

### Base Architecture:
👉 ResNet50  

### 🔧 Model Design:
2048 → 512 → 256 → 128 → 7 classes  

### ⚙️ Training Strategy:

- Transfer Learning (ImageNet pretrained)  
- Fine-tuning (Layer4 unfrozen)  
- Dropout (0.2)  
- Weighted CrossEntropy Loss  
- Adam Optimizer  
- StepLR Scheduler  
- Gradient Clipping  

---

# 📈 7. TRAINING RESULTS (50 EPOCHS)

### 🎯 Final Performance

- 🟢 Train Accuracy: ~89.6%  
- 🟢 Test Accuracy: ~87.3%  

### 📊 Learning Behavior

- Early Epochs: fast learning (30% → 60%)  
- Middle Phase: stable improvement  
- Final Phase: strong convergence  

---

# 📊 8. EVALUATION METRICS

- Accuracy: 0.87  
- Weighted F1 Score: 0.87  
- Macro F1 Score: 0.78  

### 🧾 Classification Insights

**Strong Classes:**
- NV → 0.94 F1  
- VASC → 0.84 F1  

**Weak Classes:**
- MEL (Melanoma)  
- AKIEC  

👉 Reason: class imbalance + visual similarity  

---

# 🔥 9. EXPLAINABLE AI (GRAD-CAM)

This project uses:

👉 Grad-CAM  

### 🎨 How Grad-CAM Works

Grad-CAM generates a heatmap overlay showing where the model is focusing:

**🟥 RED / YELLOW AREAS**
- High importance regions  
- Strong influence on prediction  

**🟦 BLUE / DARK AREAS**
- Low importance regions  
- Ignored by model  

### 🧠 Important Interpretation

✔ Model does NOT rely only on color  
✔ It focuses on:

- Shape of lesion  
- Texture  
- Borders  
- Abnormal patterns  

👉 Helps explain **WHY** the model predicted a disease  

---

# ⚙️ 10. BACKEND (FASTAPI)

### ▶️ Run Server

```bash
cd Backend/api
uvicorn main:app --reload
```

### 📌 API ENDPOINTS

**🔹 POST /predict**
- Returns prediction label  
- Confidence score  
- Grad-CAM image  

**🔹 GET /csv_download**
- Downloads prediction results  

---

# 🌐 11. FRONTEND SYSTEM

Built using:

- HTML  
- CSS (Glassmorphism UI)  
- JavaScript (Fetch API)  

### Features:

- Image upload  
- Live preview  
- Prediction display  
- Grad-CAM visualization  
- Confidence score  
- CSV download  

---

# 📁 Project Structure

```text
DermaAI_Skin_Cancer_Detection_System/
│
├─ Backend/
│   ├─ src/
│   │   ├─ dataloader.py
│   │   ├─ dataset.py
│   │   ├─ model.py
│   │   ├─ train.py
│   │   ├─ transform.py
│   │   └─ evaluate.py
│   │
│   └─ api/
│       ├─ main.py
│       ├─ predict_api.py
│       └─ gradcam.py        
│
├─ Data/
│   ├─ HAM10000_metadata.csv
│   └─ images/
│
├─ Frontend/
│   ├─ index.html
│   ├─ script.js
│   └─ style.css
│
└─ Models/
    └─ best_skin_model.pth
```

---

# 💻 12. HOW TO RUN PROJECT

### 🔹 STEP 1: CLONE REPOSITORY

```bash
git clone https://github.com/Abdullah-1-11/DermaAI-Skin-Cancer-Detection-System.git
```

### 🔹 STEP 2: INSTALL DEPENDENCIES

```bash
pip install -r requirements.txt
```

### 🔹 STEP 3: RUN BACKEND

```bash
cd Backend/api
uvicorn main:app --reload
```

### 🔹 STEP 4: RUN FRONTEND

Open:

```
Frontend/index.html
```

---

# 📦 13. REQUIREMENTS

- Python 3.9+  
- PyTorch  
- FastAPI  
- OpenCV  
- NumPy  
- Pandas  
- PIL  

---

# 🚀 14. FUTURE IMPROVEMENTS

- Cloud deployment (AWS / Azure)  
- Mobile application  
- Database integration  
- Multi-model ensemble  
- Improved melanoma detection  
- Authentication system  

---

# 👨‍💻 15. AUTHOR

**Abdullah**  
AI / Machine Learning Engineer  

🔗 GitHub: https://github.com/Abdullah-1-11  
🔗 LinkedIn: https://www.linkedin.com/in/abdullah-1-11-  
📧 Email: 00111abdullah00111@gmail.com  

---

# ⭐ 16. FINAL IMPACT

This project demonstrates:

✔ End-to-end AI system  
✔ Real-world healthcare application  
✔ Full-stack integration  
✔ Explainable AI (XAI)  
✔ Production-level ML pipeline  

👉 Built for jobs, clients, and real-world deployment