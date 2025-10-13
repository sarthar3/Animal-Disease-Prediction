# 🧠 Animal Disease Prediction

A machine learning web application built using **Python (Flask)** that predicts animal diseases based on user-input symptoms.  
The system leverages trained models (Random Forest / CNN) to classify potential diseases and provides an easy-to-use web interface.

---

## 🚀 Features

- 🐄 Predict animal diseases from given symptoms  
- ⚙️ Flask-based web interface  
- 📊 Machine learning model training using `train_model.py`  
- 🔍 Data preprocessing via `preprocess.py`  
- 🧩 Modular code design for easy updates  

---

## 📂 Project Structure

Animal Disease Prediction/
│
├── app.py # Flask application entry point
├── main.py # ML model loading and prediction logic
├── preprocess.py # Preprocessing and feature extraction
├── train_model.py # Model training script
├── pyproject.toml # Project dependencies and metadata
├── generated-icon.png # App icon / asset
└── templates/ # (if present) HTML templates for the frontend


## 🧰 Prerequisites

Make sure you have the following installed:

- **Python 3.8+**
- **pip** (Python package manager)
- **virtualenv** (recommended)



## ⚙️ Setup Instructions

### 1️⃣ Clone or Extract the Project


Manually install common packages:


pip install flask pandas scikit-learn numpy joblib
🧠 Model Training
Before running the app, ensure the model is trained.


python train_model.py
### This will generate a trained model file (e.g., model.pkl).

🌐 Running the Web Application
To start the Flask server:


python app.py
By default, Flask runs on http://127.0.0.1:5000/
Open this URL in your web browser.


🧾 Example Commands (All-in-One)

# Step 1: Create environment
python -m venv venv
venv\Scripts\activate

# Step 2: Install requirements
pip install flask pandas scikit-learn numpy joblib

# Step 3: Train model
python train_model.py

# Step 4: Run web app
python app.py
🧑‍💻 Developer

    Sarvesh Tharun 

🪪 License
This project is for educational and research purposes only.
Unauthorized commercial use is prohibited.
