# MedExplainAI – AI-Powered Medical Assistant

An AI-powered medical assistance system for preliminary disease prediction and conversational healthcare support. MedExplainAI combines **BioBERT-based disease classification**, natural language processing, and emergency warning screening to help users understand their reported symptoms.

> **Disclaimer:** MedExplainAI is an academic project and is not a substitute for professional medical advice, diagnosis, or treatment. Its predictions and warning detection are not clinically validated.

---

## 📌 Project Overview

Access to preliminary healthcare information can be challenging, especially for people living in rural and remote areas. MedExplainAI aims to explore how artificial intelligence and natural language processing can support preliminary symptom analysis and healthcare information access.

Users can describe their symptoms in natural language. The system processes the description, extracts relevant symptoms, and uses a fine-tuned BioBERT classification model to generate possible disease predictions.

The system also includes an emergency warning screening component that checks for selected warning signs and can skip disease prediction when certain concerning symptoms are detected.

## ✨ Key Features

- **Symptom Input:** Users can describe their symptoms using natural language.
- **Symptom Extraction:** NLP processing identifies relevant symptoms from user descriptions.
- **Disease Prediction:** Fine-tuned BioBERT model predicts possible diseases based on reported symptoms.
- **Top-K Predictions:** Returns multiple candidate disease predictions for preliminary information.
- **Emergency Warning Screening:** Identifies selected warning signs before disease prediction.
- **Prediction Safety:** Skips ordinary disease prediction when configured emergency warning patterns are detected.
- **Web Interface:** React-based frontend for user interaction.
- **REST API:** Django REST Framework backend for communication between frontend and AI services.

## 🏗️ System Architecture

```text
                 USER
                  |
                  v
          React Frontend
                  |
                  v
          Django REST API
                  |
                  v
       Emergency Warning Screening
                  |
          +-------+-------+
          |               |
       Warning         No Warning
       Detected            |
          |                v
          v          NLP Processing
    Safety Message         |
    Prediction Skipped     v
                    Symptom Extraction
                           |
                           v
                    BioBERT Classifier
                           |
                           v
                    Top-K Predictions
                           |
                           v
                    API Response
                           |
                           v
                     React UI
```

## 🧠 Machine Learning Model

The disease prediction component uses a fine-tuned **BioBERT** model for multi-class disease classification.

### Model Information

| Metric | Value |
|---|---:|
| Model | BioBERT |
| Model version | V2 |
| Number of disease classes | 270 |
| Dataset records | 140,215 |
| Training samples | 98,175 |
| Validation samples | 21,022 |
| Test samples | 21,018 |
| Test accuracy | 94.381% |
| Macro F1-score | 92.579% |

*These are experimental results from the project's held-out test dataset, not clinical accuracy measurements.*

### Model Capabilities

- Processes symptom descriptions using a transformer-based language model.
- Performs multi-class disease classification.
- Returns the top five candidate predictions.
- Uses a trained label mapping to convert predicted class IDs into disease names.

**Important:** Model scores are classification scores, not calibrated probabilities or confirmed likelihoods of disease.

## 🛠️ Technologies Used

### Frontend
- React.js
- JavaScript
- Vite
- CSS

### Backend
- Python
- Django
- Django REST Framework
- django-cors-headers

### Artificial Intelligence and NLP
- BioBERT
- Hugging Face Transformers
- PyTorch
- spaCy
- Scikit-learn

### Data Processing
- Pandas
- NumPy
- Matplotlib
- Hugging Face Datasets
- PyArrow

### Development Tools
- Visual Studio Code
- Git and GitHub
- PowerShell / Git Bash

## 📂 Project Structure

```text
MedExplainAI/
│
├── backend/
│   ├── config/
│   ├── disease_api/
│   │   ├── services/
│   │   │   ├── biobert_service.py
│   │   │   ├── emergency_service.py
│   │   │   └── nlp_service.py
│   │   ├── migrations/
│   │   ├── urls.py
│   │   └── views.py
│   └── manage.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   ├── package.json
│   └── vite.config.js
│
├── disease_prediction/
│   └── generate_embeddings.py
│
├── models/
│   ├── train_model.py
│   ├── train_model_v2.py
│   ├── evaluate_model.py
│   └── evaluate_model_v2.py
│
├── preprocessing/
│   └── full_tokenization_v2.py
│
├── scripts/
│   └── data_audit/
│
├── evaluation_results/
│   ├── baseline/
│   ├── dataset_audit/
│   ├── error_analysis/
│   ├── error_analysis_v2/
│   └── model_evaluation_v2/
│
├── saved_models/       # Not included in Git
├── dataset/            # Not included in Git
├── requirements.txt
├── .gitignore
└── README.md
```

*Large datasets, trained model weights, virtual environments, and generated files are excluded from version control.*

## ⚙️ Installation and Setup

### Prerequisites

Install the following before running the project:

- Python 3.11
- Node.js and npm
- Git
- Sufficient RAM and storage for loading the BioBERT model

A CUDA-compatible GPU is recommended for faster model inference, but CPU execution may also be possible.

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd MedExplainAI
```

### 2. Create a Python Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Or in Git Bash:

```bash
source venv/Scripts/activate
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Trained Model

The trained BioBERT model is not included in this repository because of its large file size.

Place the model files in the following directory:

```text
saved_models/
└── biobert_disease_classifier_v2/
    ├── config.json
    ├── model.safetensors
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── label_mapping.csv
```

Make sure all required model and tokenizer files are available before starting the backend.

### 5. Run the Django Backend

Open a terminal in the project root:

```bash
cd backend
python manage.py migrate
python manage.py runserver
```

The backend will run at:

```text
http://127.0.0.1:8000/
```

Prediction API:

```text
http://127.0.0.1:8000/api/predict/
```

### 6. Run the React Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Vite will display the local frontend address, typically:

```text
http://localhost:5173/
```

Open that address in your browser.

## 🔌 API Documentation

### Disease Prediction Endpoint

**Endpoint:**

```http
POST /api/predict/
```

**Base URL:**

```text
http://127.0.0.1:8000
```

**Example Request:**

```json
{
  "symptoms": "I have fever and headache."
}
```

**Example cURL Request:**

```bash
curl -X POST http://127.0.0.1:8000/api/predict/ \
  -H "Content-Type: application/json" \
  -d "{\"symptoms\":\"I have fever and headache.\"}"
```

The API processes the symptom description and returns a response containing prediction information or an appropriate safety warning.

The exact response fields depend on the backend implementation.

## 🛡️ Safety and Medical Limitations

MedExplainAI is designed for academic research and preliminary healthcare information.

- Disease predictions are not confirmed diagnoses.
- Emergency screening uses selected rule-based warning patterns and cannot detect every medical emergency.
- A warning not being detected does not mean that a person is safe.
- The model may produce incorrect or misleading predictions.
- Model evaluation metrics do not establish clinical reliability.
- Users experiencing severe or concerning symptoms should seek professional medical care immediately.
- The system should not be used to make treatment or medication decisions.

## 🚀 Future Improvements

- Integrate a locally hosted Large Language Model for conversational healthcare assistance.
- Generate clearer explanations of predicted conditions.
- Add self-care and prevention information from reliable medical sources.
- Improve emergency warning screening and validation.
- Support Nepali and English language input.
- Improve symptom extraction and natural language understanding.
- Conduct broader evaluation with clinically reviewed datasets.
- Improve frontend usability and accessibility.
- Add conversation history and user-friendly healthcare guidance.

## 🎓 Academic Project

**Project Title:** AI-Powered Medical Assistant for Preliminary Disease Prediction and Conversational Healthcare Assistance

**Project Type:** Final Year Project – Bachelor of Computer Engineering

**Institution:** Tribhuvan University, Institute of Engineering (IOE), Nepal

## 👨‍💻 Contributors

Add the names and roles of your project team members here.

---

⭐ If you find this project interesting, consider starring the repository!

**MedExplainAI – Exploring AI for Accessible Preliminary Healthcare Assistance.**
