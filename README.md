# 📄 AI Resume Analyzer & Job Recommendation System

A beginner-friendly AI/ML project that analyzes resumes and predicts job roles,
identifies skill gaps, and provides GenAI-powered suggestions using Hugging Face.

---

## 🎯 What This Project Does

1. User uploads a resume (PDF)
2. AI extracts text from the resume
3. ML model predicts the suitable job role
4. Shows skills found in the resume
5. Shows missing skills for that role
6. GenAI (Hugging Face) suggests resume improvements
7. Shows a personalized learning roadmap
8. User can download the full analysis report

---

## 🧠 AI Concepts You Learn From This Project

| Concept | Where It's Used |
|---|---|
| Data Collection | resume_dataset.csv |
| Data Cleaning | utils.py (remove punctuation, lowercase) |
| TF-IDF Vectorization | train.py (convert text to numbers) |
| Random Forest Classifier | train.py (ML model) |
| Model Evaluation | Accuracy, Precision, Recall, F1 Score |
| Pickle | Saving and loading trained model |
| Generative AI | Hugging Face flan-t5-small model |
| Streamlit UI | app.py (web interface) |

---

## 🗂️ Project Structure
Resume_AI_Project/
├── data/
│   └── resume_dataset.csv       # Training dataset (resumes + job roles)
├── models/
│   ├── trained_model.pkl        # Saved ML model
│   └── tfidf.pkl                # Saved TF-IDF vectorizer
├── app.py                       # Main Streamlit web app
├── train.py                     # Model training script
├── predict.py                   # Prediction logic
├── utils.py                     # Helper functions (PDF reader, text cleaner)
├── requirements.txt             # All Python packages needed
└── README.md                    # Project documentation

---

## 💻 Technologies Used

- **Python 3.11** — Main programming language
- **Pandas & NumPy** — Data handling
- **Scikit-learn** — ML model (Random Forest, TF-IDF)
- **Streamlit** — Web UI
- **PyPDF2** — Extract text from PDF resumes
- **Matplotlib & Seaborn** — Charts and visualizations
- **Hugging Face Transformers** — GenAI suggestions (flan-t5-small)
- **Pickle** — Save and load trained model

---

## ⚙️ How to Set Up and Run (Step by Step)

### Step 1 — Clone or Download the Project
Download this project folder to your computer.

### Step 2 — Make Sure Python 3.11 is Installed
Download from: https://www.python.org/downloads/

Check version:
```bash
python --version
```

### Step 3 — Create Virtual Environment
```bash
py -3.11 -m venv venv
```

### Step 4 — Activate Virtual Environment

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

You should see **(venv)** at the start of your terminal.

### Step 5 — Install Required Packages
```bash
pip install -r requirements.txt
pip install transformers torch sentencepiece
```

### Step 6 — Train the ML Model
```bash
python train.py
```

You will see:
Dataset loaded: (75, 2)
Accuracy: 0.xx
Model saved successfully!

Two files will be created inside `models/` folder:
- `trained_model.pkl`
- `tfidf.pkl`

### Step 7 — Test Prediction (Optional)
```bash
python predict.py
```

You will see:
Predicted Role: QA Engineer
Found Skills: ['Selenium', 'Java', 'TestNG']
Missing Skills: ['Pytest', 'Docker']

### Step 8 — Run the Web App
```bash
streamlit run app.py
```

This opens your browser at: **http://localhost:8501**

---

## 🖥️ How to Use the App

1. Open browser at `http://localhost:8501`
2. Click **Browse files** and upload your resume PDF
3. Wait for analysis to complete
4. See your results:
   - 📝 Extracted resume text
   - 🎯 Predicted job role
   - ✅ Skills found in your resume
   - ❌ Missing skills for that role
   - 📊 Skill gap charts (pie + bar)
   - 🤖 Hugging Face AI suggestions
   - 🗺️ Personalized learning roadmap
   - 📥 Download full report as TXT

---

## 📊 How the ML Model Works
Resume PDF
↓
Extract Text (PyPDF2)
↓
Clean Text (lowercase, remove punctuation)
↓
TF-IDF Vectorization (convert words to numbers)
↓
Random Forest Classifier (predict job role)
↓
Skill Gap Analysis (compare found vs required skills)
↓
Hugging Face GenAI (generate improvement suggestions)
↓
Show Results in Streamlit UI

---

## 📈 Model Evaluation Metrics

| Metric | What It Means |
|---|---|
| Accuracy | How many predictions were correct overall |
| Precision | Of all predicted as X, how many were actually X |
| Recall | Of all actual X, how many did we correctly predict |
| F1 Score | Balance between Precision and Recall |

---

## 🤖 GenAI Integration (Hugging Face)

This project uses **google/flan-t5-small** from Hugging Face.

- ✅ Completely **free** — no API key needed
- ✅ Runs **locally** on your computer
- ✅ Downloads automatically on first run (~300MB)
- ✅ Cached after first download — loads instantly next time

The model takes your skills + missing skills as input and generates
personalized resume improvement tips.

---

## 🐛 Common Errors & Fixes

| Error | Fix |
|---|---|
| `streamlit not recognized` | Run `pip install streamlit` |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `scikit-learn build error` | Make sure you're using Python 3.11 |
| `PDF extraction empty` | Try a different PDF (text-based, not scanned) |
| `Model not found error` | Run `python train.py` first before `app.py` |
| `venv not activating` | Run `Set-ExecutionPolicy RemoteSigned` in PowerShell |

---

## 🚀 Future Improvements

- [ ] Add more job roles to dataset
- [ ] Use larger Hugging Face model for better suggestions
- [ ] Add LinkedIn job search integration
- [ ] Export report as PDF instead of TXT
- [ ] Add ATS score checker
- [ ] Deploy on Streamlit Cloud for public access

---

## 👩‍💻 Built By

**Anusha K R**
Learning AI/ML — Built as a beginner project to understand
Machine Learning, NLP, and Generative AI concepts.

---

## 📚 What I Learned

- How to collect and prepare training data
- How TF-IDF converts text into numbers for ML
- How Random Forest classifies text data
- How to save and load ML models using Pickle
- How to build a web UI using Streamlit
- How to integrate Hugging Face GenAI models
- How to evaluate ML models using accuracy and F1 score
