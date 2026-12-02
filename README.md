# EduPredict — Student Exam Performance Predictor

An AI-powered web dashboard that predicts whether a student is likely to **pass or fail** their upcoming exam, based on five academic engagement factors. Designed for two audiences:

- **Lecturers** — analyse an entire class at once, spot at-risk students early, and download results.
- **Students** — check their own profile instantly and receive personalised study recommendations.

> Built with Python · scikit-learn · Streamlit · Plotly

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔮 Pass/Fail prediction | Random Forest model trained on 1 000 synthetic student records |
| 📊 Pass probability gauge | Colour-coded dial (green / amber / red) |
| 🕸️ Radar chart | Student profile vs class average on 5 dimensions |
| 📋 Batch class entry | Editable spreadsheet — click any cell, add rows inline |
| 📂 CSV upload | Drop a class list CSV and get instant results |
| ⬇️ Download results | Export predictions to CSV with one click |
| 💡 Personalised tips | Actionable recommendations for each weak area |
| 🎨 Animated UI | Fade-in hero banner, shimmer subtitle, hover effects |

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/edupredict.git
cd edupredict
```

### 2. Create and activate a virtual environment *(recommended)*

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run student_app.py
```

The app opens automatically at **http://localhost:8501**.  
On first launch it will generate the dataset and train the model (~10 seconds). All subsequent launches are instant.

---

## 📁 Project Structure

```
edupredict/
├── student_app.py          # Streamlit dashboard (main entry point)
├── requirements.txt        # Python dependencies
├── README.md
│
├── src/
│   ├── student_data_gen.py     # Generates synthetic student dataset
│   └── student_model_train.py  # Trains and saves the Random Forest pipeline
│
├── data/
│   └── student_exam.csv        # Generated dataset (auto-created on first run)
│
├── models/
│   └── student_rf.joblib       # Trained model pipeline (auto-created on first run)
│
└── .streamlit/
    └── config.toml             # Streamlit theme / server config
```

> **Note:** `data/student_exam.csv` and `models/student_rf.joblib` are auto-generated on first run and are excluded from version control via `.gitignore`. You do not need to commit them.

---

## 🧠 Model Details

| Item | Detail |
|---|---|
| Algorithm | Random Forest Classifier |
| Trees | 300 |
| Training data | 1 000 synthetic student records |
| Target variable | `pass` (1 = pass, 0 = fail) |
| Input features | Study hours/week · Attendance % · Previous test avg · Assignment completion % · Class participation score |

The model is intentionally trained on **synthetic data** so the project can be shared and reproduced without any privacy concerns. Swap in real institutional data via `src/student_data_gen.py` to adapt it for production use.

---

## 📋 CSV Upload Format

For the **Upload CSV** tab (Lecturer view), prepare a file with these exact column names:

| Column | Type | Range |
|---|---|---|
| `name` | text | any (optional but recommended) |
| `study_hours_per_week` | number | 0 – 40 |
| `attendance_pct` | number | 0 – 100 |
| `prev_test_avg` | number | 0 – 100 |
| `assignment_completion_rate` | number | 0 – 100 |
| `class_participation_score` | number | 1 – 10 |

A sample template can be downloaded directly from the app.

---

## 🛠 Requirements

- Python 3.9+
- See `requirements.txt` for all package versions

---

## 📄 Licence

MIT — free to use, modify, and distribute.
