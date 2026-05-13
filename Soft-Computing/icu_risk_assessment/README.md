# 🏥 ICU Patient Risk Assessment System

> **Powered by Fuzzy Logic & Artificial Neural Networks**  
> Soft Computing Mini-Project — B.E. AIML

---

## 📋 Overview

This web application performs real-time ICU patient risk assessment using a **hybrid Neuro-Fuzzy approach**:

1. **Fuzzy Logic Engine** — Uses Mamdani-type fuzzy inference with 20 rules to compute a continuous risk score (0–100) from 5 vital signs
2. **Artificial Neural Network** — An MLP classifier trained on synthetic data that takes the 5 vitals + fuzzy risk score to classify patients into 4 risk categories

## 🗂️ File Structure

```
icu_risk_assessment/
│
├── app.py                  # Main Streamlit web application
├── fuzzy_module.py         # Fuzzy Logic inference engine
├── ann_module.py           # ANN training + prediction module
├── model.pkl               # Saved ANN model (auto-generated)
├── scaler.pkl              # Saved feature scaler (auto-generated)
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## 🚀 Setup & Run

### Prerequisites
- Python 3.8 or higher
- pip

### Installation

```bash
# 1. Navigate to the project directory
cd icu_risk_assessment

# 2. (Recommended) Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the application
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

> **Note:** On the first run, the ANN model will automatically train and save itself (~5 seconds). Subsequent runs will load the saved model.

## 🧮 How It Works

### Input Vitals
| Vital Sign | Range | Normal |
|---|---|---|
| Heart Rate | 40–180 bpm | 60–100 bpm |
| Systolic BP | 60–200 mmHg | 90–120 mmHg |
| SpO₂ | 70–100% | 95–100% |
| Temperature | 95–106 °F | 97–99 °F |
| Respiratory Rate | 8–40 breaths/min | 12–20 breaths/min |

### Fuzzy Logic Pipeline
1. **Fuzzification** — Crisp vital values → Membership degrees (low, normal, high)
2. **Rule Evaluation** — 20 IF-THEN rules fire based on input memberships
3. **Aggregation** — Rule outputs are combined
4. **Defuzzification** — Centroid method → Crisp risk score (0–100)

### ANN Pipeline
- **Architecture:** Input(6) → Dense(64, ReLU) → Dense(32, ReLU) → Output(4, Softmax)
- **Training:** 2000 synthetic samples, 80/20 split, Adam optimizer
- **Key Feature:** The fuzzy risk score is the 6th input — this is the hybrid integration point

### Risk Categories
| Level | Score Range | Color |
|---|---|---|
| 🟢 Low | 0–29 | Green |
| 🟡 Moderate | 30–54 | Yellow |
| 🔴 High | 55–79 | Red |
| 🟣 Critical | 80–100 | Purple (pulsing) |

## 📦 Dependencies

- `streamlit` — Web framework
- `scikit-fuzzy` — Fuzzy logic library
- `scikit-learn` — Machine learning (MLPClassifier)
- `numpy` — Numerical computing
- `matplotlib` — Plotting membership functions
- `joblib` — Model serialization
- `networkx` — Required by scikit-fuzzy

## 📝 License

Academic project for educational purposes.
