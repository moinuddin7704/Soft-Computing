"""
╔══════════════════════════════════════════════════════════════════╗
║         ANN MODULE — ICU Patient Risk Assessment                ║
║                                                                  ║
║  This module implements an Artificial Neural Network (ANN)       ║
║  using scikit-learn's MLPClassifier for patient risk             ║
║  classification. The ANN works in tandem with the Fuzzy Logic    ║
║  module — the fuzzy risk score is used as an input feature.      ║
║                                                                  ║
║  Soft Computing Concept:                                         ║
║  Artificial Neural Networks are inspired by the biological       ║
║  neural networks in the human brain. They consist of layers      ║
║  of interconnected nodes (neurons) that learn patterns from      ║
║  training data. The MLP (Multi-Layer Perceptron) is a            ║
║  feedforward ANN with one or more hidden layers.                 ║
║                                                                  ║
║  Hybrid Integration:                                             ║
║  The fuzzy risk score (from fuzzy_module.py) is used as the      ║
║  6th input feature alongside the 5 vital signs. This creates     ║
║  a Neuro-Fuzzy hybrid system where fuzzy logic handles the       ║
║  uncertainty and the ANN learns complex classification           ║
║  boundaries for risk categorization.                             ║
╚══════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import os
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# Path to save/load the trained model
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')

# Risk class labels
RISK_LABELS = {0: 'Low', 1: 'Moderate', 2: 'High', 3: 'Critical'}


def generate_synthetic_data(n_samples=2000, random_state=42):
    """
    Generate a synthetic dataset simulating ICU patient vitals.
    
    Each class (Low, Moderate, High, Critical) has characteristic
    vital sign distributions based on real clinical ranges.
    
    Features: [heart_rate, blood_pressure, spo2, temperature, resp_rate, fuzzy_risk_score]
    Labels:   0=Low, 1=Moderate, 2=High, 3=Critical
    
    Args:
        n_samples: total number of samples to generate
        random_state: random seed for reproducibility
    
    Returns:
        X: np.array of shape (n_samples, 6)
        y: np.array of shape (n_samples,)
    """
    
    np.random.seed(random_state)
    samples_per_class = n_samples // 4
    
    X_list = []
    y_list = []
    
    # ═══════════════════════════════════════
    # CLASS 0: LOW RISK — Normal, stable vitals
    # ═══════════════════════════════════════
    for _ in range(samples_per_class):
        hr = np.random.normal(75, 8)       # Normal heart rate ~60-90
        bp = np.random.normal(110, 8)      # Normal systolic BP ~100-120
        spo2 = np.random.normal(98, 1)     # Normal SpO2 ~96-100
        temp = np.random.normal(98.2, 0.5) # Normal temp ~97.5-99
        rr = np.random.normal(16, 2)       # Normal resp rate ~12-20
        fuzzy = np.random.normal(15, 5)    # Low fuzzy score ~5-25
        
        X_list.append([hr, bp, spo2, temp, rr, fuzzy])
        y_list.append(0)
    
    # ═══════════════════════════════════════
    # CLASS 1: MODERATE RISK — Slightly abnormal vitals
    # ═══════════════════════════════════════
    for _ in range(samples_per_class):
        hr = np.random.normal(95, 12)      # Slightly elevated HR
        bp = np.random.normal(130, 12)     # Mildly elevated BP
        spo2 = np.random.normal(93, 2)     # Slightly low SpO2
        temp = np.random.normal(99.5, 0.8) # Mild fever
        rr = np.random.normal(22, 3)       # Slightly elevated resp rate
        fuzzy = np.random.normal(40, 8)    # Moderate fuzzy score ~30-50
        
        X_list.append([hr, bp, spo2, temp, rr, fuzzy])
        y_list.append(1)
    
    # ═══════════════════════════════════════
    # CLASS 2: HIGH RISK — Significantly abnormal vitals
    # ═══════════════════════════════════════
    for _ in range(samples_per_class):
        hr = np.random.normal(120, 15)     # Tachycardia
        bp = np.random.normal(150, 15)     # Hypertension
        spo2 = np.random.normal(89, 3)     # Hypoxemia
        temp = np.random.normal(101, 1.0)  # Significant fever
        rr = np.random.normal(28, 4)       # Tachypnea
        fuzzy = np.random.normal(65, 8)    # High fuzzy score ~55-75
        
        X_list.append([hr, bp, spo2, temp, rr, fuzzy])
        y_list.append(2)
    
    # ═══════════════════════════════════════
    # CLASS 3: CRITICAL RISK — Severely abnormal / life-threatening
    # ═══════════════════════════════════════
    for _ in range(samples_per_class):
        hr = np.random.normal(145, 18)     # Severe tachycardia / extreme
        bp_choice = np.random.choice([0, 1])
        if bp_choice == 0:
            bp = np.random.normal(70, 8)   # Severe hypotension (shock)
        else:
            bp = np.random.normal(180, 12) # Hypertensive crisis
        spo2 = np.random.normal(80, 5)     # Severe hypoxemia
        temp = np.random.normal(103, 1.5)  # High fever
        rr = np.random.normal(35, 4)       # Severe tachypnea
        fuzzy = np.random.normal(90, 6)    # Critical fuzzy score ~80-100
        
        X_list.append([hr, bp, spo2, temp, rr, fuzzy])
        y_list.append(3)
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    # Clamp values to realistic ranges
    X[:, 0] = np.clip(X[:, 0], 40, 180)    # heart_rate
    X[:, 1] = np.clip(X[:, 1], 60, 200)    # blood_pressure
    X[:, 2] = np.clip(X[:, 2], 70, 100)    # spo2
    X[:, 3] = np.clip(X[:, 3], 95, 106)    # temperature
    X[:, 4] = np.clip(X[:, 4], 8, 40)      # resp_rate
    X[:, 5] = np.clip(X[:, 5], 0, 100)     # fuzzy_risk_score
    
    # Shuffle the dataset
    shuffle_idx = np.random.permutation(len(X))
    X = X[shuffle_idx]
    y = y[shuffle_idx]
    
    return X, y


def train_ann_model(verbose=True):
    """
    Train the Multi-Layer Perceptron (MLP) classifier.
    
    Architecture:
    - Input layer: 6 neurons (5 vitals + fuzzy_risk_score)
    - Hidden layer 1: 64 neurons with ReLU activation
    - Hidden layer 2: 32 neurons with ReLU activation
    - Output layer: 4 neurons (softmax for 4 risk classes)
    
    The network uses backpropagation with Adam optimizer.
    
    Returns:
        accuracy: float — test set accuracy
        report: str — classification report
    """
    
    if verbose:
        print("═" * 50)
        print("  Training ANN Model (MLPClassifier)")
        print("═" * 50)
    
    # Generate training data
    X, y = generate_synthetic_data(n_samples=2000)
    
    if verbose:
        print(f"  Dataset: {len(X)} samples, {X.shape[1]} features")
        print(f"  Classes: {np.bincount(y)}")
    
    # ═══════════════════════════════════════
    # Train/Test Split (80/20)
    # ═══════════════════════════════════════
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # ═══════════════════════════════════════
    # Feature Scaling (StandardScaler)
    # Neural networks train better with normalized features
    # ═══════════════════════════════════════
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # ═══════════════════════════════════════
    # Build and Train the MLP
    # ═══════════════════════════════════════
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),   # Two hidden layers
        activation='relu',              # Rectified Linear Unit
        solver='adam',                  # Adam optimizer (adaptive learning rate)
        max_iter=500,                   # Maximum training epochs
        random_state=42,
        early_stopping=True,           # Stop if validation score plateaus
        validation_fraction=0.1,       # 10% of training data for validation
        n_iter_no_change=20,           # Patience for early stopping
        verbose=False
    )
    
    if verbose:
        print("  Training MLP with architecture: Input(6) → Dense(64, ReLU) → Dense(32, ReLU) → Output(4, Softmax)")
    
    mlp.fit(X_train_scaled, y_train)
    
    # ═══════════════════════════════════════
    # Evaluate on Test Set
    # ═══════════════════════════════════════
    y_pred = mlp.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, 
        target_names=['Low', 'Moderate', 'High', 'Critical']
    )
    
    if verbose:
        print(f"\n  ✓ Test Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
        print(f"\n  Classification Report:\n{report}")
    
    # ═══════════════════════════════════════
    # Save Model and Scaler
    # ═══════════════════════════════════════
    joblib.dump(mlp, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    
    if verbose:
        print(f"  ✓ Model saved to: {MODEL_PATH}")
        print(f"  ✓ Scaler saved to: {SCALER_PATH}")
        print("═" * 50)
    
    return accuracy, report


def load_model():
    """
    Load the trained ANN model and scaler from disk.
    If the model doesn't exist, train it first.
    
    Returns:
        tuple: (MLPClassifier, StandardScaler)
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print("  ⚡ Model not found. Training new model...")
        train_ann_model(verbose=True)
    
    mlp = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return mlp, scaler


def predict(vitals_dict, fuzzy_risk_score):
    """
    Predict the risk class for a patient using the trained ANN.
    
    This function demonstrates the HYBRID INTEGRATION:
    - The 5 raw vitals come from the patient
    - The fuzzy_risk_score comes from the Fuzzy Logic module
    - Together they form the 6-feature input vector for the ANN
    
    Args:
        vitals_dict: dict with keys 'heart_rate', 'blood_pressure', 'spo2',
                     'temperature', 'resp_rate'
        fuzzy_risk_score: float from the fuzzy module (0–100)
    
    Returns:
        dict with:
          - 'predicted_class': int (0–3)
          - 'predicted_label': str (Low/Moderate/High/Critical)
          - 'confidence': float (probability of predicted class)
          - 'all_probabilities': dict mapping label → probability
    """
    
    mlp, scaler = load_model()
    
    # Build feature vector: [hr, bp, spo2, temp, rr, fuzzy_score]
    features = np.array([[
        vitals_dict['heart_rate'],
        vitals_dict['blood_pressure'],
        vitals_dict['spo2'],
        vitals_dict['temperature'],
        vitals_dict['resp_rate'],
        fuzzy_risk_score
    ]])
    
    # Scale features using the same scaler used during training
    features_scaled = scaler.transform(features)
    
    # Predict class and probabilities
    predicted_class = mlp.predict(features_scaled)[0]
    probabilities = mlp.predict_proba(features_scaled)[0]
    
    # Build probability dict
    all_probs = {}
    for cls_idx, label in RISK_LABELS.items():
        if cls_idx < len(probabilities):
            all_probs[label] = round(float(probabilities[cls_idx]) * 100, 1)
        else:
            all_probs[label] = 0.0
    
    return {
        'predicted_class': int(predicted_class),
        'predicted_label': RISK_LABELS[int(predicted_class)],
        'confidence': round(float(max(probabilities)) * 100, 1),
        'all_probabilities': all_probs,
    }


# ═══════════════════════════════════════
# Auto-train on module import if model doesn't exist
# ═══════════════════════════════════════
if __name__ == '__main__':
    print("\n🧠 ICU Risk Assessment — ANN Training\n")
    accuracy, report = train_ann_model(verbose=True)
    print(f"\n✅ Training complete. Model accuracy: {accuracy*100:.1f}%")
