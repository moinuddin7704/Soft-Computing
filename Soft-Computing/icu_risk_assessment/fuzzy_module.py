"""
╔══════════════════════════════════════════════════════════════════╗
║          FUZZY LOGIC MODULE — ICU Patient Risk Assessment       ║
║                                                                  ║
║  This module implements a Fuzzy Inference System (FIS) using     ║
║  the Mamdani method for assessing ICU patient risk based on      ║
║  five vital signs.                                               ║
║                                                                  ║
║  Soft Computing Concept:                                         ║
║  Fuzzy Logic allows us to handle imprecision and uncertainty     ║
║  in medical data. Instead of crisp thresholds (e.g., HR > 100   ║
║  = dangerous), fuzzy logic uses membership functions to model    ║
║  gradual transitions between "normal" and "abnormal" ranges.     ║
║                                                                  ║
║  Key Steps:                                                      ║
║  1. Fuzzification — Convert crisp inputs to fuzzy memberships    ║
║  2. Rule Evaluation — Apply IF-THEN fuzzy rules                  ║
║  3. Aggregation — Combine rule outputs                           ║
║  4. Defuzzification — Convert fuzzy output to crisp risk score   ║
╚══════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for Streamlit


# ═══════════════════════════════════════
# NORMAL RANGES (for abnormality detection)
# ═══════════════════════════════════════
NORMAL_RANGES = {
    'heart_rate':       (60, 100),
    'blood_pressure':   (90, 120),
    'spo2':             (95, 100),
    'temperature':      (97.0, 99.0),
    'resp_rate':        (12, 20),
}


def build_fuzzy_system():
    """
    Build the complete Fuzzy Inference System.
    
    This function defines:
    - Universe of Discourse for each variable
    - Triangular/Trapezoidal Membership Functions
    - Fuzzy IF-THEN rules (Mamdani-type)
    
    Returns:
        risk_simulation: compiled skfuzzy ControlSystemSimulation object
    """
    
    # ═══════════════════════════════════════
    # STEP 1: Define Antecedent (input) and Consequent (output) variables
    # The Universe of Discourse defines the range of each variable
    # ═══════════════════════════════════════
    
    heart_rate = ctrl.Antecedent(np.arange(40, 181, 1), 'heart_rate')
    blood_pressure = ctrl.Antecedent(np.arange(60, 201, 1), 'blood_pressure')
    spo2 = ctrl.Antecedent(np.arange(70, 101, 1), 'spo2')
    temperature = ctrl.Antecedent(np.arange(950, 1061, 1), 'temperature')  # x10 for integer steps
    resp_rate = ctrl.Antecedent(np.arange(8, 41, 1), 'resp_rate')
    risk_score = ctrl.Consequent(np.arange(0, 101, 1), 'risk_score')
    
    # ═══════════════════════════════════════
    # STEP 2: Define Membership Functions
    # trimf = triangular MF [a, b, c] where b is the peak
    # trapmf = trapezoidal MF [a, b, c, d] where b-c is the flat top
    # ═══════════════════════════════════════
    
    # Heart Rate: low (bradycardia), normal, high (tachycardia)
    heart_rate['low'] = fuzz.trimf(heart_rate.universe, [40, 40, 60])
    heart_rate['normal'] = fuzz.trimf(heart_rate.universe, [55, 75, 95])
    heart_rate['high'] = fuzz.trimf(heart_rate.universe, [85, 130, 180])
    
    # Blood Pressure (systolic): low (hypotension), normal, high (hypertension)
    blood_pressure['low'] = fuzz.trimf(blood_pressure.universe, [60, 60, 85])
    blood_pressure['normal'] = fuzz.trimf(blood_pressure.universe, [80, 105, 130])
    blood_pressure['high'] = fuzz.trimf(blood_pressure.universe, [120, 160, 200])
    
    # SpO2: critical (severe hypoxemia), low (mild hypoxemia), normal
    spo2['critical'] = fuzz.trimf(spo2.universe, [70, 70, 88])
    spo2['low'] = fuzz.trimf(spo2.universe, [84, 91, 95])
    spo2['normal'] = fuzz.trimf(spo2.universe, [93, 97, 100])
    
    # Temperature (x10 for precision): low (hypothermia), normal, high (fever)
    temperature['low'] = fuzz.trimf(temperature.universe, [950, 950, 970])
    temperature['normal'] = fuzz.trimf(temperature.universe, [960, 980, 1000])
    temperature['high'] = fuzz.trimf(temperature.universe, [990, 1020, 1060])
    
    # Respiratory Rate: low (bradypnea), normal, high (tachypnea)
    resp_rate['low'] = fuzz.trimf(resp_rate.universe, [8, 8, 12])
    resp_rate['normal'] = fuzz.trimf(resp_rate.universe, [10, 16, 22])
    resp_rate['high'] = fuzz.trimf(resp_rate.universe, [20, 30, 40])
    
    # Risk Score Output: low, moderate, high, critical
    risk_score['low'] = fuzz.trimf(risk_score.universe, [0, 15, 30])
    risk_score['moderate'] = fuzz.trimf(risk_score.universe, [25, 40, 55])
    risk_score['high'] = fuzz.trimf(risk_score.universe, [50, 65, 80])
    risk_score['critical'] = fuzz.trimf(risk_score.universe, [75, 90, 100])
    
    # ═══════════════════════════════════════
    # STEP 3: Define Fuzzy Rules (Mamdani IF-THEN rules)
    # These encode expert medical knowledge about vital sign combinations
    # ═══════════════════════════════════════
    
    rules = []
    
    # --- Critical condition rules ---
    # Rule 1: If SpO2 is critically low → Risk is CRITICAL
    rules.append(ctrl.Rule(spo2['critical'], risk_score['critical']))
    
    # Rule 2: If SpO2 is low AND heart rate is high → Risk is CRITICAL
    rules.append(ctrl.Rule(spo2['low'] & heart_rate['high'], risk_score['critical']))
    
    # Rule 3: If heart rate is high AND blood pressure is low → Risk is CRITICAL (shock)
    rules.append(ctrl.Rule(heart_rate['high'] & blood_pressure['low'], risk_score['critical']))
    
    # Rule 4: If temperature is high AND resp rate is high AND SpO2 is low → CRITICAL (sepsis-like)
    rules.append(ctrl.Rule(temperature['high'] & resp_rate['high'] & spo2['low'], risk_score['critical']))
    
    # --- High risk rules ---
    # Rule 5: If heart rate is high AND blood pressure is high → Risk is HIGH
    rules.append(ctrl.Rule(heart_rate['high'] & blood_pressure['high'], risk_score['high']))
    
    # Rule 6: If temperature is high AND respiratory rate is high → Risk is HIGH
    rules.append(ctrl.Rule(temperature['high'] & resp_rate['high'], risk_score['high']))
    
    # Rule 7: If blood pressure is low AND heart rate is low → Risk is HIGH (cardiogenic)
    rules.append(ctrl.Rule(blood_pressure['low'] & heart_rate['low'], risk_score['high']))
    
    # Rule 8: If SpO2 is low AND respiratory rate is high → Risk is HIGH
    rules.append(ctrl.Rule(spo2['low'] & resp_rate['high'], risk_score['high']))
    
    # Rule 9: If heart rate is high AND temperature is high → Risk is HIGH
    rules.append(ctrl.Rule(heart_rate['high'] & temperature['high'], risk_score['high']))
    
    # Rule 10: If blood pressure is high AND temperature is high → Risk is HIGH
    rules.append(ctrl.Rule(blood_pressure['high'] & temperature['high'], risk_score['high']))
    
    # --- Moderate risk rules ---
    # Rule 11: If heart rate is high AND blood pressure is normal → Risk is MODERATE
    rules.append(ctrl.Rule(heart_rate['high'] & blood_pressure['normal'], risk_score['moderate']))
    
    # Rule 12: If blood pressure is high AND heart rate is normal → Risk is MODERATE
    rules.append(ctrl.Rule(blood_pressure['high'] & heart_rate['normal'], risk_score['moderate']))
    
    # Rule 13: If respiratory rate is high AND heart rate is normal → Risk is MODERATE
    rules.append(ctrl.Rule(resp_rate['high'] & heart_rate['normal'], risk_score['moderate']))
    
    # Rule 14: If temperature is high AND heart rate is normal → Risk is MODERATE
    rules.append(ctrl.Rule(temperature['high'] & heart_rate['normal'], risk_score['moderate']))
    
    # Rule 15: If SpO2 is low AND heart rate is normal → Risk is MODERATE
    rules.append(ctrl.Rule(spo2['low'] & heart_rate['normal'], risk_score['moderate']))
    
    # Rule 16: If heart rate is low AND blood pressure is normal → Risk is MODERATE
    rules.append(ctrl.Rule(heart_rate['low'] & blood_pressure['normal'], risk_score['moderate']))
    
    # Rule 17: If respiratory rate is low → Risk is MODERATE
    rules.append(ctrl.Rule(resp_rate['low'], risk_score['moderate']))
    
    # Rule 18: If temperature is low → Risk is MODERATE
    rules.append(ctrl.Rule(temperature['low'], risk_score['moderate']))
    
    # --- Low risk rules ---
    # Rule 19: If all vitals are normal → Risk is LOW
    rules.append(ctrl.Rule(
        heart_rate['normal'] & blood_pressure['normal'] & 
        spo2['normal'] & temperature['normal'] & resp_rate['normal'],
        risk_score['low']
    ))
    
    # Rule 20: If heart rate is normal AND SpO2 is normal → Risk is LOW
    rules.append(ctrl.Rule(heart_rate['normal'] & spo2['normal'], risk_score['low']))
    
    # ═══════════════════════════════════════
    # STEP 4: Create Control System and Simulation
    # ═══════════════════════════════════════
    
    risk_ctrl = ctrl.ControlSystem(rules)
    risk_simulation = ctrl.ControlSystemSimulation(risk_ctrl)
    
    return risk_simulation, {
        'heart_rate': heart_rate,
        'blood_pressure': blood_pressure,
        'spo2': spo2,
        'temperature': temperature,
        'resp_rate': resp_rate,
        'risk_score': risk_score,
    }


def compute_fuzzy_risk(vitals_dict):
    """
    Compute the fuzzy risk score for given patient vitals.
    
    Args:
        vitals_dict: dict with keys 'heart_rate', 'blood_pressure', 'spo2',
                     'temperature', 'resp_rate'
    
    Returns:
        dict with:
          - 'fuzzy_risk_score': float (0–100)
          - 'risk_label': str (Low/Moderate/High/Critical)
          - 'abnormal_vitals': list of abnormal vital names
          - 'vital_details': dict with per-vital status info
    """
    
    sim, variables = build_fuzzy_system()
    
    # Clamp inputs to valid ranges
    hr = np.clip(vitals_dict['heart_rate'], 40, 180)
    bp = np.clip(vitals_dict['blood_pressure'], 60, 200)
    sp = np.clip(vitals_dict['spo2'], 70, 100)
    temp = np.clip(vitals_dict['temperature'], 95.0, 106.0)
    rr = np.clip(vitals_dict['resp_rate'], 8, 40)
    
    # Feed inputs into the simulation
    sim.input['heart_rate'] = hr
    sim.input['blood_pressure'] = bp
    sim.input['spo2'] = sp
    sim.input['temperature'] = int(temp * 10)  # Scale for integer universe
    sim.input['resp_rate'] = rr
    
    # ═══════════════════════════════════════
    # STEP 5: Defuzzification (Centroid Method)
    # The centroid method finds the center of gravity of the
    # aggregated fuzzy output to produce a crisp risk score
    # ═══════════════════════════════════════
    
    try:
        sim.compute()
        fuzzy_risk_score = float(sim.output['risk_score'])
    except Exception:
        # Fallback: compute risk based on individual vital deviations
        fuzzy_risk_score = _fallback_risk(hr, bp, sp, temp, rr)
    
    fuzzy_risk_score = np.clip(fuzzy_risk_score, 0, 100)
    
    # Classify risk level based on score
    if fuzzy_risk_score < 30:
        risk_label = 'Low'
    elif fuzzy_risk_score < 55:
        risk_label = 'Moderate'
    elif fuzzy_risk_score < 80:
        risk_label = 'High'
    else:
        risk_label = 'Critical'
    
    # Detect which vitals are abnormal
    abnormal_vitals = []
    vital_details = {}
    
    input_vals = {
        'heart_rate': hr,
        'blood_pressure': bp,
        'spo2': sp,
        'temperature': temp,
        'resp_rate': rr,
    }
    
    for vital_name, value in input_vals.items():
        low, high = NORMAL_RANGES[vital_name]
        if value < low:
            status = 'LOW'
            abnormal_vitals.append(vital_name)
        elif value > high:
            status = 'HIGH'
            abnormal_vitals.append(vital_name)
        else:
            status = 'NORMAL'
        vital_details[vital_name] = {'value': value, 'status': status, 'range': (low, high)}
    
    return {
        'fuzzy_risk_score': round(fuzzy_risk_score, 2),
        'risk_label': risk_label,
        'abnormal_vitals': abnormal_vitals,
        'vital_details': vital_details,
    }


def _fallback_risk(hr, bp, sp, temp, rr):
    """Fallback risk calculation if fuzzy system fails to fire rules."""
    score = 0
    # SpO2 is the most critical
    if sp < 85:
        score += 40
    elif sp < 92:
        score += 25
    elif sp < 95:
        score += 10
    # Heart rate
    if hr > 130 or hr < 50:
        score += 20
    elif hr > 100 or hr < 60:
        score += 10
    # Blood pressure
    if bp > 160 or bp < 70:
        score += 15
    elif bp > 130 or bp < 85:
        score += 8
    # Temperature
    if temp > 102 or temp < 96:
        score += 15
    elif temp > 99 or temp < 97:
        score += 5
    # Respiratory rate
    if rr > 30 or rr < 10:
        score += 15
    elif rr > 22 or rr < 12:
        score += 8
    return min(score, 100)


def plot_membership_functions(vitals_dict):
    """
    Generate matplotlib figures showing the membership functions for each vital,
    with the patient's current value marked as a red vertical line.
    
    This visually demonstrates the Fuzzification step — how a crisp input
    value is mapped to degrees of membership in fuzzy sets.
    
    Args:
        vitals_dict: dict of current vital values
    
    Returns:
        list of (title, matplotlib.figure.Figure) tuples
    """
    
    _, variables = build_fuzzy_system()
    
    plots = []
    
    # Map of variable name → (display name, unit, current value, variable object)
    vital_config = {
        'heart_rate': ('Heart Rate', 'bpm', vitals_dict['heart_rate'], variables['heart_rate']),
        'blood_pressure': ('Systolic BP', 'mmHg', vitals_dict['blood_pressure'], variables['blood_pressure']),
        'spo2': ('SpO₂', '%', vitals_dict['spo2'], variables['spo2']),
        'temperature': ('Temperature', '°F', vitals_dict['temperature'], variables['temperature']),
        'resp_rate': ('Respiratory Rate', 'breaths/min', vitals_dict['resp_rate'], variables['resp_rate']),
    }
    
    for key, (title, unit, current_val, var) in vital_config.items():
        fig, ax = plt.subplots(figsize=(6, 3.2))
        fig.patch.set_facecolor('#0A0F1E')
        ax.set_facecolor('#0A0F1E')
        
        # High-contrast vivid colors for indoor/outdoor readability
        colors = {
            'low': '#448AFF',       # Vivid Blue
            'normal': '#00E676',    # Vivid Green
            'high': '#FF5252',      # Vivid Red
            'critical': '#E040FB',  # Vivid Purple
        }
        
        for term_name in var.terms:
            mf = var[term_name].mf
            color = colors.get(term_name, '#78909C')
            ax.fill_between(var.universe, mf, alpha=0.25, color=color)
            ax.plot(var.universe, mf, linewidth=2.5, label=term_name.capitalize(), color=color)
        
        # Mark current value with bright cyan dashed line
        plot_val = current_val
        if key == 'temperature':
            plot_val = current_val * 10  # Match scaled universe
        
        ax.axvline(x=plot_val, color='#FF5252', linewidth=3, linestyle='--', 
                   label=f'Current: {current_val} {unit}', zorder=5)
        
        ax.set_title(f'{title} Membership Functions', color='#F8FAFC', fontsize=13, fontweight='bold')
        ax.set_xlabel(f'{title} ({unit})', color='#B0BEC5', fontsize=10, fontweight='500')
        ax.set_ylabel('Membership Degree', color='#B0BEC5', fontsize=10, fontweight='500')
        ax.legend(loc='upper right', fontsize=8, facecolor='#111827', edgecolor='#2A3A52', 
                  labelcolor='#F8FAFC', framealpha=0.95)
        ax.tick_params(colors='#B0BEC5')
        ax.spines['bottom'].set_color('#2A3A52')
        ax.spines['left'].set_color('#2A3A52')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, alpha=0.08, color='#78909C')
        
        fig.tight_layout()
        plots.append((title, fig))
    
    return plots


def compute_vital_contributions(vitals_dict):
    """
    Compute each vital's individual contribution to the overall risk score.
    This shows which vitals are driving the risk assessment.
    
    Method: Compute risk with each vital at its current value (others at normal),
    then normalize to show relative contribution.
    
    Args:
        vitals_dict: dict of current vital values
    
    Returns:
        dict mapping vital name → contribution percentage
    """
    
    # Normal baseline values
    normal_vitals = {
        'heart_rate': 75,
        'blood_pressure': 110,
        'spo2': 98,
        'temperature': 98.6,
        'resp_rate': 16,
    }
    
    contributions = {}
    
    for vital_name in normal_vitals:
        # Create a copy with all normals except this one
        test_vitals = normal_vitals.copy()
        test_vitals[vital_name] = vitals_dict[vital_name]
        
        result = compute_fuzzy_risk(test_vitals)
        baseline = compute_fuzzy_risk(normal_vitals)
        
        # Contribution = how much risk increases when this vital deviates
        contrib = max(0, result['fuzzy_risk_score'] - baseline['fuzzy_risk_score'])
        contributions[vital_name] = round(contrib, 2)
    
    # Normalize to percentages
    total = sum(contributions.values())
    if total > 0:
        contributions = {k: round(v / total * 100, 1) for k, v in contributions.items()}
    
    return contributions
