from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import traceback

# Import your existing modules (they will be used if available)
try:
    from preprocess import preprocess_input
    from utils import get_severity, get_recommendation
except ImportError:
    # Fallback definitions – will not be used if your files exist
    def preprocess_input(data):
        return [[
            data.get('Age', 30),
            1 if data.get('Gender', 1) == 1 else 0,
            data.get('SpO2_%', 98),
            data.get('Heart_Rate_bpm', 80),
            data.get('Respiratory_Rate_bpm', 18),
            data.get('Temperature_C', 37),
            data.get('Systolic_BP', 120),
            data.get('Diastolic_BP', 80),
            data.get('Chest_Pain', 0),
            data.get('Breathlessness', 0),
            data.get('Dizziness', 0),
            data.get('Cough', 0),
            data.get('Fever', 0),
            data.get('Comorbidity', 0),
            data.get('Duration_hrs', 5),
            data.get('Fatigue', 0),
            data.get('Smoking', 0),
            data.get('Vomiting', 0)
        ]]
    
    def get_severity(spo2, hr, temp):
        if spo2 < 90 or hr > 130 or temp > 39:
            return "High"
        if spo2 < 94 or hr > 100:
            return "Medium"
        return "Low"
    
    def get_recommendation(severity):
        if severity == "High":
            return "Immediate Emergency Care"
        elif severity == "Medium":
            return "Consult Doctor Soon"
        else:
            return "Home Care"

app = Flask(__name__)
CORS(app)

print("Loading model and encoders...")
model = joblib.load("saved_model/model.pkl")
# Load label encoders (must be saved after training)
try:
    le_disease = joblib.load("saved_model/label_encoder_disease.pkl")
    le_gender = joblib.load("saved_model/label_encoder_gender.pkl")
except:
    le_disease = None
    le_gender = None
    print("Warning: Label encoders not found. Using fallback mapping.")

print("Model loaded successfully")

# Confidence threshold (70% – adjust as needed)
CONFIDENCE_THRESHOLD = 0.35

# ------------------------------------------------------------------
# Disease mapping (fallback if label encoder is missing)
# ------------------------------------------------------------------
disease_mapping = {
    0: "Healthy",
    1: "Hypertension",
    2: "Bronchitis",
    3: "Pneumonia",
    4: "Flu",
    5: "COVID-19",
    6: "Heart Attack",
    7: "Asthma",
    8: "Anemia",
    9: "Gastroenteritis"
}
# Default severity based on disease (used only if no clinical override)
disease_severity_map = {
    'Heart Attack': 'high',
    'Pneumonia': 'high',
    'COVID-19': 'high',
    'Bronchitis': 'medium',
    'Asthma': 'medium',
    'Anemia': 'medium',
    'Gastroenteritis': 'medium',
    'Hypertension': 'low',
    'Flu': 'low',
    'Healthy': 'low'
}

# ------------------------------------------------------------------
# 1. STRICT VALIDATION
# ------------------------------------------------------------------
def validate_vitals(data):
    """Return (is_valid, error_message)"""
    spo2 = data.get('SpO2_%')
    hr = data.get('Heart_Rate_bpm')
    temp = data.get('Temperature_C')
    
    if spo2 is None or hr is None or temp is None:
        return False, "Missing required vitals (SpO2, Heart Rate, Temperature)"
    
    # SpO2: 0-100 (clinically 70-100, but we allow 0-100)
    if not (0 <= spo2 <= 100):
        return False, f"SpO2 must be between 0 and 100, got {spo2}"
    
    # Heart Rate: 30-200 (extreme range)
    if not (30 <= hr <= 200):
        return False, f"Heart Rate must be between 30 and 200, got {hr}"
    
    # Temperature in Celsius: 34-42 (hypothermia to extreme fever)
    if not (34 <= temp <= 42):
        return False, f"Temperature must be between 34°C and 42°C, got {temp}"
    
    # Optional: Systolic BP (if present)
    sbp = data.get('Systolic_BP')
    if sbp is not None and (sbp < 50 or sbp > 250):
        return False, f"Systolic BP must be between 50 and 250, got {sbp}"
    
    dbp = data.get('Diastolic_BP')
    if dbp is not None and (dbp < 30 or dbp > 150):
        return False, f"Diastolic BP must be between 30 and 150, got {dbp}"
    
    return True, ""

# ------------------------------------------------------------------
# 2. CLINICAL OVERRIDE (enforces medical safety)
# ------------------------------------------------------------------
def clinical_override(vitals, predicted_disease, severity, recommendation):
    """
    Apply clinical rules to override ML output based on vital signs.
    Returns (new_severity, new_recommendation, override_disease)
    """
    spo2 = vitals.get('SpO2_%', 100)
    hr = vitals.get('Heart_Rate_bpm', 80)
    temp = vitals.get('Temperature_C', 37)
    sbp = vitals.get('Systolic_BP', 120)
    dbp = vitals.get('Diastolic_BP', 80)

    # CRITICAL thresholds (immediate emergency)
    if spo2 < 90 or hr > 130 or temp > 39.0 or hr < 50 or temp < 35.0:
        return ('high', 'Immediate Emergency Care', 'Critical Condition')
    
    # WARNING thresholds (consult doctor soon)
    if spo2 < 94 or hr > 100 or temp > 38.5 or sbp > 140 or dbp > 90:
        return ('medium', 'Consult Doctor Soon', predicted_disease)
    
    # STABLE – keep original ML output
    return (severity, recommendation, predicted_disease)

# ------------------------------------------------------------------
# 3. HELPER: Prediction with confidence
# ------------------------------------------------------------------
def predict_with_confidence(model, input_features, le_disease):
    """Returns (predicted_disease, confidence)"""
    proba = model.predict_proba(input_features)[0]
    max_prob = max(proba)
    predicted_index = model.predict(input_features)[0]
    if le_disease is not None:
        predicted_disease = le_disease.inverse_transform([predicted_index])[0]
    else:
        # Fallback to dictionary mapping
        predicted_disease = disease_mapping.get(int(predicted_index), "Unknown")
    return predicted_disease, max_prob

# ------------------------------------------------------------------
# 4. PREDICTION ENDPOINT
# ------------------------------------------------------------------
@app.route("/")
def home():
    return jsonify({"status": "Backend running"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
        
        # --- VALIDATION ---
        is_valid, error_msg = validate_vitals(data)
        if not is_valid:
            return jsonify({"error": error_msg}), 400
        
        # --- PREPROCESS (using your existing function) ---
        # Ensure all required fields are present with defaults
        required_fields = [
            'Age', 'Gender', 'SpO2_%', 'Heart_Rate_bpm', 'Respiratory_Rate_bpm',
            'Temperature_C', 'Systolic_BP', 'Diastolic_BP', 'Chest_Pain',
            'Breathlessness', 'Dizziness', 'Cough', 'Fever', 'Comorbidity',
            'Duration_hrs', 'Fatigue', 'Smoking', 'Vomiting'
        ]
        for field in required_fields:
            if field not in data:
                data[field] = 0 if field not in ['Age', 'Duration_hrs'] else 30
        
        # Call your preprocess_input (it expects data dict with all fields)
        input_features = preprocess_input(data)
        
        # --- MODEL PREDICTION WITH CONFIDENCE ---
        predicted_disease, confidence = predict_with_confidence(model, input_features, le_disease)
        print(f"Input: {data}")
        print(f"ML predicted: {predicted_disease} (confidence: {confidence:.2f})")
        
        # --- CONFIDENCE THRESHOLD ---
        if confidence < CONFIDENCE_THRESHOLD:
            # Low confidence – return uncertain
            final_disease = "Uncertain – low confidence"
            final_severity = 'low'
            final_recommendation = "Please consult a doctor for accurate diagnosis"
            print(f"Low confidence ({confidence:.2f} < {CONFIDENCE_THRESHOLD}) -> uncertain")
        else:
            # High confidence – proceed with normal logic
            # Get severity based on disease (from mapping)
            severity = disease_severity_map.get(predicted_disease, 'low')
            recommendation = get_recommendation(severity.capitalize())
            
            # Apply clinical override (critical vitals can upgrade severity)
            final_severity, final_recommendation, final_disease = clinical_override(
                data, predicted_disease, severity, recommendation
            )
        
        print(f"Final verdict: {final_disease} (severity: {final_severity})")
        
        return jsonify({
            "predicted_disease": final_disease,
            "severity": final_severity,          # "high"/"medium"/"low"
            "recommendation": final_recommendation,
            "confidence": float(round(confidence, 2)) if confidence < CONFIDENCE_THRESHOLD else float(confidence)
        })
    
    except Exception as e:
        print("❌ Server error:", traceback.format_exc())
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)