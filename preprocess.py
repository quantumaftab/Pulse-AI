# preprocess.py – upgraded to match the new model.py feature set
"""
IMPORTANT: Every transformation here must mirror model.py exactly.
If you add a feature in model.py you must add it here too.
"""
import numpy as np
import joblib

# Binary Yes/No map
YES_NO = {'Yes': 1, 'Y': 1, 'yes': 1, '1': 1, 1: 1,
          'No':  0, 'N': 0, 'no':  0, '0': 0, 0: 0}

VACCINATION_MAP = {'Unvaccinated': 0, 'Partial': 1, 'Vaccinated': 2}

def _to_bin(val):
    """Convert Yes/No string or 0/1 int → float 0.0 or 1.0"""
    if isinstance(val, str):
        return float(YES_NO.get(val, 0))
    return float(val if val is not None else 0)


def preprocess_input(data: dict) -> list:
    """
    Convert incoming JSON / dict into the exact feature vector used at training.

    Accepts:
        Gender        – 0 (Female) or 1 (Male)   [numeric]
        Vaccination   – 'Vaccinated'/'Partial'/'Unvaccinated' or 0/1/2
        All binary symptom columns – 'Yes'/'No' or 1/0
        All continuous vitals      – numeric

    Returns:
        [[f1, f2, …, fN]]  – shape (1, N), ready for model.predict()
    """

    # ── Continuous vitals ────────────────────────────────────────────────────
    age    = float(data.get('Age', 30))
    gender = float(data.get('Gender', 0))          # already 0/1 from frontend
    spo2   = float(data.get('SpO2_%', 98))
    hr     = float(data.get('Heart_Rate_bpm', 80))
    rr     = float(data.get('Respiratory_Rate_bpm', 18))
    temp   = float(data.get('Temperature_C', 37.0))
    sbp    = float(data.get('Systolic_BP', 120))
    dbp    = float(data.get('Diastolic_BP', 80))
    dur    = float(data.get('Duration_hrs', 5))
    comor  = float(data.get('Comorbidity', 0))
    smoke  = float(data.get('Smoking', 0))

    # ── Binary symptoms ──────────────────────────────────────────────────────
    chest   = _to_bin(data.get('Chest_Pain',     0))
    breath  = _to_bin(data.get('Breathlessness', 0))
    dizzin  = _to_bin(data.get('Dizziness',      0))
    cough   = _to_bin(data.get('Cough',          0))
    fever   = _to_bin(data.get('Fever',          0))
    fatigue = _to_bin(data.get('Fatigue',        0))
    vomit   = _to_bin(data.get('Vomiting',       0))
    runny   = _to_bin(data.get('Runny_Nose',     0))
    sore    = _to_bin(data.get('Sore_Throat',    0))
    muscle  = _to_bin(data.get('Muscle_Aches',   0))
    head    = _to_bin(data.get('Headache',       0))

    # ── Vaccination ──────────────────────────────────────────────────────────
    vacc_raw = data.get('Vaccination_Status', data.get('Vaccination_encoded', 0))
    if isinstance(vacc_raw, str):
        vacc = float(VACCINATION_MAP.get(vacc_raw, 0))
    else:
        vacc = float(vacc_raw if vacc_raw is not None else 0)

    # ── Engineered features (must match model.py exactly) ───────────────────
    spo2_deficit      = max(100 - spo2, 0)
    pulse_pressure    = sbp - dbp
    shock_index       = hr / (sbp if sbp != 0 else 120)
    fever_magnitude   = max(temp - 37.0, 0)
    tachycardia_flag  = float(hr > 100)
    hypoxia_flag      = float(spo2 < 94)
    high_fever_flag   = float(temp > 38.5)

    fever_headache      = fever   * head
    fever_no_resp       = fever   * (1 - cough) * (1 - breath)
    chest_breathless    = chest   * breath
    high_hr_low_spo2    = tachycardia_flag * hypoxia_flag
    runny_sore_muscle   = runny   * sore * muscle
    vomit_fever_no_resp = vomit   * fever * (1 - cough)
    dizziness_headache  = dizzin  * head
    resp_fever_combo    = rr      * fever
    age_comorbidity     = age     * comor
    fatigue_fever       = fatigue * fever
    cough_breathless    = cough   * breath
    chest_noFever       = chest   * (1 - fever)
    fever_rash_proxy    = fever   * muscle * head
    gi_combo            = vomit   * dizzin
    neuro_combo         = head    * dizzin * vomit
    vacc_fever          = vacc    * fever

    # ── Assemble in EXACTLY the same order as model.py's all_features list ──
    vector = [
        # base features
        age, gender, spo2, hr, rr, temp, sbp, dbp,
        chest, breath, dizzin, cough, fever,
        comor, dur, fatigue, smoke, vomit,
        runny, sore, muscle, head, vacc,
        # engineered features
        spo2_deficit, pulse_pressure, shock_index, fever_magnitude,
        tachycardia_flag, hypoxia_flag, high_fever_flag,
        fever_headache, fever_no_resp, chest_breathless,
        high_hr_low_spo2, runny_sore_muscle, vomit_fever_no_resp,
        dizziness_headache, resp_fever_combo, age_comorbidity,
        fatigue_fever, cough_breathless, chest_noFever,
        fever_rash_proxy, gi_combo, neuro_combo, vacc_fever,
    ]

    return [vector]   # shape (1, N)