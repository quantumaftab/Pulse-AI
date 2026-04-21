"""
model.py – Upgraded training pipeline
======================================
Key upgrades over the original:
  1. Uses ALL available symptom columns (Runny_Nose, Sore_Throat, Muscle_Aches,
     Headache, Vaccination_Status – these were being dropped before).
  2. Engineered interaction / combo features so the model learns that
     e.g. "high fever + headache + no chest pain → meningitis" as a pattern.
  3. HistGradientBoosting instead of XGBoost (handles NaNs natively, faster,
     often higher accuracy on clinical tabular data).
  4. Optuna hyperparameter search (30 trials) – finds the best tree depth,
     learning rate, regularisation for your 59-class problem.
  5. Calibration kept (isotonic instead of sigmoid – better for many classes).
  6. Per-class F1 report so you can see exactly which diseases are weak.
  7. Saves feature column list so app.py / preprocess.py always stay in sync.
"""

import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, accuracy_score, f1_score
from imblearn.over_sampling import SMOTE
from collections import Counter

# Optional: Optuna for hyperparameter search
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    USE_OPTUNA = True
except ImportError:
    USE_OPTUNA = False
    print("⚠️  Optuna not installed – using default hyperparameters.")
    print("   Run: pip install optuna   to enable auto-tuning.")

# ──────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ──────────────────────────────────────────────────────────────────────────────
df = pd.read_csv('data/disease_dataset_v2.csv')
print(f"Dataset shape: {df.shape}")
print(f"Diseases: {df['Disease_Profile'].nunique()} unique classes")

# ──────────────────────────────────────────────────────────────────────────────
# 2. NORMALISE COLUMN NAMES
# ──────────────────────────────────────────────────────────────────────────────
df.rename(columns={
    'BP_Systolic_mmHg':  'Systolic_BP',
    'BP_Diastolic_mmHg': 'Diastolic_BP',
}, inplace=True)

# ──────────────────────────────────────────────────────────────────────────────
# 3. ENCODE TARGET
# ──────────────────────────────────────────────────────────────────────────────
target_col = 'Disease_Profile'
df = df.dropna(subset=[target_col])

le_disease = LabelEncoder()
df['Disease_encoded'] = le_disease.fit_transform(df[target_col])

# ──────────────────────────────────────────────────────────────────────────────
# 4. ENCODE CATEGORICAL → NUMERIC
# ──────────────────────────────────────────────────────────────────────────────
yes_no_map = {'Yes': 1, 'Y': 1, 'yes': 1, '1': 1, 1: 1,
              'No':  0, 'N': 0, 'no':  0, '0': 0, 0: 0}

binary_cols = [
    'Cough', 'Fatigue', 'Breathlessness', 'Fever', 'Chest_Pain',
    'Dizziness', 'Vomiting', 'Runny_Nose', 'Sore_Throat',
    'Muscle_Aches', 'Headache',
]
for col in binary_cols:
    if col in df.columns:
        df[col] = df[col].map(yes_no_map).fillna(0).astype(float)

# Gender
le_gender = LabelEncoder()
df['Gender_encoded'] = le_gender.fit_transform(df['Gender'].fillna('Unknown'))

# Vaccination Status  (Unvaccinated=0, Partial=1, Vaccinated=2, NaN=0)
vacc_map = {'Unvaccinated': 0, 'Partial': 1, 'Vaccinated': 2}
df['Vaccination_encoded'] = df['Vaccination_Status'].map(vacc_map).fillna(0).astype(float)

# Comorbidity / Smoking are already numeric in this dataset
for col in ['Comorbidity', 'Smoking']:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(float)

# ──────────────────────────────────────────────────────────────────────────────
# 5. BASE FEATURE SET  (now includes the 5 columns your model was ignoring)
# ──────────────────────────────────────────────────────────────────────────────
base_features = [
    'Age', 'Gender_encoded',
    'SpO2_%', 'Heart_Rate_bpm', 'Respiratory_Rate_bpm',
    'Temperature_C', 'Systolic_BP', 'Diastolic_BP',
    'Chest_Pain', 'Breathlessness', 'Dizziness', 'Cough', 'Fever',
    'Comorbidity', 'Duration_hrs', 'Fatigue', 'Smoking', 'Vomiting',
    # ↓ these were missing from your original model
    'Runny_Nose', 'Sore_Throat', 'Muscle_Aches', 'Headache',
    'Vaccination_encoded',
]
existing_base = [f for f in base_features if f in df.columns]

# ──────────────────────────────────────────────────────────────────────────────
# 6. FEATURE ENGINEERING  – teach the model "combinations → disease"
#
#  Medical rationale for each interaction:
#  • fever_headache      → meningitis, encephalitis, dengue, typhoid
#  • fever_no_resp       → malaria, typhoid, hepatitis (systemic, not lung)
#  • chest_breathless    → AMI, heart failure, severe COVID, pneumonia
#  • spo2_deficit        → severity / hypoxia marker
#  • high_hr_low_spo2    → sepsis, PE, severe pneumonia
#  • runny_sore_muscle   → influenza / RSV / common cold constellation
#  • vomit_fever_no_resp → gastroenteritis, food poisoning, hepatitis A
#  • dizziness_headache  → stroke, meningitis, hypertensive crisis
#  • resp_rate_fever     → ARI, pneumonia severity
#  • age_comorbidity     → risk amplifier
# ──────────────────────────────────────────────────────────────────────────────
def add_interactions(df_in):
    d = df_in.copy()

    # --- vital-sign derived ---
    d['spo2_deficit']        = (100 - d['SpO2_%']).clip(lower=0)
    d['pulse_pressure']      = d['Systolic_BP'] - d['Diastolic_BP']
    d['shock_index']         = d['Heart_Rate_bpm'] / d['Systolic_BP'].replace(0, np.nan).fillna(120)
    d['fever_magnitude']     = (d['Temperature_C'] - 37.0).clip(lower=0)
    d['tachycardia_flag']    = (d['Heart_Rate_bpm'] > 100).astype(float)
    d['hypoxia_flag']        = (d['SpO2_%'] < 94).astype(float)
    d['high_fever_flag']     = (d['Temperature_C'] > 38.5).astype(float)

    # --- symptom combos ---
    d['fever_headache']      = d['Fever']  * d['Headache']
    d['fever_no_resp']       = d['Fever']  * (1 - d['Cough']) * (1 - d['Breathlessness'])
    d['chest_breathless']    = d['Chest_Pain'] * d['Breathlessness']
    d['high_hr_low_spo2']    = d['tachycardia_flag'] * d['hypoxia_flag']
    d['runny_sore_muscle']   = d['Runny_Nose'] * d['Sore_Throat'] * d['Muscle_Aches']
    d['vomit_fever_no_resp'] = d['Vomiting'] * d['Fever'] * (1 - d['Cough'])
    d['dizziness_headache']  = d['Dizziness'] * d['Headache']
    d['resp_fever_combo']    = d['Respiratory_Rate_bpm'] * d['Fever']
    d['age_comorbidity']     = d['Age'] * d['Comorbidity']
    d['fatigue_fever']       = d['Fatigue'] * d['Fever']
    d['cough_breathless']    = d['Cough'] * d['Breathlessness']
    d['chest_noFever']       = d['Chest_Pain'] * (1 - d['Fever'])   # AMI signature
    d['fever_rash_proxy']    = d['Fever'] * d['Muscle_Aches'] * d['Headache']  # dengue/measles
    d['gi_combo']            = d['Vomiting'] * d['Dizziness']        # gastro / food poisoning
    d['neuro_combo']         = d['Headache'] * d['Dizziness'] * d['Vomiting']  # meningitis/stroke

    # --- vaccination interaction ---
    d['vacc_fever']          = d['Vaccination_encoded'] * d['Fever']

    return d

df = add_interactions(df)

# All engineered features to include
engineered_features = [
    'spo2_deficit', 'pulse_pressure', 'shock_index', 'fever_magnitude',
    'tachycardia_flag', 'hypoxia_flag', 'high_fever_flag',
    'fever_headache', 'fever_no_resp', 'chest_breathless',
    'high_hr_low_spo2', 'runny_sore_muscle', 'vomit_fever_no_resp',
    'dizziness_headache', 'resp_fever_combo', 'age_comorbidity',
    'fatigue_fever', 'cough_breathless', 'chest_noFever',
    'fever_rash_proxy', 'gi_combo', 'neuro_combo', 'vacc_fever',
]

all_features = existing_base + engineered_features
print(f"\nTotal features: {len(all_features)}")
print(f"  Base: {len(existing_base)},  Engineered: {len(engineered_features)}")

X = df[all_features].copy()
y = df['Disease_encoded']

# Ensure fully numeric (HistGB handles NaN natively, but let's be tidy)
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors='coerce')

# ──────────────────────────────────────────────────────────────────────────────
# 7. TRAIN / TEST SPLIT
# ──────────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# ──────────────────────────────────────────────────────────────────────────────
# 8. SMOTE – balance classes in training set
# ──────────────────────────────────────────────────────────────────────────────
# Fill NaNs for SMOTE (it can't handle NaN)
train_median = X_train.median()                          # save for later reuse
X_train_filled = X_train.fillna(train_median)
smote = SMOTE(random_state=42, k_neighbors=3)
X_train_bal, y_train_bal = smote.fit_resample(X_train_filled, y_train)
print(f"After SMOTE – training samples: {X_train_bal.shape[0]}")

# ─────────────────────────────────────────────────────────────────────────────
# ROOT CAUSE NOTE (why this line exists):
#   SMOTE.fit_resample() returns a plain numpy ndarray, not a DataFrame.
#   When Optuna's CV loop does X_train_bal[tr], if X_train_bal were still a
#   DataFrame with a non-zero-based index (e.g. [2926, 5901, ...]), pandas
#   treats the integer array `tr` as COLUMN labels → KeyError.
#   Converting to numpy here makes [tr] / [val] positional slicing which is
#   always safe, regardless of the original index.
# ─────────────────────────────────────────────────────────────────────────────
X_bal_np  = np.array(X_train_bal)   # shape (N_balanced, n_features) – numpy, no index
y_bal_np  = np.array(y_train_bal)   # shape (N_balanced,)

# ──────────────────────────────────────────────────────────────────────────────
# 9. HYPERPARAMETER SEARCH (Optuna) or sane defaults
# ──────────────────────────────────────────────────────────────────────────────
if USE_OPTUNA:
    print("\n🔍 Running Optuna hyperparameter search (30 trials) ...")

    def objective(trial):
        params = dict(
            max_iter         = trial.suggest_int('max_iter', 200, 600),
            max_depth        = trial.suggest_int('max_depth', 4, 12),
            learning_rate    = trial.suggest_float('learning_rate', 0.02, 0.2, log=True),
            min_samples_leaf = trial.suggest_int('min_samples_leaf', 10, 60),
            l2_regularization= trial.suggest_float('l2_regularization', 1e-4, 10.0, log=True),
            max_features     = trial.suggest_float('max_features', 0.5, 1.0),
            random_state     = 42,
        )
        clf = HistGradientBoostingClassifier(**params)
        cv  = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = []
        # ↓ X_bal_np and y_bal_np are numpy arrays → [tr]/[val] is positional,
        #   never confused with column labels. No KeyError possible.
        for tr, val in cv.split(X_bal_np, y_bal_np):
            clf.fit(X_bal_np[tr], y_bal_np[tr])
            preds = clf.predict(X_bal_np[val])
            scores.append(f1_score(y_bal_np[val], preds, average='macro'))
        return np.mean(scores)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30)
    best_params = study.best_params
    print(f"Best CV macro-F1: {study.best_value:.4f}")
    print(f"Best params: {best_params}")
else:
    best_params = dict(
        max_iter=400,
        max_depth=8,
        learning_rate=0.08,
        min_samples_leaf=20,
        l2_regularization=0.1,
        max_features=0.8,
        random_state=42,
    )

# ──────────────────────────────────────────────────────────────────────────────
# 10. TRAIN FINAL MODEL on balanced data
# ──────────────────────────────────────────────────────────────────────────────
print("\n🚀 Training HistGradientBoostingClassifier on balanced data ...")
base_model = HistGradientBoostingClassifier(**best_params)
base_model.fit(X_bal_np, y_bal_np)   # numpy array – safe, no index confusion

# ──────────────────────────────────────────────────────────────────────────────
# 11. PROBABILITY CALIBRATION (isotonic is better than sigmoid for many classes)
# ──────────────────────────────────────────────────────────────────────────────
print("📐 Calibrating probabilities (isotonic, 5-fold) ...")
# Use original (unbalanced) X_train to calibrate – better real-world probs
# train_median was computed before SMOTE so it reflects the real distribution
X_train_filled_orig = X_train.fillna(train_median)
calibrated_model = CalibratedClassifierCV(base_model, method='isotonic', cv=5)
calibrated_model.fit(X_train_filled_orig, y_train)

# ──────────────────────────────────────────────────────────────────────────────
# 12. EVALUATE
# ──────────────────────────────────────────────────────────────────────────────
X_test_filled = X_test.fillna(train_median)
y_pred = calibrated_model.predict(X_test_filled)

accuracy  = accuracy_score(y_test, y_pred)
macro_f1  = f1_score(y_test, y_pred, average='macro')
print(f"\n✅ Test accuracy : {accuracy:.4f}")
print(f"✅ Macro F1-score: {macro_f1:.4f}")
print("\n📋 Per-class Classification Report:")
print(classification_report(y_test, y_pred, target_names=le_disease.classes_))

# ──────────────────────────────────────────────────────────────────────────────
# 13. SAVE EVERYTHING
# ──────────────────────────────────────────────────────────────────────────────
os.makedirs('saved_model', exist_ok=True)

# Save the training-set median for NaN imputation at inference time
train_medians = train_median.to_dict()   # already computed before SMOTE

joblib.dump(calibrated_model, 'saved_model/model.pkl')
joblib.dump(le_disease,       'saved_model/label_encoder_disease.pkl')
joblib.dump(le_gender,        'saved_model/label_encoder_gender.pkl')
joblib.dump(all_features,     'saved_model/feature_columns.pkl')
joblib.dump(train_medians,    'saved_model/train_medians.pkl')

print("\n✅ Saved:")
print("   saved_model/model.pkl")
print("   saved_model/label_encoder_disease.pkl")
print("   saved_model/label_encoder_gender.pkl")
print("   saved_model/feature_columns.pkl")
print("   saved_model/train_medians.pkl")