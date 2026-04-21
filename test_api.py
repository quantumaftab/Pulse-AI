import requests

url = "http://127.0.0.1:5000/predict"

data = {
    "Age": 45,
    "Gender": 1,
    "SpO2_%": 92,
    "Heart_Rate_bpm": 110,
    "Respiratory_Rate_bpm": 22,
    "Temperature_C": 38,
    "Systolic_BP": 130,
    "Diastolic_BP": 85,
    "Chest_Pain": 1,
    "Breathlessness": 1,
    "Dizziness": 0,
    "Cough": 1,
    "Fever": 1,
    "Comorbidity": 1,
    "Duration_hrs": 10,
    "Fatigue": 1,
    "Smoking": 0,
    "Vomiting": 0
}

response = requests.post(url, json=data)

print(response.json())