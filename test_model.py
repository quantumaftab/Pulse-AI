import joblib

model = joblib.load("saved_model/model.pkl")

# sample input (must match your dataset order)
sample = [[
    45, 1, 92, 110, 22, 38,
    130, 85, 1, 1, 0, 1, 1,
    1, 10, 1, 0, 0
]]

prediction = model.predict(sample)

print("Prediction:", prediction)