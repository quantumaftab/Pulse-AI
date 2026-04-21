import pandas as pd

df = pd.read_csv('data/disease_dataset_v2.csv')
print(df['Disease_Profile'].value_counts())