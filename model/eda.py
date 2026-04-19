import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/labeled_data.csv")

print("First 5 rows:\n")
print(df.head())

print("\nColumns:\n")
print(df.columns)

print("\nDataset Info:\n")
print(df.info())

print("\nNull values:\n")
print(df.isnull().sum())

print("\nClass distribution:\n")
print(df['class'].value_counts())