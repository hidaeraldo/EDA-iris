import pandas as pd

# Load the CSV file
df = pd.read_csv('iris.csv')
print(df.shape)
print(df.columns)
print(df.dtypes)
print(df.describe())
print(df.info())
print(df.head())
print(df.isnull().sum())
print(df.isnull().sum().sum())
print(df[df.duplicated()])
print(df.duplicated(keep=False).sum())
print(df['variety'].value_counts())
print(df['variety'].value_counts(normalize=True) * 100)


# Show first 5 rows
print(df.head())