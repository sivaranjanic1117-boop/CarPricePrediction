import pandas as pd

df = pd.read_csv("car data.csv")

df['Car_Age'] = 2025 - df['Year']

df = df.drop(['Year', 'Car_Name'], axis=1)

df = pd.get_dummies(df, drop_first=True)

print(df.head())
print(df.shape)
print(df.columns)

df.to_csv("cleaned_data.csv", index=False)

