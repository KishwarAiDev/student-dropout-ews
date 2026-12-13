import pandas as pd

# 1. Data load karna (columns semicolon se alag hain)
df = pd.read_csv("data/data.csv", sep=";")

# 2. Column names se extra space aur tab hatana
df.columns = df.columns.str.strip()

# 3. Data ka size
print("Rows aur columns:", df.shape)

# 4. Pehli 5 rows
print(df.head())

# 5. Target ke teen groups kitne kitne hain
print(df["Target"].value_counts())

# 6. Percentage mein
print(df["Target"].value_counts(normalize=True).round(3))

# 7. Kitni values khali hain
print("Missing values:", df.isna().sum().sum())