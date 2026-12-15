import pandas as pd

df = pd.read_csv("aa_dataset-tickets-multi-lang-5-2-50-version.csv")
print(df.shape)       # attendu : environ 28 587 lignes
print(df.columns.tolist())
df.head()

print("Version(s) :", df["version"].unique())
print("\nLangues :\n", df["language"].value_counts(dropna=False))

for col in ["type", "queue", "priority"]:
    print(f"\n=== {col} ===")
    print(df[col].value_counts(dropna=False))