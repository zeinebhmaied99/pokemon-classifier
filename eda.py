import pandas as pd

df = pd.read_csv("raw_data.csv")

print("Informations")
print(df.info())

print("\nStatistiques")
print(df.describe())

print("\nValeurs manquantes")
print(df.isna().sum())

print("\nDoublons")
print(df.duplicated().sum())

import matplotlib.pyplot as plt
import seaborn as sns

# ==========================
# Graphique 1 : Distribution des classes
# ==========================

plt.figure(figsize=(10,5))
sns.countplot(data=df, x="primary_type")
plt.xticks(rotation=45)
plt.title("Distribution des types de Pokémon")
plt.tight_layout()
plt.show()


# ==========================
# Graphique 2 : Heatmap des corrélations
# ==========================

plt.figure(figsize=(10,8))

sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


# ==========================
# Graphique 3 : Boxplot HP par type
# ==========================

plt.figure(figsize=(12,6))

sns.boxplot(
    data=df,
    x="primary_type",
    y="hp"
)

plt.xticks(rotation=45)
plt.title("HP selon le type principal")
plt.tight_layout()
plt.show()


# ==========================
# Graphique 4 : Attack vs Defense
# ==========================

plt.figure(figsize=(10,6))

sns.scatterplot(
    data=df,
    x="attack",
    y="defense",
    hue="primary_type"
)

plt.title("Attack vs Defense")
plt.tight_layout()
plt.show()



# ==========================
# Step 3 : Data Cleaning
# ==========================

# Copie du dataframe
df_clean = df.copy()

# 1. Supprimer les doublons
df_clean = df_clean.drop_duplicates()

# 2. Supprimer les lignes sans type principal
df_clean = df_clean.dropna(subset=["primary_type"])

# 3. Remplacer les valeurs manquantes du type secondaire
df_clean["secondary_type"] = df_clean["secondary_type"].fillna("None")

# 4. Vérification après nettoyage
print("\nAprès nettoyage :")
print(df_clean.isna().sum())

# 5. Sauvegarder les données propres
df_clean.to_csv("clean_data.csv", index=False)

print("\nLe fichier clean_data.csv a été créé avec succès !")