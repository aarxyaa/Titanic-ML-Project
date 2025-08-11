"""
Titanic Dataset - Exploratory Data Analysis (EDA)
Author: Arya Jadhav
Description:
This script performs data exploration and visualization 
on the Titanic dataset (train.csv). 
It covers:
- Basic dataset overview
- Missing value analysis
- Survival rate analysis
- Visualizations
"""

# =========================
# Import Libraries
# =========================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# Load Dataset
# =========================
df = pd.read_csv('train.csv')

print("=== TITANIC DATASET EDA ===\n")

# =========================
# Dataset Overview
# =========================
print("Dataset Info:")
print(df.info())
print("\nFirst 5 Rows:")
print(df.head())
print("\nStatistical Summary:")
print(df.describe())

# =========================
# Missing Values
# =========================
print("\nMissing Values:")
print(df.isnull().sum())
print("="*50)

# =========================
# Survival Analysis
# =========================
print("\nSurvival Rate by Gender:")
print(pd.crosstab(df['Sex'], df['Survived'], normalize='index'))

print("\nSurvival Rate by Class:")
print(pd.crosstab(df['Pclass'], df['Survived'], normalize='index'))

# =========================
# Visualizations
# =========================
sns.set_style("whitegrid")

# 1. Missing values heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title("Missing Values Heatmap")
plt.savefig("missing_values_heatmap.png")
plt.close()

# 2. Survival count
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', data=df, palette='coolwarm')
plt.title("Survival Count")
plt.savefig("survival_count.png")
plt.close()

# 3. Survival by gender
plt.figure(figsize=(6, 4))
sns.countplot(x='Sex', hue='Survived', data=df, palette='Set2')
plt.title("Survival by Gender")
plt.savefig("survival_by_gender.png")
plt.close()

# 4. Survival by passenger class
plt.figure(figsize=(6, 4))
sns.countplot(x='Pclass', hue='Survived', data=df, palette='Set1')
plt.title("Survival by Passenger Class")
plt.savefig("survival_by_class.png")
plt.close()

# 5. Age distribution by survival
plt.figure(figsize=(8, 5))
sns.histplot(df, x='Age', hue='Survived', multiple='stack', palette='Set2', bins=30)
plt.title("Age Distribution by Survival")
plt.savefig("age_distribution_by_survival.png")
plt.close()

# =========================
# Pairplot (numeric features)
# =========================
numeric_features = ['Age', 'SibSp', 'Parch', 'Fare']
df_clean = df[numeric_features + ['Survived']].dropna()

sns.pairplot(df_clean, hue='Survived', diag_kind='hist', palette='husl')
plt.suptitle('Pairplot of Titanic Features by Survival', y=1.02)
plt.savefig("pairplot_titanic.png")
plt.close()

print("\nEDA Completed. Visualizations saved as PNG files.")
