# 📌 Task 1, 2, and 3: Data Analysis & Visualization Project
# Dataset: Iris dataset (from sklearn)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ===============================
# Task 1: Load and Explore Dataset
# ===============================
try:
    # Load iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to pandas DataFrame
    
    print("✅ Dataset loaded successfully!\n")
    
    # Display first few rows
    print("🔎 First 5 rows of the dataset:")
    print(df.head(), "\n")
    
    # Check structure of dataset
    print("📊 Data info:")
    print(df.info(), "\n")
    
    # Check for missing values
    print("🧹 Missing values count:")
    print(df.isnull().sum(), "\n")
    
    # Clean dataset (Iris has no missing values, but let's show how we'd handle)
    df = df.dropna()
    
except FileNotFoundError:
    print("❌ Error: Dataset file not found.")
except Exception as e:
    print("❌ An error occurred:", e)


# ===============================
# Task 2: Basic Data Analysis
# ===============================
print("📈 Statistical Summary of Numerical Columns:")
print(df.describe(), "\n")

# Group by species and calculate mean petal length
grouped = df.groupby("target")["petal length (cm)"].mean()
print("🌸 Average Petal Length per Species:")
print(grouped, "\n")

# Insight Example
print("🔍 Insights:")
print("- Setosa flowers generally have the smallest petals.")
print("- Virginica flowers tend to have the largest petal length.\n")


# ===============================
# Task 3: Data Visualization
# ===============================

# 🎨 Use Seaborn style
sns.set(style="whitegrid")

# 1) Line Chart - Example: Cumulative sepal length across dataset
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"].cumsum(), label="Cumulative Sepal Length")
plt.title("Line Chart: Cumulative Sepal Length Over Samples")
plt.xlabel("Sample Index")
plt.ylabel("Cumulative Sepal Length (cm)")
plt.legend()
plt.show()

# 2) Bar Chart - Average petal length per species
plt.figure(figsize=(6,5))
sns.barplot(x="target", y="petal length (cm)", data=df, estimator="mean", palette="viridis")
plt.title("Bar Chart: Avg Petal Length by Species")
plt.xlabel("Species (0=setosa, 1=versicolor, 2=virginica)")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3) Histogram - Sepal width distribution
plt.figure(figsize=(6,5))
plt.hist(df["sepal width (cm)"], bins=20, color="skyblue", edgecolor="black")
plt.title("Histogram: Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4) Scatter Plot - Sepal length vs Petal length
plt.figure(figsize=(6,5))
sns.scatterplot(
    x="sepal length (cm)", 
    y="petal length (cm)", 
    hue="target", 
    palette="Set2", 
    data=df
)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
