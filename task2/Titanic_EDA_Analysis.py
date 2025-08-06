import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the Titanic dataset
df = pd.read_csv("Titanic-Dataset.csv")

# 1. Summary statistics
print("Summary Statistics:")
print(df.describe(include='all'))

# 2. Histograms for numeric features
df.hist(bins=20, figsize=(14, 10), edgecolor='black')
plt.suptitle("Histograms of Numeric Features")
plt.tight_layout()
plt.show()

# Boxplots for numeric features grouped by 'Survived' (if present)
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
for col in numeric_cols:
    if col != 'Survived':
        sns.boxplot(x='Survived', y=col, data=df)
        plt.title(f'Boxplot of {col} by Survival')
        plt.show()

# 3. Correlation matrix + heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Matrix")
plt.show()

# 4. Pairplot
sns.pairplot(df, hue='Survived')  # Only works if 'Survived' exists and data isn't too large
plt.suptitle("Pairplot of Features")
plt.show()

# 5. Inference (example - not code)
# - Use correlation values, boxplots, and histograms to infer:
#   e.g., "Higher fare slightly increases survival rate", 
#         "Females more likely to survive", etc.
