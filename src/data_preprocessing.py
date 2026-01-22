import pandas as pd
from sklearn.model_selection import train_test_split

# Load the dataset
df = pd.read_csv('data/creditcard.csv')

# Basic info
print("🧾 Dataset shape:", df.shape)
print("\n📊 First few rows:")
print(df.head())

# Check for missing values
print("\n🕳️ Missing values:\n", df.isnull().sum())

# Class distribution
print("\n🔍 Class distribution:\n", df['Class'].value_counts())

# Feature matrix X and target vector y
X = df.drop('Class', axis=1)
y = df['Class']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("\n✅ Data split complete:")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Optionally save for reuse
X_train.to_csv('../data/X_train.csv', index=False)
X_test.to_csv('../data/X_test.csv', index=False)
y_train.to_csv('../data/y_train.csv', index=False)
y_test.to_csv('../data/y_test.csv', index=False)
