import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

# Load the train/test data
X_train = pd.read_csv('../data/X_train.csv')
X_test = pd.read_csv('../data/X_test.csv')
y_train = pd.read_csv('../data/y_train.csv').values.ravel()  # flatten to 1D
y_test = pd.read_csv('../data/y_test.csv').values.ravel()

# Train the model
print("🚀 Training Logistic Regression...")
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train, y_train)

# Evaluate
print("\n📊 Model Performance on Test Set:")
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, 'models/logistic_model.joblib')
print("\n✅ Model saved to models/logistic_model.joblib")
