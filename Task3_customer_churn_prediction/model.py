import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# Remove customerID
df.drop("customerID", axis=1, inplace=True)

# Convert ALL categorical columns to numbers
df = pd.get_dummies(df, drop_first=True)

# Features and Target
X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)

print("Training Model...")
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

print("\nTraining Completed!")
print(f"\nAccuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))