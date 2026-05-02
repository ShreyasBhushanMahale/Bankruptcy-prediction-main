import os
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load dataset
df = pd.read_excel(
    os.path.join(BASE_DIR, "Bankruptcy-Prevention.xlsx"),
    sheet_name="bankruptcy-prevention",
)

# Encode target column
le = LabelEncoder()
df["class"] = le.fit_transform(df["class"])

# Split data into training and testing sets
X = df.drop("class", axis=1)
y = df["class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Evaluate model
accuracy = model.score(X_test, y_test)
print(f"Model accuracy: {accuracy}")

# Save model
with open(os.path.join(BASE_DIR, "bankruptcy_model.pkl"), "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully")
