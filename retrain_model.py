import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import pickle

print("Loading dataset...")
df = pd.read_csv('diabetes_prediction_dataset.csv')

features = ['gender', 'age', 'hypertension', 'smoking_history', 'bmi']
X = df[features].copy()
y = df['diabetes'].copy()

print("Encoding categories...")
gender_map = {'Female': 0, 'Male': 1, 'Other': 2}
smoking_map = {'No Info': 0, 'never': 1, 'former': 2, 'current': 3, 'not current': 4, 'ever': 5}

X['gender'] = X['gender'].map(gender_map).fillna(0)
X['smoking_history'] = X['smoking_history'].map(smoking_map).fillna(0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training balanced Logistic Regression Pipeline...")
# Switched from Random Forest to Logistic Regression to solve Simpson's Paradox (Monotonic scaling issue)
model = Pipeline([
    ('scaler', StandardScaler()),
    ('lr', LogisticRegression(class_weight='balanced', random_state=42))
])
model.fit(X_train, y_train)

print("\nModel Evaluation:")
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

with open('diabetes_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("Re-trained model saved to diabetes_model.pkl")
