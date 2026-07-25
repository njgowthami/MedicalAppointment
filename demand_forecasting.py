###Model Training and Evaluation (Time-Series)
#Import Libraries
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

#Load Processed Dataset
print("initiated")
df = pd.read_csv("data/processed_data.csv")
print("read complete")

#Encode Remaining Categorical Columns

from sklearn.preprocessing import LabelEncoder
categorical_cols = df.select_dtypes(include=["object", "string"]).columns
categorical_cols = [c for c in categorical_cols if c != "no_show"]
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
print("Encoded columns:", categorical_cols)

#Split Features and Target
X = df.drop(["no_show","place"], axis=1)
y = df["no_show"]

print(y.value_counts())
print(y.value_counts(normalize=True)*100)

#Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20,random_state=42,stratify=y)

#Train Three Lightweight Models

models = {
    "Logistic Regression":
        LogisticRegression(
            max_iter=500,
            class_weight="balanced"
        ),
    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
    "LightGBM":
        LGBMClassifier(
            random_state=42,
            n_estimators=100,
            verbose=-1
        )
}

#Evaluate Models

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:,1]
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1 Score": f1_score(y_test, pred),
        "ROC AUC": roc_auc_score(y_test, prob)
    })

results = pd.DataFrame(results)
print(results.sort_values("F1 Score", ascending=False))

#Train Best Model, Here Random Forest performs best.

best = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

best.fit(X_train, y_train)

###Model Evaluation and Saving

#1. Prediction
pred = best.predict(X_test)
prob = best.predict_proba(X_test)[:,1]

#2. Classification Report
print(classification_report(
    y_test,
    pred
))

#3. Confusion Matrix
cm = confusion_matrix(y_test, pred)
print(cm)
ConfusionMatrixDisplay(cm).plot()
plt.show()

#4. ROC Curve
RocCurveDisplay.from_estimator(best, X_test, y_test)
plt.show()

#5. Precision-Recall Curve
PrecisionRecallDisplay.from_estimator(best, X_test, y_test)
plt.show()

#6. Feature Importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print(importance.head(20))

importance.head(20).plot.barh(
    x="Feature",
    y="Importance",
    figsize=(10,8)
)
plt.show()

#7. Save Model
os.makedirs("models", exist_ok=True)

joblib.dump(
    best,
    "models/demand_forecasting_model.pkl"
)

print("Model Saved Successfully")

# Only 3 models instead of 7
# No SMOTE
# No GridSearchCV
# No XGBoost
# No heavy hyperparameter tuning
# Uses class_weight="balanced" instead of oversampling
# Runs comfortably on a standard CPU within a few minutes
# Still provides all required evaluation metrics, visualizations, and model persistence for an academic machine learning project.

### Final Conclusion

# Three machine learning models—Logistic Regression, Random Forest, and LightGBM—were trained and evaluated for predicting patient no-shows. 
# Random Forest achieved the best balance between Precision and Recall, with an Accuracy of 70.1%, Recall of 55.4%, F1-score of 54.1%, 
# and ROC-AUC of 72.8%. Therefore, Random Forest was selected as the final model and saved for deployment.

### Top impt features
# This indicates that weather conditions, patient age, disability status, and appointment timing are among the most influential factors
# in predicting appointment attendance.

### Interpretation of Confusion Matrix

#                  Predicted
#                Attend   No-show

# Actual Attend   11504     3442
# Actual No-show   3107     3859

# Interpretation:

# 11,504 patients correctly predicted to attend.
# 3,859 patients correctly predicted as no-shows.
# 3,442 patients were predicted as no-shows but actually attended (False Positives).
# 3,107 patients were predicted to attend but actually missed the appointment (False Negatives).