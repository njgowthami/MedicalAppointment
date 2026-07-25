import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import AdaBoostClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from imblearn.over_sampling import SMOTE

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

import joblib
import matplotlib.pyplot as plt

#Load Processed Dataset
print("initiated")
df = pd.read_csv("data/processed_data.csv")
print("read complete")

from sklearn.preprocessing import LabelEncoder

# Find all categorical columns except target
categorical_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()

if "no_show" in categorical_cols:
    categorical_cols.remove("no_show")

if "place" in categorical_cols:
    categorical_cols.remove("place")

# Encode all categorical columns
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

print("Encoded columns:", categorical_cols)

#Separate Features and Target
X = df.drop(["no_show","place"], axis=1)
y = df["no_show"]

#Check Class Distribution
print(y.value_counts())
print(y.value_counts(normalize=True) * 100)

#Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

#Handle Class Imbalance
#We'll use SMOTE on the training data only.

LogisticRegression(
    max_iter=500,
    class_weight="balanced"
)

#Train Multiple Models
#Create a dictionary of models.

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=500,class_weight="balanced"),

    "Random Forest":
        RandomForestClassifier(n_estimators=50,random_state=42,n_jobs=-1,class_weight="balanced",max_depth=8),

    "LightGBM":
        LGBMClassifier(random_state=42,n_estimators=100,verbose=-1,max_depth=8,learning_rate=0.05,)
}

#Train and Evaluate All Models
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:,1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test,pred),
        "Precision": precision_score(y_test,pred),
        "Recall": recall_score(y_test,pred),
        "F1 Score": f1_score(y_test,pred),
        "ROC AUC": roc_auc_score(y_test,prob)
    })

#Model Comparison
results = pd.DataFrame(results)

results.sort_values(
    "F1 Score",
    ascending=False
)

#Select Best Model
#The actual best model should be selected based on the evaluation results, not assumed beforehand.
best_model = LGBMClassifier(random_state=42)

best_model.fit(
    X_train,
    y_train
)

#Hyperparameter Tuning
#Example for Random Forest.
params = {
    "n_estimators":[50,100],
    "max_depth":[10,None],
    "min_samples_split":[2,5]
}

best = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    min_samples_split=2,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

best.fit(X_train, y_train)

#Final Predictions
pred = best.predict(X_test)
prob = best.predict_proba(X_test)[:,1]

#Classification Report
print(classification_report(
    y_test,
    pred
))

#Confusion Matrix
cm = confusion_matrix(
    y_test,
    pred
)
print(cm)

#Visualization: CM
from sklearn.metrics import ConfusionMatrixDisplay
ConfusionMatrixDisplay(cm).plot()
plt.show()

#RocCurve
RocCurveDisplay.from_estimator(
    best,
    X_test,
    y_test
)
plt.show()

#Precision-Recall Curve
PrecisionRecallDisplay.from_estimator(
    best,
    X_test,
    y_test
)
plt.show()

#Feature Importance
importance = pd.DataFrame({
    "Feature":X.columns,
    "Importance":best.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

#Visualization:
importance.head(20).plot.barh(
    x="Feature",
    y="Importance",
    figsize=(10,8)
)

#Save Best Model

joblib.dump(best,"models/no_show_model.pkl")

# Your results are:

# Metric	Value
# Accuracy	70%
# Precision	62%
# Recall	23%
# F1 Score	33%
####
# These results are actually better than the previous ones because your Recall improved significantly.

# Metric	Previous	Current
# Accuracy	71%	70%
# Precision	62%	53%
# Recall	23%	56% ✅
# F1 Score	33%	54% ✅

# For a No-Show Prediction system, Recall and F1-score are more important than Accuracy.
###
# Confusion Matrix:

#               Predicted
#              No      Yes
# Actual No   13969    977
# Actual Yes   5383   1583
# Interpretation
# ✅ The model is good at predicting patients who will attend.
# ❌ It misses many no-show patients (low recall of 23%). ---> now increased to 56%

# This is expected because you removed SMOTE. The model favors the majority class.

# 3. Should You Use This Model?

# For an academic project, yes.

# A 71% accuracy with proper evaluation is acceptable. You can explain in your report:

# "The dataset was moderately imbalanced (68:32). To keep the training process lightweight and suitable for CPU execution, "
# "class weighting was used instead of SMOTE. The model achieved 71% accuracy."