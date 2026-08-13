import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from ucimlrepo import fetch_ucirepo

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------

print("Loading dataset...")

phishing_websites = fetch_ucirepo(id=327)

X = phishing_websites.data.features.copy()
y = phishing_websites.data.targets.copy()

# Make sure features are numeric
X = X.astype("float64")

# Convert target to a 1-dimensional Series
y = y.squeeze()

print("\nDataset loaded successfully.")
print(f"Number of rows: {X.shape[0]}")
print(f"Number of features: {X.shape[1]}")

print("\nTarget distribution:")
print(y.value_counts())


# ---------------------------------------------------------
# 2. Convert labels
# ---------------------------------------------------------
# Original UCI labels:
# -1 = phishing
#  1 = legitimate
#
# Our labels:
# 1 = phishing
# 0 = legitimate

y = y.map({
    -1: 1,
    1: 0
})


# ---------------------------------------------------------
# 3. Train / Validation / Test split
# ---------------------------------------------------------

# First split:
# 70% training
# 30% temporary data

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Second split:
# Temporary 30% becomes:
# 15% validation
# 15% test

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nData split:")
print(f"Training samples:   {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Test samples:       {len(X_test)}")


# ---------------------------------------------------------
# 4. Create Logistic Regression model
# ---------------------------------------------------------

def create_model(c_value):
    return LogisticRegression(
        C=c_value,
        max_iter=1000,
        solver="liblinear",
        random_state=42
    )


# ---------------------------------------------------------
# 5. Train models and evaluate on validation set
# ---------------------------------------------------------

c_values = [0.1, 1.0, 10.0]

validation_results = []

print("\nValidation results:")

for c_value in c_values:

    model = create_model(c_value)

    model.fit(
        X_train,
        y_train
    )

    validation_predictions = model.predict(
        X_val
    )

    validation_f1 = f1_score(
        y_val,
        validation_predictions
    )

    validation_results.append(
        {
            "C": c_value,
            "F1 Score": validation_f1
        }
    )

    print(
        f"C = {c_value:<5} "
        f"Validation F1 = {validation_f1:.4f}"
    )


# ---------------------------------------------------------
# 6. Select best model
# ---------------------------------------------------------

best_result = max(
    validation_results,
    key=lambda x: x["F1 Score"]
)

best_c = best_result["C"]

print(
    f"\nBest C value selected using validation set: {best_c}"
)


# ---------------------------------------------------------
# 7. Train final model
# ---------------------------------------------------------

final_model = create_model(best_c)

final_model.fit(
    X_train,
    y_train
)


# ---------------------------------------------------------
# 8. Evaluate final model on TEST set
# ---------------------------------------------------------

test_predictions = final_model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    test_predictions
)

precision = precision_score(
    y_test,
    test_predictions
)

recall = recall_score(
    y_test,
    test_predictions
)

f1 = f1_score(
    y_test,
    test_predictions
)

print("\n==============================")
print("FINAL TEST RESULTS")
print("==============================")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")


# ---------------------------------------------------------
# 9. Classification report
# ---------------------------------------------------------

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        test_predictions,
        target_names=[
            "Legitimate",
            "Phishing"
        ]
    )
)


# ---------------------------------------------------------
# 10. Create confusion matrix
# ---------------------------------------------------------

cm = confusion_matrix(
    y_test,
    test_predictions
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Legitimate",
        "Phishing"
    ]
)

display.plot()

plt.title(
    "Phishing Website Detection - Confusion Matrix"
)

os.makedirs(
    "outputs",
    exist_ok=True
)

plt.savefig(
    "outputs/confusion_matrix.png",
    bbox_inches="tight"
)

plt.close()

print(
    "\nConfusion matrix saved to:"
)

print(
    "outputs/confusion_matrix.png"
)


# ---------------------------------------------------------
# 11. Save trained model
# ---------------------------------------------------------

os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    final_model,
    "models/phishing_model.joblib"
)

print(
    "\nTrained model saved to:"
)

print(
    "models/phishing_model.joblib"
)


# ---------------------------------------------------------
# 12. Finished
# ---------------------------------------------------------

print(
    "\nProject completed successfully!"
)