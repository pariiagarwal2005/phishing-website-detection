# Phishing Website Detection Using Machine Learning

## Project Overview

This project uses machine learning to classify websites as legitimate or phishing websites.

The goal is to build a simple and reproducible binary classification pipeline using website and URL-related features.

## Dataset

The project uses the Phishing Websites dataset from the UCI Machine Learning Repository.

The dataset contains 11,055 website samples and 30 features.

Source:

https://archive.ics.uci.edu/dataset/327/phishing+websites

## Machine Learning Workflow

The project follows this workflow:

1. Load the dataset
2. Inspect the data
3. Convert the target labels
4. Split the dataset into training, validation, and test sets
5. Standardize the features
6. Train Logistic Regression models
7. Compare different model settings using the validation set
8. Select the best model
9. Evaluate the final model on the test set
10. Generate a confusion matrix
11. Save the trained model

## Dataset Split

- Training: 70%
- Validation: 15%
- Testing: 15%

The test set is kept separate until the final evaluation.

## Model

The project uses Logistic Regression with feature standardization.

Different values of the regularization parameter `C` are tested using the validation set.

## Evaluation Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Project Structure

```text
phishing-website-detection/
│
├── src/
│   └── train.py
│
├── models/
│   └── phishing_model.joblib
│
├── outputs/
│   └── confusion_matrix.png
│
├── .gitignore
├── README.md
└── requirements.txt