# Phishing Website Detection Using Machine Learning

A simple machine learning classification project that predicts whether a website is **legitimate or phishing** based on website-related features.

## About the Project

This project was created to demonstrate a basic machine learning classification workflow in Python.

The model is trained using the **Phishing Websites dataset from the UCI Machine Learning Repository**. The dataset contains:

* **11,055 website samples**
* **30 features**
* Two classes: **Legitimate** and **Phishing**

## Machine Learning Process

The dataset is divided into:

* **70% Training Data** – used to train the model
* **15% Validation Data** – used to select the best model setting
* **15% Test Data** – used for final evaluation

The project uses **Logistic Regression** as the classification algorithm.

Different values of the regularization parameter `C` are tested:

| C Value | Validation F1 Score |
| ------- | ------------------: |
| 0.1     |              0.9161 |
| 1.0     |              0.9149 |
| 10.0    |              0.9134 |

The best value selected using the validation set is **C = 0.1**.

## Final Results

The final model was evaluated on **1,659 unseen test samples**.

| Metric    |      Score |
| --------- | ---------: |
| Accuracy  | **93.55%** |
| Precision | **93.85%** |
| Recall    | **91.43%** |
| F1 Score  | **92.63%** |

The project also generates a **confusion matrix** to visualize the model's predictions.

## Project Structure

```text
phishing-website-detection/
├── src/
│   └── train.py
├── models/
│   └── phishing_model.joblib
├── outputs/
│   └── confusion_matrix.png
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## How to Run

Clone the repository:

```bash
git clone https://github.com/pariiagarwal2005/phishing-website-detection.git
cd phishing-website-detection
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the classifier:

```bash
python src/train.py
```

The program will train the classifier, select the best model setting, calculate the final test accuracy and other evaluation metrics, generate a confusion matrix, and save the trained model.

## Technologies Used

* Python
* pandas
* NumPy
* scikit-learn
* Matplotlib
* Git & GitHub

## Dataset

**UCI Machine Learning Repository – Phishing Websites Dataset**

Dataset ID: 327

## Conclusion

The project successfully builds and tests a binary classification model for phishing website detection. The final Logistic Regression classifier achieves approximately **93.55% accuracy** on unseen test data.
