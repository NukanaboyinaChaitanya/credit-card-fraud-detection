# 💳 Credit Card Fraud Detection

A machine learning project to detect fraudulent credit card transactions using Logistic Regression, with a Streamlit web app for real-time predictions.

## 📌 Problem Statement

Fraudulent transactions make up a very small fraction of all credit card transactions, which makes this a highly imbalanced classification problem. A model that just predicts "legitimate" every time would already be over 99% accurate but completely useless. This project handles that imbalance and builds a working model to flag fraud.

## 📊 Dataset

- Source: Kaggle Credit Card Fraud Detection dataset
- 63,472 transactions total
- Features: Time, Amount, and V1–V28 (PCA-transformed features)
- Target: Class (0 = Legitimate, 1 = Fraudulent)
- Only 165 transactions are fraudulent (~0.26% of the data)

## 🔧 Approach

1. Checked and handled missing values using mean imputation
2. Balanced the dataset using random undersampling — brought the legitimate class down to match the fraud class (165 vs 165)
3. Split data into train/test sets (80/20, stratified)
4. Trained a Logistic Regression model on the balanced data
5. Built a Streamlit app where a user can paste in transaction feature values and get an instant prediction

## 📈 Results

Test accuracy: 92.4% on the balanced test set

Since this is measured on a small, balanced sample, accuracy isn't the full picture for a fraud problem — precision and recall would matter more in a real deployment where the classes are highly imbalanced.

## 🛠️ Tech Stack

Python, Pandas, NumPy, scikit-learn, Streamlit

## 🚀 Running Locally

```bash
git clone https://github.com/NukanaboyinaChaitanya/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install numpy pandas scikit-learn streamlit
streamlit run mainapp.py
```

Open `http://localhost:8501` and enter comma-separated feature values to get a prediction.

## 🔮 What I'd Improve Next

- Use precision, recall, and F1-score instead of relying on accuracy
- Try SMOTE instead of undersampling so less data is thrown away
- Compare against tree-based models like Random Forest
- Use cross-validation instead of a single train/test split
- Replace the raw text input in the app with individual labeled fields

## 📁 Project Structure

```
├── Credit_card_fraud_detection.ipynb   # data cleaning, EDA, model training
├── mainapp.py                          # Streamlit app
└── README.md
```
now a days credit card fruads are increasing more in number in order to reduce the fraud cases we are noe building a machine learning model
