# Credit Card Default Prediction – MLOps

## Project Overview

The **Credit Card Default Prediction** project uses Machine Learning to predict whether a credit card customer is likely to default on their payment.

The model uses historical customer information such as credit limit, age, repayment status, bill amounts, and previous payment amounts to make predictions.

A user-friendly web application is developed using Streamlit, allowing users to enter customer details and get predictions.

## Objectives

- Predict whether a customer is likely to default on credit card payments.
- Process and prepare customer data for machine learning.
- Train and save a machine learning model.
- Develop an interactive web application using Streamlit.
- Containerize the application using Docker.
- Manage project source code using Git and GitHub.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Docker
- Git and GitHub
- Pickle

## Project Structure

```text
Credit-Card-Default-Prediction-MLOps/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── train.csv
│       └── test.csv
│
├── models/
│   └── model.pkl
│
├── src/
│   ├── data_preprocessing.py
│   └── model_building.py
│
├── app.py
├── Dockerfile
├── requirements.txt
└── README.md
```

*Note: The folder and file names above represent the main project structure. Adjust them if your actual repository differs.*

## Dataset Description

The dataset contains credit card customer information, including:

- Customer ID
- Credit limit
- Gender
- Education
- Marriage status
- Age
- Previous repayment status
- Bill amounts
- Previous payment amounts

The target column is **default**, which indicates whether the customer defaulted on payment.

## Machine Learning Workflow

1. Load the credit card customer dataset.
2. Clean and preprocess the data.
3. Separate input features and target variable.
4. Split the data into training and testing datasets.
5. Train the machine learning model.
6. Save the trained model as `model.pkl`.
7. Load the trained model into the Streamlit application.
8. Generate predictions based on user input.

## Run the Application Locally

### 1. Clone the Repository

```bash
git clone https://github.com/ParasaramNiharika/Credit-Card-Default-Prediction-MLOps.git
```

### 2. Open the Project Folder

```bash
cd Credit-Card-Default-Prediction-MLOps
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## Run Using Docker

### 1. Build the Docker Image

```bash
docker build -t credit-card-prediction:latest .
```

### 2. Run the Docker Container

```bash
docker run -d --name credit-card-app -p 8501:8501 credit-card-prediction:latest
```

### 3. Open the Application

```text
http://localhost:8501
```

## Live Application

[Open Streamlit Cloud Application](https://credit-card-default-prediction-mlops-pkfcclrrfavtj3nyiwhtbg.streamlit.app/)

## GitHub Repository

[View Project on GitHub](https://github.com/ParasaramNiharika/Credit-Card-Default-Prediction-MLOps)

## Conclusion

This project demonstrates the development of a Machine Learning application for predicting credit card defaults.

It combines data preprocessing, model training, Streamlit application development, Docker containerization, and GitHub-based version control into a single project workflow.
