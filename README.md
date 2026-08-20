# Employee Attrition Prediction using ANN

An end-to-end Machine Learning project that predicts whether an employee is likely to leave an organization using an Artificial Neural Network (ANN).

The project includes exploratory data analysis, preprocessing, ANN model development, overfitting control, threshold tuning, model evaluation, and a Streamlit web application for real-time predictions.

---

## Project Overview

Employee attrition is an important business problem because replacing experienced employees can be expensive and can affect productivity.

This project uses employee-related information such as:

- Age
- Job Role
- Monthly Income
- Overtime
- Job Satisfaction
- Work-Life Balance
- Job Level
- Years at Company
- Distance From Home
- Business Travel
- Education
- Performance Rating
- and other employee attributes

to predict employee attrition.

---

## Machine Learning Workflow

The project follows an end-to-end machine learning workflow:

```text
Raw Dataset
     ↓
Data Cleaning
     ↓
Exploratory Data Analysis
     ↓
Train / Validation / Test Split
     ↓
Feature Preprocessing
     ↓
StandardScaler + OneHotEncoder
     ↓
ANN Model
     ↓
Dropout + EarlyStopping
     ↓
Threshold Tuning
     ↓
Model Evaluation
     ↓
Model Persistence
     ↓
Streamlit Deployment

---

## Dataset & Preprocessing

The project uses the IBM HR Employee Attrition dataset containing employee demographic, job, compensation, satisfaction, and work-related information.

### Data Preparation

The following preprocessing steps were performed:

- Removed non-informative and constant columns such as `EmployeeNumber`, `EmployeeCount`, `Over18`, and `StandardHours`.
- Converted the target variable `Attrition` from categorical values to binary values:
  - `No → 0`
  - `Yes → 1`
- Split the data into training, validation, and test sets using stratified sampling.
- Standardized numerical features using `StandardScaler`.
- Encoded categorical features using `OneHotEncoder`.
- Combined numerical and categorical transformations using `ColumnTransformer`.

After preprocessing, the model receives **51 input features**.

The preprocessor is fitted only on the training data to prevent data leakage.

---

## ANN Architecture

The final model is a feed-forward Artificial Neural Network designed for binary classification.

```text
Input Layer
51 features
      ↓
Dense Layer
32 neurons + ReLU
      ↓
Dropout (30%)
      ↓
Dense Layer
16 neurons + ReLU
      ↓
Dropout (20%)
      ↓
Output Layer
1 neuron + Sigmoid

---

## Model Performance

The final ANN model achieved the following performance on the test set:

| Metric | Score |
|---|---:|
| Accuracy | 85.37% |
| Attrition Precision | 55% |
| Attrition Recall | 49% |
| Attrition F1-Score | 52% |
| ROC-AUC | 0.778 |

### Confusion Matrix

```text
                Predicted
              No Attrition  Attrition

Actual
No Attrition       228          19
Attrition           24          23

### Target

```text
0 → No Attrition
1 → Attrition

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- Streamlit
- Joblib