import os
import joblib
import pandas as pd

from tensorflow.keras.models import load_model


# ==========================================
# PATHS
# ==========================================

MODEL_PATH = "artifacts/employee_attrition_ann.keras"

PREPROCESSOR_PATH = "artifacts/preprocessor.pkl"

THRESHOLD_PATH = "artifacts/threshold.txt"


# ==========================================
# LOAD ARTIFACTS
# ==========================================

model = load_model(
    MODEL_PATH
)

preprocessor = joblib.load(
    PREPROCESSOR_PATH
)

with open(
    THRESHOLD_PATH,
    "r"
) as file:

    threshold = float(
        file.read()
    )


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_attrition(employee_data):

    # Convert input dictionary to DataFrame
    employee_df = pd.DataFrame(
        [employee_data]
    )

    # Apply the SAME preprocessing
    # used during training
    employee_processed = preprocessor.transform(
        employee_df
    )

    # Get probability
    probability = model.predict(
        employee_processed,
        verbose=0
    ).ravel()[0]

    # Apply saved threshold
    prediction = int(
        probability >= threshold
    )

    return probability, prediction


# ==========================================
# TEST PREDICTION
# ==========================================

# if __name__ == "__main__":

#     employee = {
#         "Age": 35,
#         "BusinessTravel": "Travel_Rarely",
#         "DailyRate": 800,
#         "Department": "Research & Development",
#         "DistanceFromHome": 10,
#         "Education": 3,
#         "EducationField": "Life Sciences",
#         "EnvironmentSatisfaction": 3,
#         "Gender": "Male",
#         "HourlyRate": 70,
#         "JobInvolvement": 3,
#         "JobLevel": 2,
#         "JobRole": "Research Scientist",
#         "JobSatisfaction": 3,
#         "MaritalStatus": "Single",
#         "MonthlyIncome": 5000,
#         "MonthlyRate": 15000,
#         "NumCompaniesWorked": 2,
#         "OverTime": "No",
#         "PercentSalaryHike": 15,
#         "PerformanceRating": 3,
#         "RelationshipSatisfaction": 3,
#         "StockOptionLevel": 1,
#         "TotalWorkingYears": 10,
#         "TrainingTimesLastYear": 3,
#         "WorkLifeBalance": 3,
#         "YearsAtCompany": 5,
#         "YearsInCurrentRole": 3,
#         "YearsSinceLastPromotion": 1,
#         "YearsWithCurrManager": 3
#     }

#     probability, prediction = predict_attrition(
#         employee
#     )

#     print("=" * 50)
#     print("Employee Attrition Prediction")
#     print("=" * 50)

#     print(
#         f"Attrition Probability: "
#         f"{probability:.4f}"
#     )

#     print(
#         f"Decision Threshold: "
#         f"{threshold:.4f}"
#     )

#     if prediction == 1:

#         print(
#             "Prediction: Likely to Leave"
#         )

#     else:

#         print(
#             "Prediction: Likely to Stay"
#         )