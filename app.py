import streamlit as st
import pandas as pd

from src.predict import predict_attrition


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Employee Attrition Predictor",
    layout="wide"
)


# ==========================================
# TITLE
# ==========================================

st.title("Employee Attrition Prediction")

st.write(
    "Predict the probability of employee attrition "
    "using an Artificial Neural Network."
)

st.divider()


# ==========================================
# PERSONAL INFORMATION
# ==========================================

st.subheader("Personal Information")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=60,
        value=35
    )

with col2:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

with col3:
    marital_status = st.selectbox(
        "Marital Status",
        ["Single", "Married", "Divorced"]
    )


# ==========================================
# JOB INFORMATION
# ==========================================

st.subheader("Job Information")

col1, col2, col3 = st.columns(3)

with col1:
    job_role = st.selectbox(
        "Job Role",
        [
            "Sales Executive",
            "Research Scientist",
            "Laboratory Technician",
            "Manufacturing Director",
            "Healthcare Representative",
            "Manager",
            "Sales Representative",
            "Research Director",
            "Human Resources"
        ]
    )

with col2:
    department = st.selectbox(
        "Department",
        [
            "Sales",
            "Research & Development",
            "Human Resources"
        ]
    )

with col3:
    job_level = st.selectbox(
        "Job Level",
        [1, 2, 3, 4, 5]
    )


col1, col2, col3 = st.columns(3)

with col1:
    business_travel = st.selectbox(
        "Business Travel",
        [
            "Travel_Rarely",
            "Travel_Frequently",
            "Non-Travel"
        ]
    )

with col2:
    overtime = st.selectbox(
        "Overtime",
        ["Yes", "No"]
    )

with col3:
    job_involvement = st.selectbox(
        "Job Involvement",
        [1, 2, 3, 4]
    )


# ==========================================
# EXPERIENCE
# ==========================================

st.subheader("Experience & Career")

col1, col2, col3 = st.columns(3)

with col1:
    total_working_years = st.number_input(
        "Total Working Years",
        min_value=0,
        max_value=40,
        value=10
    )

with col2:
    years_at_company = st.number_input(
        "Years at Company",
        min_value=0,
        max_value=40,
        value=5
    )

with col3:
    years_current_role = st.number_input(
        "Years in Current Role",
        min_value=0,
        max_value=20,
        value=3
    )


col1, col2, col3 = st.columns(3)

with col1:
    years_since_promotion = st.number_input(
        "Years Since Last Promotion",
        min_value=0,
        max_value=20,
        value=1
    )

with col2:
    years_with_manager = st.number_input(
        "Years With Current Manager",
        min_value=0,
        max_value=20,
        value=3
    )

with col3:
    num_companies = st.number_input(
        "Number of Companies Worked",
        min_value=0,
        max_value=20,
        value=2
    )


# ==========================================
# COMPENSATION
# ==========================================

st.subheader("Compensation")

col1, col2, col3 = st.columns(3)

with col1:
    monthly_income = st.number_input(
        "Monthly Income",
        min_value=1000,
        max_value=25000,
        value=5000
    )

with col2:
    daily_rate = st.number_input(
        "Daily Rate",
        min_value=100,
        max_value=1500,
        value=800
    )

with col3:
    hourly_rate = st.number_input(
        "Hourly Rate",
        min_value=30,
        max_value=150,
        value=70
    )


col1, col2 = st.columns(2)

with col1:
    monthly_rate = st.number_input(
        "Monthly Rate",
        min_value=2000,
        max_value=30000,
        value=15000
    )

with col2:
    salary_hike = st.number_input(
        "Percent Salary Hike",
        min_value=10,
        max_value=30,
        value=15
    )


# ==========================================
# WORK ENVIRONMENT
# ==========================================

st.subheader("Work Environment")

col1, col2, col3 = st.columns(3)

with col1:
    distance = st.number_input(
        "Distance From Home",
        min_value=1,
        max_value=30,
        value=10
    )

with col2:
    education = st.selectbox(
        "Education Level",
        [1, 2, 3, 4, 5]
    )

with col3:
    education_field = st.selectbox(
        "Education Field",
        [
            "Life Sciences",
            "Medical",
            "Marketing",
            "Technical Degree",
            "Human Resources",
            "Other"
        ]
    )


col1, col2, col3 = st.columns(3)

with col1:
    environment_satisfaction = st.selectbox(
        "Environment Satisfaction",
        [1, 2, 3, 4]
    )

with col2:
    job_satisfaction = st.selectbox(
        "Job Satisfaction",
        [1, 2, 3, 4]
    )

with col3:
    work_life_balance = st.selectbox(
        "Work-Life Balance",
        [1, 2, 3, 4]
    )


# ==========================================
# ADDITIONAL INFORMATION
# ==========================================

st.subheader("Additional Information")

col1, col2, col3 = st.columns(3)

with col1:
    performance_rating = st.selectbox(
        "Performance Rating",
        [3, 4]
    )

with col2:
    relationship_satisfaction = st.selectbox(
        "Relationship Satisfaction",
        [1, 2, 3, 4]
    )

with col3:
    stock_option = st.selectbox(
        "Stock Option Level",
        [0, 1, 2, 3]
    )


training_times = st.number_input(
    "Training Times Last Year",
    min_value=0,
    max_value=10,
    value=3
)


# ==========================================
# PREDICTION
# ==========================================

st.divider()

if st.button(
    "Predict Attrition",
    use_container_width=True
):

    employee = {

        "Age": age,
        "BusinessTravel": business_travel,
        "DailyRate": daily_rate,
        "Department": department,
        "DistanceFromHome": distance,
        "Education": education,
        "EducationField": education_field,
        "EnvironmentSatisfaction": environment_satisfaction,
        "Gender": gender,
        "HourlyRate": hourly_rate,
        "JobInvolvement": job_involvement,
        "JobLevel": job_level,
        "JobRole": job_role,
        "JobSatisfaction": job_satisfaction,
        "MaritalStatus": marital_status,
        "MonthlyIncome": monthly_income,
        "MonthlyRate": monthly_rate,
        "NumCompaniesWorked": num_companies,
        "OverTime": overtime,
        "PercentSalaryHike": salary_hike,
        "PerformanceRating": performance_rating,
        "RelationshipSatisfaction": relationship_satisfaction,
        "StockOptionLevel": stock_option,
        "TotalWorkingYears": total_working_years,
        "TrainingTimesLastYear": training_times,
        "WorkLifeBalance": work_life_balance,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_current_role,
        "YearsSinceLastPromotion": years_since_promotion,
        "YearsWithCurrManager": years_with_manager
    }

    try:

        probability, prediction = predict_attrition(
            employee
        )

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Attrition Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:

            if prediction == 1:

                st.error(
                    "Likely to Leave"
                )

            else:

                st.success(
                    "Likely to Stay"
                )

    except Exception as e:

        st.error(
            f"Prediction error: {e}"
        )