import streamlit as st
import pandas as pd
import numpy as np
import joblib
st.set_page_config(
    page_title="Credit Risk Platform",
    page_icon="💳",
    layout="wide"
)
@st.cache_resource
def load_model():

    return joblib.load(
        "models/best_model.pkl"
    )

model = load_model()
@st.cache_resource
def load_defaults():

    return joblib.load(
        "models/feature_defaults.pkl"
    )

feature_defaults = load_defaults()
@st.cache_data
def load_features():

    df = pd.read_csv(
        "data/selected_features.csv"
    )

    return df["Feature"].tolist()

selected_features = load_features()
st.title("💳 Credit Risk Assessment Platform")

st.write(
    "Machine Learning based loan default risk assessment."
)

st.divider()
st.header("👤 Applicant Information")
col1, col2, col3 = st.columns(3)

with col1:

    income = st.number_input(
        "Annual Income (₹)",
        min_value=0.0,
        value=300000.0,
        step=10000.0
    )

with col2:

    credit = st.number_input(
        "Loan Amount (₹)",
        min_value=0.0,
        value=500000.0,
        step=10000.0
    )

with col3:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )
col1, col2, col3 = st.columns(3)
with col1:

    children = st.number_input(
        "Number of Children",
        min_value=0,
        max_value=10,
        value=0
    )
with col2:

    family_members = st.number_input(
        "Family Members",
        min_value=1,
        max_value=15,
        value=2
    )
with col3:

    employment_years = st.number_input(
        "Employment Experience (Years)",
        min_value=0.0,
        max_value=60.0,
        value=5.0
    )
col1, col2, col3 = st.columns(3)

with col1:
    education = st.selectbox(
        "Education",
        [
            "Secondary / secondary special",
            "Higher education",
            "Incomplete higher",
            "Lower secondary",
            "Academic degree"
        ]
    )
with col2:
    gender = st.selectbox(
        "Gender",
        [
            "Male",
            "Female"
        ]
    )
with col3:
    own_car = st.selectbox(
        "Own Car",
        [
            "Yes",
            "No"
        ]
    )
col1, col2, col3 = st.columns(3)
with col1:
    own_property = st.selectbox(
        "Own Property",
        [
            "Yes",
            "No"
        ]
    )
with col2:
    income_type = st.selectbox(
        "Income Type",
        [
            "Working",
            "Commercial associate",
            "Pensioner",
            "State servant",
            "Student"
        ]
    )
with col3:
    family_status = st.selectbox(
        "Family Status",
        [
            "Single / not married",
            "Married",
            "Civil marriage",
            "Separated",
            "Widow"
        ]
    )
loan_income_ratio = (
    credit / income
    if income > 0
    else 0
)
st.info(
    f"Loan-to-Income Ratio: {loan_income_ratio:.2f}"
)
st.divider()
if st.button(
    "🔍 Assess Credit Risk",
    type="primary",
    use_container_width=True
):
    input_data = pd.DataFrame(
        index=[0],
        columns=selected_features
    )
    for feature in selected_features:

        if feature in feature_defaults["numerical"]:

            input_data.loc[
                0,
                feature
            ] = feature_defaults["numerical"][feature]

    for feature in selected_features:

        if feature in feature_defaults["categorical"]:

            input_data.loc[
                0,
                feature
            ] = feature_defaults["categorical"][feature]
    if "AMT_INCOME_TOTAL" in input_data.columns:

        input_data.loc[
            0,
            "AMT_INCOME_TOTAL"
        ] = income

    if "AMT_CREDIT" in input_data.columns:

        input_data.loc[
            0,
            "AMT_CREDIT"
        ] = credit

    if "CNT_CHILDREN" in input_data.columns:

        input_data.loc[
            0,
            "CNT_CHILDREN"
        ] = children

    if "CNT_FAM_MEMBERS" in input_data.columns:

        input_data.loc[
            0,
            "CNT_FAM_MEMBERS"
        ] = family_members

    if "DAYS_BIRTH" in input_data.columns:

        input_data.loc[
            0,
            "DAYS_BIRTH"
        ] = -(age * 365)

    if "DAYS_EMPLOYED" in input_data.columns:
        input_data.loc[
            0,
            "DAYS_EMPLOYED"
        ] = -(employment_years * 365)

    if "CODE_GENDER" in input_data.columns:
        input_data.loc[
            0,
            "CODE_GENDER"
        ] = (
            "M"
            if gender == "Male"
            else "F"
        )

    if "FLAG_OWN_CAR" in input_data.columns:
        input_data.loc[
            0,
            "FLAG_OWN_CAR"
        ] = (
            "Y"
            if own_car == "Yes"
            else "N"
        )

    if "FLAG_OWN_REALTY" in input_data.columns:
        input_data.loc[
            0,
            "FLAG_OWN_REALTY"
        ] = (
            "Y"
            if own_property == "Yes"
            else "N"
        )

    if "NAME_EDUCATION_TYPE" in input_data.columns:
        input_data.loc[
            0,
            "NAME_EDUCATION_TYPE"
        ] = education

    if "NAME_INCOME_TYPE" in input_data.columns:
        input_data.loc[
            0,
            "NAME_INCOME_TYPE"
        ] = income_type

    if "NAME_FAMILY_STATUS" in input_data.columns:
        input_data.loc[
            0,
            "NAME_FAMILY_STATUS"
        ] = family_status

    for feature in feature_defaults["numerical"]:

        if feature in input_data.columns:

            input_data[feature] = pd.to_numeric(
                input_data[feature],
                errors="coerce"
            )
    try:
        probability = model.predict_proba(
            input_data
        )[0][1]

    except Exception as e:
        st.error(
            "Prediction failed. "
            "The input features do not match "
            "the model training features."
        )
        st.exception(e)
        st.stop()

    if probability < 0.20:
        risk = "LOW"
        recommendation = "APPROVE"

    elif probability < 0.50:
        risk = "MEDIUM"
        recommendation = "MANUAL REVIEW"
    else:
        risk = "HIGH"
        recommendation = "HIGH RISK"
    pd_default = probability
    lgd = 0.45
    ead = credit
    expected_loss = (
        pd_default *
        lgd *
        ead
    )
    st.divider()
    st.header("📊 Credit Risk Assessment")

    col1, col2, col3, col4 = st.columns(4)
    with col1:

        st.metric(
            "Default Probability",
            f"{probability:.2%}"
        )

    with col2:

        st.metric(
            "Risk Level",
            risk
        )
    with col3:

        st.metric(
            "Expected Loss",
            f"₹{expected_loss:,.0f}"
        )

    with col4:

        st.metric(
            "Recommendation",
            recommendation
        )
    st.subheader("📈 Risk Score")
    st.progress(
        min(float(probability), 1.0)
    )

    st.write(
        f"Estimated probability of default: "
        f"**{probability:.2%}**"
    )

    st.subheader("💰 Financial Summary")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "Annual Income",
            f"₹{income:,.0f}"
        )
    with col2:
        st.metric(
            "Requested Credit",
            f"₹{credit:,.0f}"
        )
    with col3:
        st.metric(
            "Loan / Income",
            f"{loan_income_ratio:.2f}"
        )
    st.subheader("💵 Expected Loss Analysis")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "Probability of Default",
            f"{pd_default:.2%}"
        )
    with col2:
        st.metric(
            "Loss Given Default",
            f"{lgd:.0%}"
        )
    with col3:
        st.metric(
            "Expected Loss",
            f"₹{expected_loss:,.0f}"
        )
    st.caption(
        "Expected Loss = Probability of Default × "
        "Loss Given Default × Exposure at Default"
    )
    if risk == "LOW":

        st.success(
            "Low predicted default risk. "
            "The applicant can be considered for approval."
        )
    elif risk == "MEDIUM":

        st.warning(
            "Moderate predicted default risk. "
            "Additional credit review is recommended."
        )
    else:
        st.error(
            "High predicted default risk. "
            "The application requires careful review."
        )