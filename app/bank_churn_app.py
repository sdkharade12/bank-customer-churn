import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Load Model
model = joblib.load('../models/bank_churn_rf_pipeline.pkl')

THRESHOLD = 0.35 # final selected threshold

# App UI
st.set_page_config(page_title = 'Bank Churn Prediction', layout = 'centered')

st.title('🏦 Bank Customer Churn Prediction')
st.markdown('This app predicts whether a bank customer is **likely to churn** based on their profile')

st.divider()

def init_state():
    defaults = {
        'age': 40,
        'tenure': 3,
        'balance': '',
        'products': 'Select',
        'salary': '',
        'country': 'Select',
        'gender': 'Select',
        'score': 'Select',
        'card': 'Select',
        'active': 'Select',
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
init_state()

def reset_inputs():
    st.session_state.clear()
    st.rerun()

# User Inputs
st.subheader('Customer Details')

age = st.slider('Age', 18, 100, 40, key = 'age')
tenure = st.slider('Tenure (years)', 0, 10, 3, key = 'tenure')
balance = st.text_input('Account Balance', placeholder = 'eg:- 50000', key = 'balance')
products_number = st.selectbox('Number of products', [1, 2, 3, 4], key = 'products')
estimated_salary = st.text_input('Estimated Salary', placeholder = 'eg:- 75000', key = 'salary')
country = st.selectbox('Country', ['France', 'Germany', 'Spain'], key = 'country')
gender = st.selectbox('Gender', ['Male', 'Female'], key = 'gender')
credit_score_bucket = st.selectbox(
    'Credit Score Category',
    [
        'Poor (< 600)',
        'Average(600 - 700)',
        'Good (> 800)'
    ], key = 'score'
)
credit_score_bucket = credit_score_bucket.split(" ")[0] # model-compatible value

# Yes / No inputs for binary features
credit_card_ui = st.selectbox('Has Credit Card', ['Yes', 'No'], key = 'card')
active_member_ui = st.selectbox('Is Active Member?', ['Yes', 'No'], key = 'active')

credit_card = 1 if credit_card_ui == 'Yes' else 0
active_member = 1 if active_member_ui == 'Yes' else 0

st.divider()

# Buttons
col1, col2 = st.columns(2)

predict = col1.button('Predict Churn')
clear = col2.button('Clear All Inputs')

if clear:
    reset_inputs()

# Prediction Logic
if predict:
    try:
        age = int(age)
        tenure = int(tenure)
        balance = int(balance)
        products_number = int(products_number)
        estimated_salary = float(estimated_salary)

        balance_log = np.log1p(balance)

        is_balance_zero = int(balance == 0)
        is_senior = int(age >= 60)
        has_multiple_products = int(products_number > 1)

        input_df = pd.DataFrame([{
            'age': age,
            'tenure': tenure,
            'balance_log': balance_log,
            'products_number': products_number,
            'estimated_salary': estimated_salary,
            'country': country,
            'gender': gender,
            'credit_score_bucket': credit_score_bucket,
            'credit_card': credit_card,
            'active_member': active_member,
            'is_balance_zero': is_balance_zero,
            'is_senior': is_senior,
            'has_multiple_products': has_multiple_products,
        }])

        churn_prob = model.predict_proba(input_df)[0, 1]
        prediction = int(churn_prob >= THRESHOLD)

        st.divider()
        st.subheader('Prediction Result')
        st.metric('Churn Probability', f'{churn_prob:.2f}')

        if prediction == 1:
            st.error('⚠️ Customer is **LIKELY to churn**')
        else:
            st.success('✅ Cutomer is **NOT likely to churn**')
        st.caption(f'Decision threshold = {THRESHOLD}')
    except ValueError:
        st.warning('⚠️ Please enter valid numeric values in all fields!')