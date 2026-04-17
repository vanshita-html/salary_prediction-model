
import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder

# --- Load the trained models ---
try:
    with open('random_forest_regressor_model.pkl', 'rb') as file:
        rf_model = pickle.load(file)
    with open('knn_regressor_model.pkl', 'rb') as file:
        knn_model = pickle.load(file)
except FileNotFoundError:
    st.error("Model files not found. Please ensure 'random_forest_regressor_model.pkl' and 'knn_regressor_model.pkl' are in the same directory.")
    st.stop()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

st.title("Salary Prediction App")
st.write("Enter the details to predict the salary.")

# --- Reconstruct Label Encoders (crucial for consistent preprocessing) ---
# To ensure consistent encoding, we need the exact unique categories used during training.
# Since the LabelEncoder objects were not saved, we will re-fit new encoders
# on the original (pre-processed) data to get the same mappings.

try:
    # Load the original data to get all unique categorical values
    original_df_for_mapping = pd.read_csv('Salary_Data.csv')

    # Apply the same imputation steps as performed during training to get consistent data for mapping
    for col in ['Age', 'Years of Experience', 'Salary']:
        if col in original_df_for_mapping.columns:
            median_val = original_df_for_mapping[col].median()
            original_df_for_mapping[col].fillna(median_val, inplace=True)
    for col in ['Gender', 'Education Level', 'Job Title']:
        if col in original_df_for_mapping.columns:
            mode_val = original_df_for_mapping[col].mode()[0]
            original_df_for_mapping[col].fillna(mode_val, inplace=True)

    original_df_for_mapping.drop_duplicates(inplace=True)

    # Fit LabelEncoders for each categorical column
    gender_encoder = LabelEncoder()
    gender_encoder.fit(original_df_for_mapping['Gender'])
    gender_map = dict(zip(gender_encoder.classes_, gender_encoder.transform(gender_encoder.classes_)))

    education_encoder = LabelEncoder()
    education_encoder.fit(original_df_for_mapping['Education Level'])
    education_map = dict(zip(education_encoder.classes_, education_encoder.transform(education_encoder.classes_)))

    job_title_encoder = LabelEncoder()
    job_title_encoder.fit(original_df_for_mapping['Job Title'])
    job_title_map = dict(zip(job_title_encoder.classes_, job_title_encoder.transform(job_title_encoder.classes_)))

    mode_job_title_str = original_df_for_mapping['Job Title'].mode()[0] # Get the most frequent job title

except FileNotFoundError:
    st.error("Original 'Salary_Data.csv' not found. Cannot reconstruct categorical mappings.")
    st.stop()
except Exception as e:
    st.error(f"Error preparing categorical mappings: {e}")
    st.stop()

# --- User Inputs ---
age = st.slider("Age", 18, 65, 30)
gender_str = st.selectbox("Gender", options=list(gender_map.keys()))
education_level_str = st.selectbox("Education Level", options=list(education_map.keys()))
years_experience = st.slider("Years of Experience", 0.0, 30.0, 5.0, 0.5)

# For Job Title, use a selectbox of all known titles
job_title_options = sorted(job_title_map.keys())
job_title_str = st.selectbox(
    "Job Title", 
    options=job_title_options, 
    index=job_title_options.index(mode_job_title_str) if mode_job_title_str in job_title_options else 0
)

# --- Preprocessing User Input ---
input_data = pd.DataFrame([{
    'Age': age,
    'Gender': gender_map[gender_str],
    'Education Level': education_map[education_level_str],
    'Job Title': job_title_map[job_title_str], # Use the mapped value from the selectbox
    'Years of Experience': years_experience
}])

# --- Prediction ---
if st.button("Predict Salary"):
    rf_prediction = rf_model.predict(input_data)[0]
    knn_prediction = knn_model.predict(input_data)[0]

    st.subheader("Predicted Salaries:")
    st.write(f"Random Forest Regressor: ${rf_prediction:,.2f}")
    st.write(f"K-Nearest Neighbors Regressor: ${knn_prediction:,.2f}")
    st.info("The Random Forest Regressor generally performed better based on R-squared and MAE.")
