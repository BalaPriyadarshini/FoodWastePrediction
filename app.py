import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Food Waste Analytics", layout="wide")

def load_model_artifacts():
    with open("models/total_waste_model.pkl", "rb") as f:
        total_waste_model = pickle.load(f)
    with open("models/total_waste_scaler.pkl", "rb") as f:
        total_waste_scaler = pickle.load(f)
    with open("models/total_waste_features.pkl", "rb") as f:
        total_waste_features = pickle.load(f)

    with open("models/economic_loss_model.pkl", "rb") as f:
        economic_loss_model = pickle.load(f)
    with open("models/economic_loss_scaler.pkl", "rb") as f:
        economic_loss_scaler = pickle.load(f)
    with open("models/economic_loss_features.pkl", "rb") as f:
        economic_loss_features = pickle.load(f)

    return {
        "total_waste": {
            "model": total_waste_model,
            "scaler": total_waste_scaler,
            "features": total_waste_features
        },
        "economic_loss": {
            "model": economic_loss_model,
            "scaler": economic_loss_scaler,
            "features": economic_loss_features
        }
    }

models = load_model_artifacts()

# login credentials
users = {"": ""}

def login():
    st.title("🔐 Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if username in users and users[username] == password:
            st.session_state.logged_in = True
            st.session_state.page = "Total Waste Prediction"
        else:
            st.error("Invalid username or password")

def build_input_form(feature_names):
    st.subheader("Enter Feature Values")
    inputs = {}

    country_options = sorted([col.split("_", 1)[1] for col in feature_names if col.startswith("Country_")])
    food_options = sorted([col.split("_", 1)[1] for col in feature_names if col.startswith("Food Category_")])

    selected_country = st.selectbox("Country", country_options)
    for col in feature_names:
        if col.startswith("Country_"):
            inputs[col] = 1 if col == f"Country_{selected_country}" else 0

    selected_food = st.selectbox("Food Category", food_options)
    for col in feature_names:
        if col.startswith("Food Category_"):
            inputs[col] = 1 if col == f"Food Category_{selected_food}" else 0

    for feature in feature_names:
        if feature.startswith("Country_") or feature.startswith("Food Category_"):
            continue  # already handled
        if "year" in feature.lower():
            inputs[feature] = st.number_input(feature, value=2020, step=1, format="%d")  # or another default year
        elif any(sub in feature.lower() for sub in ["population", "waste", "kg", "million", "percent", "tons"]):
            inputs[feature] = st.number_input(feature, value=0.0)
        else:
            inputs[feature] = st.text_input(feature)

    return pd.DataFrame([inputs])

def align_features(input_df, feature_template):
    for col in feature_template:
        if col not in input_df:
            input_df[col] = 0
    input_df = input_df[feature_template]
    return input_df

def page_total_waste():
    st.title("🌎 Total Waste Prediction")
    input_df = build_input_form(models["total_waste"]["features"])
    if st.button("Predict Total Waste"):
        aligned_input = align_features(input_df, models["total_waste"]["features"])
        scaled_input = models["total_waste"]["scaler"].transform(aligned_input)
        prediction = models["total_waste"]["model"].predict(scaled_input)
        st.success(f"Predicted Total Waste: {prediction[0]:,.2f} Tons")

def page_economic_loss():
    st.title("💸 Economic Loss Prediction")
    input_df = build_input_form(models["economic_loss"]["features"])
    if st.button("Predict Economic Loss"):
        aligned_input = align_features(input_df, models["economic_loss"]["features"])
        scaled_input = models["economic_loss"]["scaler"].transform(aligned_input)
        prediction = models["economic_loss"]["model"].predict(scaled_input)
        st.success(f"Predicted Economic Loss: ${prediction[0]:,.2f} Million")

def main():
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    if not st.session_state.logged_in:
        login()
    else:
        st.sidebar.title("🔍 Navigation")
        page = st.sidebar.radio("Choose a Page", ["Total Waste Prediction", "Economic Loss Prediction"])
        if page == "Total Waste Prediction":
            page_total_waste()
        elif page == "Economic Loss Prediction":
            page_economic_loss()

if __name__ == "__main__":
    main()
