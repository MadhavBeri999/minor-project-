# ===============================
# 🎓 Placement Prediction Streamlit App
# ===============================

import streamlit as st
import pandas as pd
import pickle

# -----------------------------------------------------
# Load trained pipeline (.pkl)
# -----------------------------------------------------
MODEL_PATH = "placement_best_model.pkl"  # <-- use your saved model file name
with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

# -----------------------------------------------------
# Streamlit Page Setup
# -----------------------------------------------------
st.set_page_config(
    page_title="Placement Prediction App",
    page_icon="🎓",
    layout="centered"
)

# -----------------------------------------------------
# App Header
# -----------------------------------------------------
st.title("🎓 Placement Prediction System")
st.markdown("Predict whether a student will get **placed** based on academic and activity details.")
st.divider()

# -----------------------------------------------------
# Input Section
# -----------------------------------------------------
st.subheader("🧾 Enter your details below:")

college_tier = st.selectbox("🏫 College Tier", ["tier1", "tier2", "tier3"])
cgpa = st.number_input("📘 CGPA (0 - 10 scale)", min_value=0.0, max_value=10.0, step=0.1)
internship = st.selectbox("💼 Completed Internship?", ["Yes", "No"])
num_certifications = st.number_input("📜 Number of Certifications", min_value=0, max_value=20, step=1)
num_backlogs = st.number_input("📚 Number of Backlogs", min_value=0, max_value=10, step=1)
num_projects = st.number_input("💡 Number of Projects", min_value=0, max_value=20, step=1)

# Collect inputs into a DataFrame
input_data = pd.DataFrame([{
    "college_tier": college_tier,
    "cgpa": cgpa,
    "internship": internship,
    "num_certifications": num_certifications,
    "num_backlogs": num_backlogs,
    "num_projects": num_projects
}])

# -----------------------------------------------------
# Prediction
# -----------------------------------------------------
if st.button("🔍 Predict Placement"):
    try:
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]  # Probability of being placed

        st.divider()

        if prediction == 1:
            st.success("🎉 Congratulations! You are **likely to be placed!**")
            st.markdown(f"✅ **Confidence:** {probability * 100:.2f}%")
            st.balloons()
        else:
            st.error("😞 Unfortunately, you are **not likely to be placed.**")
            st.markdown(f"🔴 **Confidence:** {(1 - probability) * 100:.2f}%")

    except Exception as e:
        st.error(f"⚠️ Error during prediction: {e}")

# -----------------------------------------------------
# Footer
# -----------------------------------------------------
st.divider()
st.caption("Developed with ❤️ using Streamlit and Scikit-learn.")
