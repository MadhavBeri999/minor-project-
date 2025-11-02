import streamlit as st
import pandas as pd
import joblib

# -----------------------------------------------------
# Load trained pipeline (.pkl)
# -----------------------------------------------------
model_path = "best_placement_model.pkl"  # change if path different
model = joblib.load(model_path)

st.set_page_config(page_title="Placement Prediction App", page_icon="🎓", layout="centered")

# -----------------------------------------------------
# App Header
# -----------------------------------------------------
st.title("🎓 Placement Prediction System")
st.markdown("Predict whether a student will get placed based on academic and activity details.")

st.divider()

# -----------------------------------------------------
# Input Section
# -----------------------------------------------------
st.subheader("🧾 Enter your details:")

college_tier = st.selectbox("College Tier", ["tier1", "tier2", "tier3"])
cgpa = st.number_input("CGPA (0 - 10 scale)", min_value=0.0, max_value=10.0, step=0.1)
internship = st.selectbox("Completed Internship?", ["Yes", "No"])
num_certifications = st.number_input("Number of Certifications", min_value=0, max_value=20, step=1)
num_backlogs = st.number_input("Number of Backlogs", min_value=0, max_value=10, step=1)
num_projects = st.number_input("Number of Projects", min_value=0, max_value=20, step=1)

# Collect inputs into dataframe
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
        pred = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1]

        st.divider()

        if pred == 1:
            st.success(f"🎉 Congratulations! You are **likely to be placed!**")
            st.markdown(f"✅ **Confidence:** {prob*100:.2f}%")
            st.balloons()
        else:
            st.error("😞 Unfortunately, you are **not likely to be placed.**")
            st.markdown(f"🔴 **Confidence:** {(1 - prob)*100:.2f}%")

    except Exception as e:
        st.error(f"⚠️ An error occurred during prediction: {e}")

# -----------------------------------------------------
# Footer
# -----------------------------------------------------
st.divider()
st.caption("Developed with ❤️ using Streamlit and Scikit-learn.")
