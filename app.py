import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Early Warning System", page_icon="🎓", layout="wide")

# ---------------------------------------------------------------
# Load the trained pipeline and the default values for hidden fields
# ---------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("dropout_pipeline.joblib")

@st.cache_data
def load_defaults():
    df = pd.read_csv("data/data.csv", sep=";")
    df.columns = df.columns.str.strip()
    X = df.drop(columns=["Target"])
    # Columns that are not in the form get a typical value:
    # the most common value for categories, the median for numbers
    defaults = {}
    for col in X.columns:
        if X[col].nunique() <= 60:
            defaults[col] = X[col].mode()[0]
        else:
            defaults[col] = X[col].median()
    return list(X.columns), defaults

model = load_model()
columns, defaults = load_defaults()

# ---------------------------------------------------------------
# Page header
# ---------------------------------------------------------------
st.title("🎓 Student Early Warning System")
st.caption(
    "Estimates dropout risk after the second semester so advisors can offer "
    "support in time. The model only flags students; a human advisor makes the final decision."
)

left, right = st.columns(2)

# ---------------------------------------------------------------
# Left column: student details form
# ---------------------------------------------------------------
with left:
    st.subheader("Student details")
    c1, c2 = st.columns(2)
    with c1:
        s1_enrolled = st.number_input("Units enrolled, semester 1", 0, 30, 6)
        s1_approved = st.number_input("Units approved, semester 1", 0, 30, 5)
        s1_grade = st.number_input("Average grade, semester 1 (0-20)", 0.0, 20.0, 12.0, step=0.5)
        s2_enrolled = st.number_input("Units enrolled, semester 2", 0, 30, 6)
        s2_approved = st.number_input("Units approved, semester 2", 0, 30, 5)
        s2_grade = st.number_input("Average grade, semester 2 (0-20)", 0.0, 20.0, 12.0, step=0.5)
    with c2:
        admission = st.number_input("Admission grade (0-200)", 0.0, 200.0, 127.0, step=1.0)
        age = st.number_input("Age at enrollment", 16, 70, 20)
        fees = st.selectbox("Tuition fees up to date?", ["Yes", "No"])
        debtor = st.selectbox("Has unpaid debt?", ["No", "Yes"])
        scholarship = st.selectbox("Scholarship holder?", ["No", "Yes"])

    threshold = st.slider(
        "Risk threshold (flag as high risk above this dropout probability)",
        0.20, 0.80, 0.50, 0.05,
    )
    predict = st.button("Check risk", type="primary")

# ---------------------------------------------------------------
# Right column: prediction
# ---------------------------------------------------------------
with right:
    st.subheader("Prediction")
    if predict:
        row = dict(defaults)
        row.update({
            "Curricular units 1st sem (enrolled)": s1_enrolled,
            "Curricular units 1st sem (approved)": s1_approved,
            "Curricular units 1st sem (grade)": s1_grade,
            "Curricular units 2nd sem (enrolled)": s2_enrolled,
            "Curricular units 2nd sem (approved)": s2_approved,
            "Curricular units 2nd sem (grade)": s2_grade,
            "Admission grade": admission,
            "Age at enrollment": age,
            "Tuition fees up to date": 1 if fees == "Yes" else 0,
            "Debtor": 1 if debtor == "Yes" else 0,
            "Scholarship holder": 1 if scholarship == "Yes" else 0,
        })
        X_new = pd.DataFrame([row], columns=columns)

        probs = dict(zip(model.classes_, model.predict_proba(X_new)[0]))
        p_drop = probs["Dropout"]

        if p_drop >= threshold:
            st.error(f"High dropout risk: {p_drop:.0%}")
        elif p_drop >= threshold / 2:
            st.warning(f"Medium dropout risk: {p_drop:.0%}")
        else:
            st.success(f"Low dropout risk: {p_drop:.0%}")

        for label in ["Dropout", "Enrolled", "Graduate"]:
            st.write(f"{label}: {probs[label]:.0%}")
            st.progress(float(probs[label]))

        # -----------------------------------------------------------
        # Why this result: what-if test. Improve one factor at a time and
        # see how much the model's dropout probability falls.
        # -----------------------------------------------------------
        scenarios = [
            ("Passing all semester 2 units", "Tutoring or extra help in semester 2 subjects",
             {"Curricular units 2nd sem (approved)": s2_enrolled}),
            ("Passing all semester 1 units", "Academic advising to recover failed subjects",
             {"Curricular units 1st sem (approved)": s1_enrolled}),
            ("Paying tuition fees on time", "Offer a fee instalment plan or financial aid",
             {"Tuition fees up to date": 1}),
            ("Clearing the unpaid debt", "Financial counselling for the student",
             {"Debtor": 0}),
            ("Getting a scholarship", "Check scholarship eligibility",
             {"Scholarship holder": 1}),
            ("Raising the semester 2 grade to 14", "Study support and mentoring",
             {"Curricular units 2nd sem (grade)": max(s2_grade, 14.0)}),
        ]

        results = []
        for title, action, change in scenarios:
            changed_row = dict(row)
            changed_row.update(change)
            if changed_row == row:
                continue  # this factor is already at its best value
            X_alt = pd.DataFrame([changed_row], columns=columns)
            p_new = dict(zip(model.classes_, model.predict_proba(X_alt)[0]))["Dropout"]
            if p_drop - p_new >= 0.01:
                results.append((p_drop - p_new, title, action, p_new))
        results.sort(reverse=True)

        st.subheader("Why this result")
        if results:
            st.write("What would lower this student's dropout risk the most:")
            for gain, title, action, p_new in results[:3]:
                st.write(
                    f"- **{title}**: {p_drop:.0%} to {p_new:.0%} "
                    f"({gain * 100:.0f} points lower). Suggested support: {action}."
                )
        else:
            st.write("No single change lowers the risk noticeably for this student.")
        st.caption(
            "These are what-if estimates from the model, not guarantees. "
            "The final decision stays with the advisor."
        )
    else:
        st.info("Fill in the student details and press 'Check risk'.")
        
# ---------------------------------------------------------------
# Model performance (read from metrics.json, created by train.py)
# ---------------------------------------------------------------
@st.cache_data
def load_metrics():
    with open("metrics.json") as f:
        return json.load(f)

m = load_metrics()

st.divider()
st.header("Model performance (held-out test set)")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Test accuracy", f"{m['accuracy']:.0%}")
k2.metric("Macro F1", f"{m['macro_f1']:.2f}")
k3.metric("Dropout recall", f"{m['dropout_recall']:.0%}")
k4.metric("Test set size", m["test_size"])

p1, p2 = st.columns(2)
with p1:
    st.subheader("Most important features")
    top = pd.Series(m["top_features"]).sort_values()
    st.bar_chart(top, horizontal=True)
with p2:
    st.subheader("Confusion matrix")
    cm = pd.DataFrame(
        m["confusion_matrix"],
        index=[f"Actual {l}" for l in m["labels"]],
        columns=[f"Predicted {l}" for l in m["labels"]],
    )
    st.dataframe(cm)
    st.caption("Rows are the actual outcomes, columns are the model's predictions.")

# ---------------------------------------------------------------
# Business impact estimate (based on the user's own assumptions)
# ---------------------------------------------------------------
st.divider()
st.header("Business impact estimate")
st.caption("This uses your own assumptions, not real institution data.")

b1, b2, b3 = st.columns(3)
flagged = b1.number_input("Students flagged as high risk per year", 0, 10000, 120, step=10)
retention = b2.slider("Share retained with support (%)", 0, 100, 30)
fee = b3.number_input("Yearly fee per student (Rs)", 0, 5_000_000, 400_000, step=50_000)

saved = flagged * retention / 100 * fee
st.metric("Estimated revenue saved per year", f"Rs {saved:,.0f}")