import streamlit as st
import random
import csv
from pathlib import Path

st.set_page_config(
    page_title="Smart Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

FEATURES = ["Attendance", "Study_Hours", "Previous_Marks", "Assignment_Marks"]
DATA_FILE = Path("student_dataset.csv")


def create_dataset(count=150):
    rng = random.Random(42)
    rows = []
    for student_id in range(1, count + 1):
        attendance = rng.randint(45, 100)
        study_hours = round(rng.uniform(0.5, 8.0), 1)
        previous = rng.randint(30, 95)
        assignment = rng.randint(35, 100)
        noise = rng.uniform(-5, 5)
        final = (0.25 * attendance + 2.4 * study_hours
                 + 0.30 * previous + 0.20 * assignment - 8 + noise)
        rows.append({
            "Student_ID": student_id,
            "Attendance": attendance,
            "Study_Hours": study_hours,
            "Previous_Marks": previous,
            "Assignment_Marks": assignment,
            "Final_Marks": round(max(0, min(100, final)), 1)
        })
    return rows


def inverse_matrix(matrix):
    n = len(matrix)
    a = [[float(v) for v in matrix[i]] +
         [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            raise ValueError("Could not train the model.")
        a[col], a[pivot] = a[pivot], a[col]
        divisor = a[col][col]
        a[col] = [v / divisor for v in a[col]]
        for row in range(n):
            if row != col:
                factor = a[row][col]
                a[row] = [a[row][j] - factor * a[col][j]
                          for j in range(2 * n)]
    return [row[n:] for row in a]


def train_model(rows):
    n = len(FEATURES) + 1
    xtx = [[0.0] * n for _ in range(n)]
    xty = [0.0] * n
    for row in rows:
        x = [1.0] + [float(row[k]) for k in FEATURES]
        y = float(row["Final_Marks"])
        for i in range(n):
            xty[i] += x[i] * y
            for j in range(n):
                xtx[i][j] += x[i] * x[j]
    for i in range(1, n):
        xtx[i][i] += 0.0001
    inv = inverse_matrix(xtx)
    return [sum(inv[i][j] * xty[j] for j in range(n)) for i in range(n)]


def predict(student, model):
    x = [1.0] + [float(student[k]) for k in FEATURES]
    return max(0.0, min(100.0, sum(a * b for a, b in zip(x, model))))


def category(mark):
    if mark >= 75:
        return "Excellent"
    if mark >= 60:
        return "Good"
    if mark >= 40:
        return "Average"
    return "Needs Improvement"


rows = create_dataset()
model = train_model(rows)

st.title("🎓 Smart Student Performance Prediction")
st.subheader("Machine Learning Mini Project")
st.write(
    "Enter student information below to estimate final marks using "
    "a Multiple Linear Regression demonstration model."
)

st.info("This demo uses 150 generated sample student records. "
        "It is for learning and demonstration, not real academic decisions.")

with st.form("prediction_form"):
    st.header("Student Details")
    attendance = st.slider("Attendance (%)", 0, 100, 90)
    study_hours = st.slider("Study hours per day", 0.0, 24.0, 6.0, 0.5)
    previous_marks = st.number_input(
        "Previous examination marks (out of 100)",
        min_value=0.0, max_value=100.0, value=80.0, step=1.0
    )
    assignment_marks = st.number_input(
        "Assignment marks (out of 100)",
        min_value=0.0, max_value=100.0, value=85.0, step=1.0
    )
    submitted = st.form_submit_button("Predict Student Performance")

if submitted:
    student = {
        "Attendance": attendance,
        "Study_Hours": study_hours,
        "Previous_Marks": previous_marks,
        "Assignment_Marks": assignment_marks
    }
    predicted = predict(student, model)
    level = category(predicted)

    st.divider()
    st.header("Prediction Result")
    st.metric("Estimated Final Marks", f"{predicted:.1f} / 100")
    st.success(f"Performance Category: {level}")

    if level == "Needs Improvement":
        st.warning("Consider additional study support and practice.")
    elif level == "Average":
        st.info("More practice and regular revision may help.")
    elif level == "Good":
        st.info("Good progress. Continue the study routine.")
    else:
        st.success("Excellent estimated performance!")

st.divider()
with st.expander("About this project"):
    st.write("**Algorithm:** Multiple Linear Regression")
    st.write("**Input features:** Attendance, study hours, previous marks "
             "and assignment marks.")
    st.write("**Sample dataset:** 150 generated student records.")
    st.write("**Method:** The sample records are used to fit a regression "
             "model. This web page estimates marks for the entered values.")
    st.write("**Limitation:** The generated data follows an illustrative "
             "formula and does not establish real-world prediction accuracy.")

with st.expander("View sample dataset"):
    st.dataframe(rows[:20], use_container_width=True)
    csv_text = "Student_ID,Attendance,Study_Hours,Previous_Marks,Assignment_Marks,Final_Marks\n"
    for r in rows:
        csv_text += ",".join(str(r[k]) for k in
            ["Student_ID"] + FEATURES + ["Final_Marks"]) + "\n"
    st.download_button(
        "Download sample dataset (CSV)",
        data=csv_text,
        file_name="student_dataset.csv",
        mime="text/csv"
    )

st.caption("Educational mini-project demonstration • Python + Streamlit")
