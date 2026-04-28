from flask import Flask, render_template, request, send_file, flash, redirect, url_for
import pandas as pd
import plotly.express as px
import pickle
import os

app = Flask(__name__)
app.secret_key = "supersecretkey"

CSV_FILE = "new_employees.csv"

# ================= LOAD CONFIG =================
columns = pickle.load(open("columns.pkl", "rb"))
required_cols = list(columns) + ["Attrition", "RiskLevel"]

# Create CSV if not exists
if not os.path.exists(CSV_FILE):
    pd.DataFrame(columns=required_cols).to_csv(CSV_FILE, index=False)

# Load model
try:
    attrition_model = pickle.load(open("attrition_pipeline.pkl", "rb"))
except Exception as e:
    print("Model Load Error:", e)
    attrition_model = None


# ================= HOME =================
@app.route("/")
def home():
    return render_template("home.html")


# ================= FORM =================
@app.route("/form", methods=["GET", "POST"])
def form():
    prediction = None
    risk_value = None

    if request.method == "POST":
        try:
            df = pd.read_csv(CSV_FILE)

            # Ensure columns exist
            for col in required_cols:
                if col not in df.columns:
                    df[col] = ""

            # Collect form data
            new_entry = {}
            for col in columns:
                value = request.form.get(col)
                new_entry[col] = value if value else 0

            input_df = pd.DataFrame([new_entry])

            # Convert numeric
            numeric_cols = [
                "Age", "MonthlyIncome", "DistanceFromHome",
                "PercentSalaryHike", "TotalExperience",
                "JobSatisfaction", "PerformanceRating"
            ]

            for col in numeric_cols:
                if col in input_df.columns:
                    input_df[col] = pd.to_numeric(input_df[col], errors="coerce")

            input_df.fillna(0, inplace=True)

            # Prediction
            if attrition_model:
                risk_score = attrition_model.predict_proba(input_df)[0][1]
                risk_value = round(risk_score * 100, 2)

                if risk_score > 0.7:
                    prediction = "High Risk"
                    attrition = "Yes"
                elif risk_score > 0.4:
                    prediction = "Medium Risk"
                    attrition = "Yes"
                else:
                    prediction = "Low Risk"
                    attrition = "No"
            else:
                prediction = "Low Risk"
                attrition = "No"

            # Save data
            new_entry["Attrition"] = attrition
            new_entry["RiskLevel"] = prediction

            df = pd.concat([df, pd.DataFrame([new_entry])], ignore_index=True)
            df.to_csv(CSV_FILE, index=False)

            flash("✅ Employee added successfully!", "success")

        except Exception as e:
            print("ERROR:", e)
            flash(f"❌ Error: {str(e)}", "danger")

    return render_template("form.html", prediction=prediction, risk_value=risk_value)


# ================= DASHBOARD =================
@app.route("/dashboard")
def dashboard():
    df = pd.read_csv(CSV_FILE)

    if df.empty:
        return render_template("dashboard.html",
                               total_emp=0, high_risk=0,
                               medium_risk=0, low_risk=0)

    # Clean values
    df["RiskLevel"] = df["RiskLevel"].astype(str).str.strip().str.title()

    # Charts
    attrition_fig = px.pie(df, names="Attrition", title="Attrition Overview")

    income_fig = px.bar(
        df.groupby("Department")["MonthlyIncome"].mean().reset_index(),
        x="Department", y="MonthlyIncome",
        title="Average Income by Department"
    )

    satisfaction_fig = px.histogram(
        df, x="JobSatisfaction", color="Attrition",
        title="Job Satisfaction vs Attrition"
    )

    # KPI Counts
    risk_counts = df["RiskLevel"].value_counts()

    return render_template(
        "dashboard.html",
        attrition_html=attrition_fig.to_html(full_html=False),
        income_html=income_fig.to_html(full_html=False),
        satisfaction_html=satisfaction_fig.to_html(full_html=False),

        total_emp=len(df),
        high_risk=int(risk_counts.get("High Risk", 0)),
        medium_risk=int(risk_counts.get("Medium Risk", 0)),
        low_risk=int(risk_counts.get("Low Risk", 0))
    )


# ================= EMPLOYEE TABLE PAGE =================
@app.route("/employees", methods=["GET", "POST"])
def employees():
    df = pd.read_csv(CSV_FILE)

    if request.method == "POST":
        try:
            index = int(request.form["delete"])
            df = df.drop(index).reset_index(drop=True)
            df.to_csv(CSV_FILE, index=False)
            flash("🗑️ Row deleted successfully!", "success")
        except:
            flash("⚠️ Invalid index!", "danger")

        return redirect(url_for("employees"))

    table_html = df.to_html(classes="table table-bordered table-striped", index=True)

    return render_template("employees.html", table=table_html)


# ================= DOWNLOAD =================
@app.route("/download")
def download():
    return send_file(CSV_FILE, as_attachment=True,
                     download_name="Employee_Data.csv")


# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)