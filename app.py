from datetime import date
from html import escape

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

from chatbot import show_chatbot
from preprocessing import KEEP_COLS, load_data

st.set_page_config(page_title="Employee Attrition Predictor", layout="wide")
show_chatbot()


@st.cache_data
def get_data():
    return load_data()


@st.cache_resource
def get_models():
    return (joblib.load("models/classifier.joblib"),
            joblib.load("models/regressor.joblib"),
            joblib.load("models/clustering.joblib"))


df = get_data()
clf, reg, clu = get_models()
NUMERIC = df[KEEP_COLS].select_dtypes(include="number").columns.tolist()
LEVELS = ["🔴 High", "🟡 Medium", "🟢 Low"]


def risk(data):
    return clf["pipeline"].predict_proba(data[KEEP_COLS])[:, 1]


def risk_level(prob):
    """Turn a risk score into High, Medium or Low."""
    if prob >= clf["threshold"]:
        return LEVELS[0]
    if prob >= clf["threshold"] / 2:
        return LEVELS[1]
    return LEVELS[2]


def read_csv(file):
    data = pd.read_csv(file)
    missing = [c for c in KEEP_COLS if c not in data.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
        st.stop()
    data[NUMERIC] = data[NUMERIC].apply(pd.to_numeric, errors="coerce")
    data = data.dropna(subset=KEEP_COLS).reset_index(drop=True)
    if data.empty:
        st.error("No complete rows found.")
        st.stop()
    return data[KEEP_COLS]


def explain(emp):
    """SHAP: how much each detail pushes the risk score up or down."""
    prep = clf["pipeline"].named_steps["prep"]
    model = clf["pipeline"].named_steps["model"]
    background = prep.transform(df[KEEP_COLS].sample(100, random_state=42))
    explainer = shap.Explainer(lambda z: model.predict_proba(z)[:, 1],
                               background, seed=42)
    values = explainer(prep.transform(emp[KEEP_COLS])).values[0]
    names = [n.split("__")[1].split("_")[0] for n in prep.get_feature_names_out()]
    effect = pd.Series(values * 100, index=names).groupby(level=0).sum()
    effect = effect.sort_values(key=abs).reset_index()
    effect.columns = ["Detail", "Effect (points)"]
    return effect


def minimum_raise(emp):
    """Smallest raise (1-50%) that brings the risk below the cut-off."""
    percents = np.arange(1, 51)
    trials = pd.concat([emp] * len(percents), ignore_index=True)
    trials["MonthlyIncome"] = emp["MonthlyIncome"].iloc[0] * (1 + percents / 100)
    stays = np.where(risk(trials) < clf["threshold"])[0]
    if len(stays) == 0:
        return None
    return percents[stays[0]], trials["MonthlyIncome"].iloc[stays[0]]


def make_report(emp, summary, reasons):
    """Build a printable HTML report for one employee."""
    def table(rows):
        cells = "".join(
            f"<tr><th>{escape(str(a))}</th><td>{escape(str(b))}</td></tr>"
            for a, b in rows)
        return f"<table>{cells}</table>"

    top = reasons.tail(5).iloc[::-1]
    why = [(name, f"{value:+.1f} points")
           for name, value in zip(top["Detail"], top["Effect (points)"])]

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Employee attrition report</title>
<style>
body {{ font-family: Arial, sans-serif; max-width: 700px; margin: 30px auto; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ccc; padding: 6px 10px; text-align: left; }}
th {{ width: 45%; background: #f3f3f3; }}
</style>
</head>
<body>
<h1>Employee Attrition Report</h1>
<p>Created on {date.today():%d %B %Y}</p>
<h2>Summary</h2>
{table(summary)}
<h2>Main reasons (positive raises risk)</h2>
{table(why)}
<h2>Employee details</h2>
{table(emp[KEEP_COLS].iloc[0].items())}
<p><i>Model estimates from fictional data, for learning only.
Not a basis for real HR decisions.</i></p>
</body>
</html>"""


def plan_budget(data, budget):
    """Pick raises giving the most risk reduction for each unit of money."""
    base = risk(data)
    options = []
    for pct in [5, 10, 15, 20, 30]:
        new = data.copy()
        new["MonthlyIncome"] = data["MonthlyIncome"] * (1 + pct / 100)
        after = risk(new)
        for i in range(len(data)):
            gain = base[i] - after[i]
            cost = new["MonthlyIncome"].iloc[i] - data["MonthlyIncome"].iloc[i]
            if gain > 0.01 and cost > 0:
                options.append((gain / cost, i, pct, cost, base[i], after[i]))

    chosen, left = {}, budget
    for _, i, pct, cost, before, after in sorted(options, reverse=True):
        if i not in chosen and cost <= left:
            left -= cost
            chosen[i] = {"Row": i + 1, "JobRole": data["JobRole"].iloc[i],
                         "Level before": risk_level(before),
                         "Level after": risk_level(after),
                         "Raise %": pct, "Extra per month": round(cost),
                         "Risk before %": round(before * 100, 1),
                         "Risk after %": round(after * 100, 1)}
    return pd.DataFrame(chosen.values())


def analyse(emp):
    prob = risk(emp)[0]
    level = risk_level(prob)
    actual = emp["MonthlyIncome"].iloc[0]
    expected = reg["pipeline"].predict(emp[reg["features"]])[0]
    group = int(clu["pipeline"].predict(emp[clu["features"]])[0])
    prediction = "Leave" if prob >= clf["threshold"] else "Stay"

    st.divider()
    message = f"{level} risk. Prediction: likely to {prediction.upper()}"
    if level == LEVELS[0]:
        st.error(message)
    elif level == LEVELS[1]:
        st.warning(message + ", but keep an eye on it")
    else:
        st.success(message)

    c1, c2, c3 = st.columns(3)
    c1.metric("Risk score", f"{prob:.1%}")
    c2.metric("Salary estimate", f"{expected:,.0f}")
    c3.metric(f"Left, in similar group {group}", f"{clu['left_rate'][group]:.0%}")
    if actual < expected - reg["mae"]:
        st.warning("Salary is well below the model's estimate.")

    raise_text = "Not needed"
    if prediction == "Leave":
        st.subheader("Minimum raise")
        found = minimum_raise(emp)
        if found:
            raise_text = f"{found[0]}% (to {found[1]:,.0f})"
            st.info(f"A {raise_text} raise changes the prediction to Stay.")
        else:
            raise_text = "No raise up to 50% changes the prediction"
            st.info(raise_text + ".")

    st.subheader("Why this prediction?")
    reasons = explain(emp)
    fig = px.bar(reasons, x="Effect (points)", y="Detail", orientation="h")
    st.plotly_chart(fig)
    st.caption("Above zero pushes the risk up, below zero pushes it down. "
               "These are model estimates, not causes.")

    summary = [("Risk level", level.split()[1]),
               ("Prediction", prediction),
               ("Risk score", f"{prob:.1%}"),
               ("Current monthly income", f"{actual:,.0f}"),
               ("Model salary estimate", f"{expected:,.0f}"),
               ("Minimum raise to stay", raise_text)]
    st.download_button("📄 Download report", make_report(emp, summary, reasons),
                       "employee_report.html", "text/html", on_click="ignore")


st.title("Employee Attrition Predictor")
page = st.sidebar.radio("Menu", ["Predict", "Upload CSV", "Budget planner",
                                 "Dashboard"])

if page == "Predict":
    with st.form("details"):
        a, b, c = st.columns(3)
        a.subheader("Job")
        b.subheader("Salary and experience")
        c.subheader("Work life")
        v = {
            "JobRole": a.selectbox("Job role", sorted(df["JobRole"].unique())),
            "JobLevel": a.selectbox("Job level", [1, 2, 3, 4, 5], index=1),
            "Age": a.number_input("Age", 18, 65, 30),
            "BusinessTravel": a.selectbox("Business travel",
                                          sorted(df["BusinessTravel"].unique())),
            "MonthlyIncome": b.number_input("Monthly income", 1000, 200000, 5000, 500),
            "TotalWorkingYears": b.number_input("Total working years", 0, 45, 6),
            "YearsAtCompany": b.number_input("Years at company", 0, 45, 3),
            "YearsSinceLastPromotion": b.number_input("Years since promotion", 0, 45, 1),
            "OverTime": c.selectbox("Overtime", ["No", "Yes"]),
            "JobSatisfaction": c.selectbox("Job satisfaction (1-4)", [1, 2, 3, 4], 2),
            "WorkLifeBalance": c.selectbox("Work-life balance (1-4)", [1, 2, 3, 4], 2),
            "StockOptionLevel": c.selectbox("Stock option level", [0, 1, 2, 3], 1),
        }
        clicked = st.form_submit_button("Predict", type="primary")
    if clicked:
        if not (v["YearsSinceLastPromotion"] <= v["YearsAtCompany"]
                <= v["TotalWorkingYears"]):
            st.error("Check the years: they don't add up.")
        else:
            analyse(pd.DataFrame([v]))

elif page == "Upload CSV":
    st.download_button("Download sample CSV",
                       df[KEEP_COLS].head(10).to_csv(index=False),
                       "sample_employees.csv", "text/csv")
    file = st.file_uploader("Upload employee CSV", type="csv")
    if file is None:
        st.stop()
    data = read_csv(file)
    probs = risk(data)
    report = data.copy()
    report.insert(0, "Row", report.index + 1)
    report.insert(1, "RiskLevel", [risk_level(p) for p in probs])
    report.insert(2, "RiskPercent", (probs * 100).round(1))
    report.insert(3, "Prediction",
                  ["Leave" if p >= clf["threshold"] else "Stay" for p in probs])

    for box, level in zip(st.columns(3), LEVELS):
        box.metric(f"{level} risk", int((report["RiskLevel"] == level).sum()))

    chosen = st.multiselect("Show risk levels", LEVELS, default=LEVELS)
    shown = report[report["RiskLevel"].isin(chosen)]
    st.dataframe(shown.sort_values("RiskPercent", ascending=False), hide_index=True)
    st.download_button("Download all results", report.to_csv(index=False),
                       "predictions.csv", "text/csv")
    row = st.selectbox("Analyse one employee (row number)", report["Row"])
    analyse(data.iloc[[row - 1]])

elif page == "Budget planner":
    file = st.file_uploader("Upload employee CSV (optional)", type="csv")
    if file:
        data = read_csv(file)
    else:
        data = df[df["Attrition"] == 0][KEEP_COLS].reset_index(drop=True)
        st.caption("Using current employees from the dataset.")
    budget = st.number_input("Extra salary budget per month", 0, 1000000, 10000, 1000)
    plan = plan_budget(data, budget)
    if plan.empty:
        st.info("No raise within this budget lowers risk meaningfully.")
    else:
        drop = (plan["Risk before %"] - plan["Risk after %"]).sum() / 100
        c1, c2, c3 = st.columns(3)
        c1.metric("Employees given a raise", len(plan))
        c2.metric("Budget used", f"{plan['Extra per month'].sum():,.0f}")
        c3.metric("Drop in summed risk scores", f"{drop:.1f}")
        st.dataframe(plan, hide_index=True)
        st.download_button("Download plan", plan.to_csv(index=False),
                           "retention_plan.csv", "text/csv")
    st.caption("A simple greedy estimate, not a guaranteed best plan.")

else:
    c1, c2 = st.columns(2)
    c1.metric("Employees", len(df))
    c2.metric("Attrition rate", f"{df['Attrition'].mean():.1%}")
    for col in ["JobRole", "OverTime"]:
        rate = df.groupby(col, as_index=False)["Attrition"].mean()
        fig = px.bar(rate, x=col, y="Attrition", title=f"Attrition by {col}")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig)