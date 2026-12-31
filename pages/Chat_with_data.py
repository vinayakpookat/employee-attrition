import joblib
import streamlit as st
from google import genai
from google.genai import types

from preprocessing import KEEP_COLS, load_data

st.title("💬 Chat with your HR data")

MODEL = "gemini-3.8-flash"
GROUPS = ["JobRole", "OverTime", "BusinessTravel", "JobLevel"]
METRICS = ["employees", "high_risk_employees", "average_risk_percent",
           "average_income", "attrition_rate_percent"]

TOOL = types.Tool(function_declarations=[types.FunctionDeclaration(
    name="query_employees",
    description="Summarise employee data by group.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "group_by": {"type": "string", "enum": GROUPS},
            "metric": {"type": "string", "enum": METRICS},
            "overtime": {"type": "string", "enum": ["Yes", "No"],
                         "description": "Optional overtime filter"},
        },
        "required": ["group_by", "metric"],
    },
)])


@st.cache_data
def get_data():
    clf = joblib.load("models/classifier.joblib")
    df = load_data()
    df["risk"] = clf["pipeline"].predict_proba(df[KEEP_COLS])[:, 1]
    df["high"] = df["risk"] >= clf["threshold"]
    return df


def run_query(group_by, metric, overtime=None):
    df = get_data()
    # Past attrition uses everyone; other metrics use current employees
    if metric != "attrition_rate_percent":
        df = df[df["Attrition"] == 0]
    if overtime:
        df = df[df["OverTime"] == overtime]
    g = df.groupby(group_by)
    results = {
        "employees": g.size(),
        "high_risk_employees": g["high"].sum(),
        "average_risk_percent": g["risk"].mean() * 100,
        "average_income": g["MonthlyIncome"].mean(),
        "attrition_rate_percent": g["Attrition"].mean() * 100,
    }
    return results[metric].round(1).sort_values(ascending=False).rename(metric)


question = st.text_input(
    "Ask a question", placeholder="Which job role has the most high-risk employees?")

if st.button("Ask") and question:
    try:
        client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
        reply = client.models.generate_content(
            model=MODEL,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction="Use the tool to answer questions about the "
                "HR data. If the tool cannot answer, say so and do not guess.",
                tools=[TOOL],
            ),
        )
        if reply.function_calls:
            args = dict(reply.function_calls[0].args)
            result = run_query(**args)
            title = f"**{args['metric']}** by **{args['group_by']}**"
            if args.get("overtime"):
                title += f", overtime: {args['overtime']}"
            st.write(title)
            st.dataframe(result)
            st.bar_chart(result)
        else:
            st.info(reply.text or "I couldn't answer that. Try rephrasing.")
    except Exception as e:
        st.error(f"Could not get an answer: {e}")