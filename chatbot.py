import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"

ABOUT_APP = """You are a helper inside an Employee Attrition Predictor app.
Pages: Predict (one employee), Upload CSV (many employees), Budget planner
(suggests raises), Dashboard (charts) and Chat with data (data questions).
Risk levels are High, Medium and Low. The data is a fictional IBM dataset.
Keep answers short and simple. You cannot see the data or predictions here,
so never make up numbers. Send data questions to the Chat with data page."""

CORNER_STYLE = """
<style>
.st-key-chatbot {
    position: fixed;
    right: 24px;
    bottom: 24px;
    width: auto !important;
    z-index: 1000;
}
</style>
"""


def stream_gemini(history):
    """Yield the answer piece by piece as Gemini writes it."""
    client = genai.Client(
        api_key=st.secrets["GEMINI_API_KEY"],
        http_options=types.HttpOptions(timeout=30_000),  # milliseconds
    )
    contents = [
        types.Content(role=m["role"], parts=[types.Part(text=m["text"])])
        for m in history
    ]
    for chunk in client.models.generate_content_stream(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=ABOUT_APP),
    ):
        if chunk.text:
            yield chunk.text


@st.fragment  # chatting reruns only the chatbot, so your prediction stays
def show_chatbot():
    st.markdown(CORNER_STYLE, unsafe_allow_html=True)
    history = st.session_state.setdefault("chat", [])

    with st.container(key="chatbot"):
        with st.popover("💬 Chat"):
            messages = st.container(height=300, width=320)
            question = st.chat_input("Ask about this app")

            for m in history:
                role = "user" if m["role"] == "user" else "assistant"
                messages.chat_message(role).write(m["text"])

            if question:
                messages.chat_message("user").write(question)
                asked = history[-10:] + [{"role": "user", "text": question}]
                try:
                    with messages.chat_message("assistant"):
                        answer = st.write_stream(stream_gemini(asked))
                    if answer:
                        history.append({"role": "user", "text": question})
                        history.append({"role": "model", "text": answer})
                    else:
                        messages.warning("No answer. Try asking another way.")
                except Exception as e:
                    messages.error(f"Could not get an answer: {e}")