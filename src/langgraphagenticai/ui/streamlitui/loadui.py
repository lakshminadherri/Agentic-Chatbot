import os
import streamlit as st
from src.langgraphagenticai.ui.uiconfigfile import Config

class LoadStreamlitUI:
    def __init__(self):
        self.config = Config()

    def load_streamlit_ui(self):
        st.set_page_config(page_title=self.config.get_page_title(), layout="wide")
        st.header("🤖 " + self.config.get_page_title())
        controls = {}
        st.session_state.IsFetchButtonClicked = False
        st.session_state.timeframe = ""
        with st.sidebar:
            controls["selected_llm"] = st.selectbox("Select LLM", self.config.get_llm_options())
            controls["selected_groq_model"] = st.selectbox("Select Model", self.config.get_groq_model_options())
            controls["GROQ_API_KEY"] = st.text_input("Groq API key", type="password") or os.getenv("GROQ_API_KEY", "")
            if not controls["GROQ_API_KEY"]:
                st.warning("Enter your Groq API key or configure it in .env.")
            if controls["selected_groq_model"] == "qwen/qwen3.8-27b":
                st.caption("Preview model: capped at 512 output tokens per request.")
            controls["selected_usecase"] = st.selectbox("Select Usecases", self.config.get_usecase_options())
            if controls["selected_usecase"] in ("Chatbot With Web", "AI News"):
                controls["TAVILY_API_KEY"] = st.text_input("Tavily API key", type="password") or os.getenv("TAVILY_API_KEY", "")
                if not controls["TAVILY_API_KEY"]:
                    st.warning("Enter your Tavily API key or configure it in .env.")
            if controls["selected_usecase"] == "AI News":
                st.subheader("AI News Explorer")
                timeframe = st.selectbox("Select Time Frame", ["Daily", "Weekly", "Monthly"])
                if st.button("Fetch Latest AI News", use_container_width=True):
                    st.session_state.IsFetchButtonClicked = True
                    st.session_state.timeframe = timeframe
        return controls
