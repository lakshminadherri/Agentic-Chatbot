from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from src.langgraphagenticai.ui.streamlitui.loadui import LoadStreamlitUI
from src.langgraphagenticai.LLMS.groqllm import GroqLLM
from src.langgraphagenticai.graph.graph_builder import GraphBuilder
from src.langgraphagenticai.ui.streamlitui.display_result import DisplayResultStreamlit

def load_langgraph_agenticai_app():
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    controls = LoadStreamlitUI().load_streamlit_ui()
    usecase = controls["selected_usecase"]
    if usecase == "AI News":
        message = st.session_state.timeframe if st.session_state.IsFetchButtonClicked else None
        if not message:
            st.info("Choose a time frame and select Fetch Latest AI News.")
            return
    else:
        message = st.chat_input("Enter your message:")
    if not message:
        return

    if not controls.get("GROQ_API_KEY"):
        st.error("Groq API key is required.")
        return
    if usecase in ("AI News", "Chatbot With Web") and not controls.get("TAVILY_API_KEY"):
        st.error("Tavily API key is required for this use case.")
        return
    try:
        model = GroqLLM(controls).get_llm_model()
        graph = GraphBuilder(model, controls.get("TAVILY_API_KEY")).setup_graph(usecase)
    except Exception as exc:
        st.error(f"Model or graph initialization failed ({type(exc).__name__}). Check your configuration.")
        return
    try:
        DisplayResultStreamlit(usecase, graph, message).display_result_on_ui()
    except Exception as exc:
        if getattr(exc, "status_code", None) == 429 or type(exc).__name__ == "RateLimitError":
            st.error("Provider rate limit reached. Wait for your token allowance to reset, lower GROQ_MAX_TOKENS, or choose another available model.")
        elif getattr(exc, "status_code", None) in (401, 403):
            st.error("Provider authentication failed. Verify the selected API key and model access.")
        elif type(exc).__name__ == "GraphRecursionError":
            st.error("The web-chat graph reached its tool-call limit. Try a more specific question.")
        else:
            st.error(f"Graph execution failed ({type(exc).__name__}). Verify provider access and try again.")
