import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

class DisplayResultStreamlit:
    def __init__(self, usecase, graph, user_message):
        self.usecase = usecase
        self.graph = graph
        self.user_message = user_message

    def display_result_on_ui(self):
        if self.usecase == "AI News":
            frequency = self.user_message.lower()
            with st.spinner("Fetching and summarizing news..."):
                result = self.graph.invoke({
                    "messages": [],
                    "frequency": frequency,
                })
            st.markdown(f"# {frequency.capitalize()} AI News Summary")
            # Display this execution's state, not a potentially stale shared file.
            st.markdown(result["summary"])
            if result.get("save_error"):
                st.warning(result["save_error"])
            return result

        with st.chat_message("user"):
            st.write(self.user_message)
        with st.spinner("Generating response..."):
            result = self.graph.invoke(
                {"messages": [HumanMessage(content=self.user_message)]},
                config={"recursion_limit": 8},
            )
        for message in result["messages"]:
            if isinstance(message, ToolMessage):
                with st.expander("Web search results"):
                    st.write(message.content)
            elif isinstance(message, AIMessage) and message.content:
                with st.chat_message("assistant"):
                    st.write(message.content)
        return result
