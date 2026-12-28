from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import tools_condition
from src.langgraphagenticai.state.state import State
from src.langgraphagenticai.nodes.basic_chatbot_node import BasicChatbotNode
from src.langgraphagenticai.tools.search_tool import get_tools, create_tool_node
from src.langgraphagenticai.nodes.chatbot_with_Tool_node import ChatbotWithToolNode
from src.langgraphagenticai.nodes.ai_news_node import AINewsNode

class GraphBuilder:
    def __init__(self, model, tavily_api_key=None):
        self.llm = model
        self.tavily_api_key = tavily_api_key
        self.graph_builder = StateGraph(State)

    def basic_chatbot_build_graph(self):
        self.graph_builder.add_node("chatbot", BasicChatbotNode(self.llm).process)
        self.graph_builder.add_edge(START, "chatbot")
        self.graph_builder.add_edge("chatbot", END)

    def chatbot_with_tools_build_graph(self):
        tools = get_tools(self.tavily_api_key)
        self.graph_builder.add_node("chatbot", ChatbotWithToolNode(self.llm).create_chatbot(tools))
        self.graph_builder.add_node("tools", create_tool_node(tools))
        self.graph_builder.add_edge(START, "chatbot")
        self.graph_builder.add_conditional_edges("chatbot", tools_condition)
        self.graph_builder.add_edge("tools", "chatbot")

    def ai_news_builder_graph(self):
        node = AINewsNode(self.llm, self.tavily_api_key)
        self.graph_builder.add_node("fetch_news", node.fetch_news)
        self.graph_builder.add_node("summarize_news", node.summarize_news)
        self.graph_builder.add_node("save_result", node.save_result)
        self.graph_builder.add_edge(START, "fetch_news")
        self.graph_builder.add_edge("fetch_news", "summarize_news")
        self.graph_builder.add_edge("summarize_news", "save_result")
        self.graph_builder.add_edge("save_result", END)

    def setup_graph(self, usecase):
        # Support repeat compilation with one builder instance.
        self.graph_builder = StateGraph(State)
        handlers = {
            "Basic Chatbot": self.basic_chatbot_build_graph,
            "Chatbot With Web": self.chatbot_with_tools_build_graph,
            "AI News": self.ai_news_builder_graph,
        }
        if usecase not in handlers:
            raise ValueError("Unknown use case.")
        handlers[usecase]()
        return self.graph_builder.compile()
