from typing import Annotated
from typing_extensions import TypedDict, NotRequired
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    frequency: NotRequired[str]
    news_data: NotRequired[list[dict]]
    summary: NotRequired[str]
    filename: NotRequired[str]
    save_error: NotRequired[str]
