from typing import Annotated, List, TypedDict
from langgraph.graph.message import add_messages


class SwarmState(TypedDict):
    """Shared state persisted across nodes by the LangGraph checkpointer."""

    messages: Annotated[List, add_messages]
    topic: str
    research_notes: str
    draft: str
    feedback: str
    revision_count: int
    next_step: str
