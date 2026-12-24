from pathlib import Path
import sys

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from nodes import researcher_node, supervisor_node, writer_node
from state import SwarmState

BASE_DIR = Path(__file__).resolve().parent


def build_graph():
    """Construct and compile the Specialist Swarm LangGraph with MemorySaver checkpointer."""
    workflow = StateGraph(SwarmState)

    # 1. Nodes: Supervisor/Router + 2 Specialist Agents (Researcher, Writer)
    workflow.add_node("Supervisor", supervisor_node)
    workflow.add_node("Researcher", researcher_node)
    workflow.add_node("Writer", writer_node)

    # 2. Entry and return edges
    workflow.add_edge(START, "Supervisor")
    workflow.add_edge("Researcher", "Supervisor")
    workflow.add_edge("Writer", "Supervisor")

    # 3. Conditional edge creating the routing decision & revision loop
    workflow.add_conditional_edges(
        "Supervisor",
        lambda state: state["next_step"],
        {
            "Researcher": "Researcher",
            "Writer": "Writer",
            "FINISH": END,
        },
    )

    # 4. Persistence via Checkpointer
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


def export_architecture_diagram(graph) -> None:
    """Save the graph architecture as both Mermaid (.mmd) and PNG (.png)."""
    drawable = graph.get_graph()
    mermaid_src = drawable.draw_mermaid()
    (BASE_DIR / "architecture.mmd").write_text(mermaid_src, encoding="utf-8")

    try:
        png_bytes = drawable.draw_mermaid_png()
        (BASE_DIR / "architecture.png").write_bytes(png_bytes)
        print(f"[Diagram] Saved Mermaid and PNG to {BASE_DIR}")
    except Exception as exc:
        print(f"[Diagram] Saved Mermaid (.mmd); PNG rendering skipped ({exc})")


def run_swarm(topic: str, thread_id: str = "swarm_run_001") -> str:
    """Execute the swarm, stream collaboration logs, and verify checkpointer memory."""
    graph = build_graph()
    export_architecture_diagram(graph)

    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "messages": [HumanMessage(content=topic)],
        "topic": topic,
        "research_notes": "",
        "draft": "",
        "feedback": "",
        "revision_count": 0,
        "next_step": "",
    }

    log_lines = [
        "=" * 70,
        "SPECIALIST SWARM EXECUTION LOG (LangGraph + Ollama gemma3:4b)",
        "=" * 70,
        f"Thread ID : {thread_id}",
        f"Topic     : {topic}",
        "=" * 70,
    ]

    step_num = 0
    for update in graph.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, node_output in update.items():
            step_num += 1
            last_msg = node_output["messages"][-1]
            extra = ""
            if node_name == "Supervisor":
                extra = f" | next_step -> {node_output.get('next_step')}"
            elif node_name == "Writer":
                extra = f" | revision -> #{node_output.get('revision_count')}"

            header = f"\n[Step {step_num}] {node_name}{extra}"
            body = last_msg.content
            print(header)
            print("-" * 70)
            print(body)
            log_lines.extend([header, "-" * 70, body])

    # Verify Checkpointer persistence by reading saved state & history
    final_snapshot = graph.get_state(config)
    history = list(graph.get_state_history(config))
    persistence_summary = (
        "\n"
        + "=" * 70
        + "\nCHECKPOINTER PERSISTENCE VERIFICATION"
        + "\n"
        + "=" * 70
        + f"\nThread ID            : {thread_id}"
        + f"\nSaved Checkpoints    : {len(history)}"
        + f"\nTotal Messages Saved : {len(final_snapshot.values['messages'])}"
        + f"\nFinal Revision Count : {final_snapshot.values['revision_count']}"
        + f"\nFinal Routing State  : {final_snapshot.values['next_step']}"
        + "\n"
        + "=" * 70
        + "\nFINAL APPROVED BRIEF\n"
        + "=" * 70
        + "\n"
        + final_snapshot.values["draft"]
        + "\n"
    )
    print(persistence_summary)
    log_lines.append(persistence_summary)

    log_text = "\n".join(log_lines)
    (BASE_DIR / "run_log.txt").write_text(log_text, encoding="utf-8")
    return log_text


if __name__ == "__main__":
    default_topic = (
        "How LangGraph Checkpointers enable persistence and human-in-the-loop "
        "workflows in multi-agent systems"
    )
    topic_arg = " ".join(sys.argv[1:]).strip() if len(sys.argv) > 1 else default_topic
    run_swarm(topic_arg)
