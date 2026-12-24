from langchain_core.messages import AIMessage, SystemMessage
from langchain_ollama import ChatOllama

MODEL_NAME = "gemma3:4b"
MAX_REVISIONS = 2

# Specialist LLM configurations (all running locally via Ollama)
llm_supervisor = ChatOllama(model=MODEL_NAME, temperature=0.0)
llm_researcher = ChatOllama(model=MODEL_NAME, temperature=0.2)
llm_writer = ChatOllama(model=MODEL_NAME, temperature=0.5)


def supervisor_node(state: dict) -> dict:
    """Supervisor/Router: inspects state, reviews drafts, and routes the next step."""
    research_notes = state.get("research_notes", "")
    draft = state.get("draft", "")
    revision_count = state.get("revision_count", 0)

    # Step 1: No research notes yet -> assign to Researcher
    if not research_notes:
        decision = "Researcher"
        msg = "Routing to Researcher to gather structured facts on the topic."
        return {
            "messages": [AIMessage(content=msg, name="Supervisor")],
            "next_step": decision,
        }

    # Step 2: Research ready, no draft yet -> assign to Writer
    if not draft:
        decision = "Writer"
        msg = "Research complete. Routing to Writer to produce the first draft."
        return {
            "messages": [AIMessage(content=msg, name="Supervisor")],
            "next_step": decision,
        }

    # Step 3: Draft exists -> evaluate quality and decide whether to loop or finish
    if revision_count >= MAX_REVISIONS:
        msg = f"Max revisions ({MAX_REVISIONS}) reached. Approving final draft and finishing."
        return {
            "messages": [AIMessage(content=msg, name="Supervisor")],
            "feedback": "APPROVED",
            "next_step": "FINISH",
        }

    review_prompt = (
        "You are a strict Editorial Supervisor reviewing a technical brief.\n"
        f"Topic: {state['topic']}\n\n"
        f"Draft (revision #{revision_count}):\n{draft}\n\n"
        "Check if the draft has: (1) a clear summary, (2) accurate technical points, "
        "and (3) a concrete practical example.\n"
        "If this is revision #1, suggest ONE concrete improvement so the Writer can tighten "
        "and polish it (start your reply with 'REVISE: ').\n"
        "Otherwise, if it meets all criteria, reply starting with 'APPROVED: '."
    )
    review = llm_supervisor.invoke([SystemMessage(content=review_prompt)]).content.strip()

    if review.upper().startswith("APPROVED"):
        return {
            "messages": [AIMessage(content=review, name="Supervisor")],
            "feedback": review,
            "next_step": "FINISH",
        }

    return {
        "messages": [AIMessage(content=review, name="Supervisor")],
        "feedback": review,
        "next_step": "Writer",
    }


def researcher_node(state: dict) -> dict:
    """Specialist Agent 1: gathers concise, structured technical research notes."""
    topic = state["topic"]
    prompt = (
        "You are a Technical Researcher.\n"
        f"Topic: {topic}\n\n"
        "Provide 4-5 concise bullet points covering the core concept, how it works, "
        "key benefits, and one concrete use case. Keep it factual and brief."
    )
    response = llm_researcher.invoke([SystemMessage(content=prompt)])
    notes = response.content.strip()

    return {
        "messages": [AIMessage(content=notes, name="Researcher")],
        "research_notes": notes,
    }


def writer_node(state: dict) -> dict:
    """Specialist Agent 2: writes or revises a polished technical brief."""
    topic = state["topic"]
    research_notes = state.get("research_notes", "")
    feedback = state.get("feedback", "")
    revision_count = state.get("revision_count", 0) + 1

    if feedback and not feedback.upper().startswith("APPROVED"):
        prompt = (
            "You are a Technical Writer revising a brief based on Supervisor feedback.\n"
            f"Topic: {topic}\n\n"
            f"Research Notes:\n{research_notes}\n\n"
            f"Previous Draft:\n{state.get('draft', '')}\n\n"
            f"Supervisor Feedback:\n{feedback}\n\n"
            "Produce an improved, concise technical brief (under 180 words) addressing the feedback."
        )
    else:
        prompt = (
            "You are a Technical Writer.\n"
            f"Topic: {topic}\n\n"
            f"Research Notes:\n{research_notes}\n\n"
            "Write a clear, well-structured technical brief (under 150 words) using the research notes."
        )

    response = llm_writer.invoke([SystemMessage(content=prompt)])
    draft = response.content.strip()

    return {
        "messages": [AIMessage(content=draft, name="Writer")],
        "draft": draft,
        "revision_count": revision_count,
    }
