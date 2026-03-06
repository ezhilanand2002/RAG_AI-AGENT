from langgraph.graph import StateGraph, END
from agent_state import AgentState
from agent_nodes import decide_retrieval, retrieve, grade_documents, rewrite_query, generate


def route_after_decision(state: AgentState) -> str:
    """Route: does agent need retrieval?"""
    if state.get("retrieval_needed"):
        return "retrieve"
    return "generate"


def route_after_grading(state: AgentState) -> str:
    """Route: are documents relevant? If not, rewrite (max 2 attempts)."""
    attempts = state.get("attempts", 1)
    if state["relevance_score"] == "relevant":
        return "generate"
    elif attempts >= 2:
        print("\n⚠️  Max attempts reached. Generating with best available context.")
        return "generate"
    return "rewrite"


def build_graph():
    workflow = StateGraph(AgentState)

    # Add all nodes
    workflow.add_node("decide", decide_retrieval)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade", grade_documents)
    workflow.add_node("rewrite", rewrite_query)
    workflow.add_node("generate", generate)

    # Entry point
    workflow.set_entry_point("decide")

    # Conditional routing after decision
    workflow.add_conditional_edges(
        "decide",
        route_after_decision,
        {"retrieve": "retrieve", "generate": "generate"}
    )

    # Linear: retrieve → grade
    workflow.add_edge("retrieve", "grade")

    # Conditional routing after grading
    workflow.add_conditional_edges(
        "grade",
        route_after_grading,
        {"generate": "generate", "rewrite": "rewrite"}
    )

    # Rewrite loops back to retrieve
    workflow.add_edge("rewrite", "retrieve")

    # Generate → END
    workflow.add_edge("generate", END)

    return workflow.compile()