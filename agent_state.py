from typing import TypedDict, List

class AgentState(TypedDict):
    question: str
    rewritten_question: str
    documents: List[str]
    generation: str
    retrieval_needed: bool
    relevance_score: str   # "relevant" or "irrelevant"
    attempts: int