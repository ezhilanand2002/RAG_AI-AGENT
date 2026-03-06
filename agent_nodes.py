from transformers import pipeline
from memory_store import LongTermMemory
from agent_state import AgentState

# Load model once
pipe = pipeline(
    task="text-generation",
    model="gpt2",
    max_new_tokens=150,
    temperature=0.4,
    do_sample=True
)

memory = LongTermMemory()


def decide_retrieval(state: AgentState) -> AgentState:
    """Agent decides if retrieval is needed."""
    question = state["question"]

    greetings = ["hi", "hello", "hey", "thanks", "thank you", "bye"]
    if any(question.lower().strip() == g for g in greetings):
        return {**state, "retrieval_needed": False, "attempts": 0}

    return {**state, "retrieval_needed": True, "attempts": 0}


def retrieve(state: AgentState) -> AgentState:
    """Retrieve documents from vector store."""
    query = state.get("rewritten_question") or state["question"]
    docs = memory.search(query, k=3)
    attempts = state.get("attempts", 0) + 1
    return {**state, "documents": docs, "attempts": attempts}


def grade_documents(state: AgentState) -> AgentState:
    """Grade if retrieved documents are relevant."""
    question = state["question"]
    docs = state.get("documents", [])

    # Simple keyword overlap relevance check
    question_words = set(question.lower().split())
    relevant = False

    for doc in docs:
        doc_words = set(doc.lower().split())
        overlap = question_words & doc_words
        if len(overlap) >= 2:
            relevant = True
            break

    score = "relevant" if relevant else "irrelevant"
    return {**state, "relevance_score": score}


def rewrite_query(state: AgentState) -> AgentState:
    """Rewrite the question to improve retrieval."""
    original = state["question"]
    prompt = f"""Rewrite this support question to be clearer and more specific for searching a knowledge base.
Original: {original}
Rewritten:"""

    result = pipe(prompt, max_new_tokens=40)
    full = result[0]["generated_text"]
    rewritten = full.replace(prompt, "").strip().split("\n")[0]

    print(f"\n🔄 Query Rewritten: {rewritten}")
    return {**state, "rewritten_question": rewritten}


def generate(state: AgentState) -> AgentState:
    """Generate final answer."""
    question = state["question"]
    docs = state.get("documents", [])

    if not state.get("retrieval_needed", True):
        # Direct answer for greetings
        simple_responses = {
            "hi": "Hello! How can I help you today?",
            "hello": "Hi there! What can I assist you with?",
            "hey": "Hey! What do you need help with?",
            "thanks": "You're welcome! Let me know if you need anything else.",
            "thank you": "Happy to help! Is there anything else?",
            "bye": "Goodbye! Have a great day! 👋"
        }
        answer = simple_responses.get(question.lower().strip(), "Hello! How can I help?")
        return {**state, "generation": answer}

    context = "\n".join(docs) if docs else "No relevant information found."

    prompt = f"""You are a helpful IT support assistant. Answer the question using ONLY the context below.
Be concise and clear.

Context:
{context}

Question: {question}

Answer:"""

    result = pipe(prompt, max_new_tokens=120)
    full_output = result[0]["generated_text"]
    answer = full_output.replace(prompt, "").strip().split("\n")[0]

    return {**state, "generation": answer}