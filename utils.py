def print_separator():
    print("\n" + "=" * 55 + "\n")

def print_banner():
    print("=" * 55)
    print("   🤖 Agentic RAG — Smart IT Support Agent")
    print("   Powered by LangGraph + FAISS + GPT-2")
    print("=" * 55)
    print("  The agent will:")
    print("  ✅ Decide if retrieval is needed")
    print("  ✅ Grade document relevance")
    print("  ✅ Rewrite query if docs aren't relevant")
    print("  ✅ Generate a grounded answer")
    print("=" * 55)