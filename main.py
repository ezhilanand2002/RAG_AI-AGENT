from graph_builder import build_graph
from utils import print_separator, print_banner

def main():
    print_banner()
    app = build_graph()

    print("\n💬 Ask your IT support question. Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "exit":
            print("\nGoodbye! 👋\n")
            break

        print("\n🔍 Agent thinking...\n")

        result = app.invoke({
            "question": user_input,
            "rewritten_question": "",
            "documents": [],
            "generation": "",
            "retrieval_needed": True,
            "relevance_score": "",
            "attempts": 0
        })

        print(f"🤖 Agent: {result['generation']}")
        print_separator()


if __name__ == "__main__":
    main()
