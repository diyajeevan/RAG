"""
Interactive CLI for the RAG Log Intelligence Assistant.

    python src/cli.py --backend tfidf
    python src/cli.py --backend sentence-transformers   # requires internet on first run
"""
import argparse
from rag_query import answer_question

BANNER = """
================================================
 RAG Log Intelligence Assistant
 Ask questions about the indexed test session logs.
 Type 'exit' to quit.
================================================
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["sentence-transformers", "tfidf"], default="tfidf")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    print(BANNER)
    print(f"(embedding backend: {args.backend}, retrieving top-{args.k} sessions per query)\n")

    while True:
        try:
            question = input("ask> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("bye")
            break
        answer = answer_question(question, backend=args.backend, k=args.k)
        print("\n" + answer + "\n")


if __name__ == "__main__":
    main()
