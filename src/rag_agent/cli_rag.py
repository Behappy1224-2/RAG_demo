from .rag_lcel import build_chain
from .policies import enforce

def main():
    chain, retriever = build_chain()

    while True:
        q = input("\nQuestion (exit to quit): ")
        if q == "exit":
            break

        answer = enforce(chain.invoke(q))
        docs = retriever.invoke(q)

        print("\n--- Answer ---")
        print(answer)

        print("\n--- Retrieved ---")
        for d in docs:
            print(f"[{d.metadata['doc_id']}:p{d.metadata['page_1']}]")

if __name__ == "__main__":
    main()
