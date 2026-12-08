from tools.retriever import retrieve_knowledge


question = (
    "Is advertising spending correlated with revenue?"
)

results = retrieve_knowledge(question)

print(f"\nQuestion: {question}\n")

for result in results:

    print(f"Topic: {result['topic']}")

    print(
        f"Similarity: "
        f"{result['similarity']:.4f}"
    )

    print(f"Guideline: {result['content']}")

    print("-" * 60)