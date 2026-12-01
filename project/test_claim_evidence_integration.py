
from answer_validation import validate_answer
from rag_context import select_evidence_for_claim


search_results = [
    {
        "chunk_id": 1,
        "document": "Python is a high-level programming language."
    },
    {
        "chunk_id": 2,
        "document": "Python is commonly used for web development."
    },
    {
        "chunk_id": 3,
        "document": "Python has libraries for data analysis and machine learning."
    },
]

answer = """
Python is a programming language.
Python supports web development.
Python's creator prefers tea over coffee.
"""

result = validate_answer(
    answer=answer,
    context=search_results,
    evidence_selector=select_evidence_for_claim,
    top_k=2,
)

print("\n========== CLAIM EVIDENCE INTEGRATION ==========")

for claim in result["claims"]:

    print("\nClaim:", claim["claim"])
    print("Status:", claim["status"])

    print("Selected evidence:")

    for chunk in claim.get("selected_chunks", []):
        print(chunk)

    print("NLI scores:", claim["individual"])
    print("Combined scores:", claim["combined"])

print("\n========== FINAL ANSWER ==========")
print(result["answer"])

print("\nVALID:", result["is_valid"])
print("FULLY SUPPORTED:", result["is_fully_supported"])
print("SUPPORTED CLAIMS:", result["supported_claims"])
print("REMOVED CLAIMS:", result["removed_claims"])
