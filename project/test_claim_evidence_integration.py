
from answer_validation import validate_answer
from rag_context import select_evidence_for_claim

search_results = [
    {
        "chunk_id": 1,
        "source": "python.txt",
        "document": "Python is a high-level programming language."
    },
    {
        "chunk_id": 2,
        "source": "python.txt",
        "document": "Python is commonly used for web development."
    },
    {
        "chunk_id": 3,
        "source": "python.txt",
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



# --------------------------------------------------
# Verify claim-to-evidence integration
# --------------------------------------------------

assert result["is_valid"] is True

assert result["is_fully_supported"] is False

assert len(result["supported_claims"]) == 2

assert len(result["removed_claims"]) == 1

assert result["supported_claims"] == [
    "Python is a programming language.",
    "Python supports web development.",
]

assert result["removed_claims"][0]["claim"] == (
    "Python's creator prefers tea over coffee."
)

assert result["removed_claims"][0]["status"] == "unknown"

# Verify supporting citations.

expected_chunk_ids = {
    "Python is a programming language.": 1,
    "Python supports web development.": 2,
}

for claim in result["claims"]:

    if claim["status"] == "supported":

        citations = claim.get("citations", [])

        assert citations, "Supported claim has no citations"

        assert all(
            citation["source"] == "python.txt"
            for citation in citations
        )

        assert any(
            citation["chunk_id"]
            == expected_chunk_ids[claim["claim"]]
            for citation in citations
        )

    else:

        assert claim.get("citations", []) == []

assert result["answer"] == (
    "Python is a programming language. "
    "Python supports web development."
)

print("\n--- ALL CLAIM EVIDENCE INTEGRATION TESTS PASSED ---")
