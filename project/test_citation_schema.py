
import json

from pydantic import ValidationError

from app import (
    ChatResponse,
    ClaimCitation,
)


# --------------------------------------------------
# Synthetic source metadata
# --------------------------------------------------

source = {
    "chunk_id": 1,
    "source": "python.txt",
    "score": 0.85,
    "semantic_score": 0.80,
    "keyword_score": 0.75,
    "rrf_score": 0.032,
    "rerank_score": 4.5,
    "entailment": 0.98,
}


# --------------------------------------------------
# Synthetic citation metadata
# --------------------------------------------------

citation = {
    "chunk_id": 1,
    "source": "python.txt",
    "evidence": "Python supports automation.",
    "entailment": 0.98,
    "contradiction": 0.01,
    "support_type": "individual",
}


# --------------------------------------------------
# Test 1: Response serialization
# --------------------------------------------------

response = ChatResponse(
    question="What is Python used for?",
    answer="Python supports automation.",
    sources=[source],
    claim_evidence=[
        {
            "claim": "Python supports automation.",
            "status": "supported",
            "selected_evidence": [source],
            "citations": [citation],
        }
    ],
)

serialized = response.model_dump_json(indent=2)

data = json.loads(serialized)

assert data["sources"][0]["entailment"] == 0.98

assert (
    data["claim_evidence"][0]["citations"][0]["evidence"]
    == "Python supports automation."
)

assert (
    data["claim_evidence"][0]["citations"][0]["support_type"]
    == "individual"
)

print("\n--- SERIALIZED API RESPONSE ---")
print(serialized)

print("\nPASS: Citation metadata preserved")


# --------------------------------------------------
# Test 2: Invalid probability rejection
# --------------------------------------------------

try:

    ClaimCitation(
        **{
            **citation,
            "entailment": 1.5,
        }
    )

except ValidationError:

    print("PASS: Invalid entailment rejected")

else:

    raise AssertionError(
        "Invalid entailment was accepted."
    )


# --------------------------------------------------
# Test 3: Negative contradiction rejection
# --------------------------------------------------

try:

    ClaimCitation(
        **{
            **citation,
            "contradiction": -0.5,
        }
    )

except ValidationError:

    print("PASS: Invalid contradiction rejected")

else:

    raise AssertionError(
        "Invalid contradiction was accepted."
    )


# --------------------------------------------------
# Test 4: Fallback response
# --------------------------------------------------

fallback = ChatResponse(
    question="Unknown question",
    answer="I don't have enough information to answer that.",
)

fallback_data = fallback.model_dump()

assert fallback_data["sources"] == []
assert fallback_data["claim_evidence"] == []

print("PASS: Fallback response serialization")


# --------------------------------------------------
# Test 5: Legacy response compatibility
# --------------------------------------------------

legacy = ChatResponse(
    question="What is Python?",
    answer="Python is a programming language.",
    sources=[
        {
            "chunk_id": 1,
            "source": "python.txt",
            "score": 0.85,
        }
    ],
)

assert legacy.sources[0].entailment is None
assert legacy.claim_evidence == []

print("PASS: Legacy response compatibility")


print("\n--- ALL CITATION SCHEMA TESTS PASSED ---")