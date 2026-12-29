from unittest.mock import patch

from answer_validation import (
    verify_claim,
    LABEL_TO_ID,
)


# --------------------------------------------------
# Construct NLI probability vectors dynamically
# --------------------------------------------------

def make_scores(entailment, contradiction, neutral):

    scores = [0.0] * len(LABEL_TO_ID)

    scores[LABEL_TO_ID["entailment"]] = entailment
    scores[LABEL_TO_ID["contradiction"]] = contradiction
    scores[LABEL_TO_ID["neutral"]] = neutral

    return scores


# --------------------------------------------------
# Synthetic claim and traceable evidence
# --------------------------------------------------

claim = "Python supports automation."

context = "Python supports automation."

records = [
    {
        "text": context,
        "chunk_id": 1,
        "source": "python.txt",
    }
]


# --------------------------------------------------
# Test 1: Individual support with a valid citation
# --------------------------------------------------

with patch(
    "answer_validation._get_scores",
    side_effect=[
        [make_scores(0.98, 0.01, 0.01)],
        [make_scores(0.97, 0.01, 0.02)],
    ],
):

    result = verify_claim(
        claim,
        context,
        evidence_records=records,
    )

    assert result["status"] == "supported"
    assert len(result["citations"]) == 1
    assert result["citations"][0]["chunk_id"] == 1

print("PASS: Individual support with citation")


# --------------------------------------------------
# Test 2: Combined-only support without citations
# --------------------------------------------------

combined_records = [
    {
        "text": "Python is a programming language.",
        "chunk_id": 1,
        "source": "python.txt",
    },
    {
        "text": "It is used for automation.",
        "chunk_id": 5,
        "source": "python.txt",
    },
]

combined_context = " ".join(
    record["text"]
    for record in combined_records
)

with patch(
    "answer_validation._get_scores",
    side_effect=[
        [
            make_scores(0.60, 0.05, 0.35),
            make_scores(0.65, 0.05, 0.30),
        ],
        [make_scores(0.96, 0.01, 0.03)],
    ],
):

    result = verify_claim(
        claim,
        combined_context,
        evidence_records=combined_records,
    )

    assert result["status"] == "unknown"
    assert result["citations"] == []
    assert result["evidence"] is None

print("PASS: Combined-only support rejected")


# --------------------------------------------------
# Test 3: Strong contradictory evidence
# --------------------------------------------------

with patch(
    "answer_validation._get_scores",
    side_effect=[
        [make_scores(0.01, 0.98, 0.01)],
        [make_scores(0.01, 0.97, 0.02)],
    ],
):

    result = verify_claim(
        claim,
        context,
        evidence_records=records,
    )

    assert result["status"] == "contradicted"
    assert result["citations"] == []

print("PASS: Contradictory claim rejected")


# --------------------------------------------------
# Test 4: Legacy text-only validation
# --------------------------------------------------

with patch(
    "answer_validation._get_scores",
    side_effect=[
        [make_scores(0.98, 0.01, 0.01)],
        [make_scores(0.97, 0.01, 0.02)],
    ],
):

    result = verify_claim(
        claim,
        context,
    )

    assert result["status"] == "supported"
    assert result["citations"] == []

print("PASS: Legacy backward compatibility")


print("\n--- ALL CITATION ELIGIBILITY TESTS PASSED ---")
