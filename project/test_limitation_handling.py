
from copy import deepcopy

from rag_context import format_validated_answer
from answer_validation import FALLBACK


LIMITATION = (
    "Some additional information could not be "
    "verified using the available knowledge base."
)


# --------------------------------------------------
# Test 1: Fully supported answer
# --------------------------------------------------

validation_result = {
    "answer": "Python supports automation.",
    "is_valid": True,
    "is_fully_supported": True,
    "supported_claims": [
        "Python supports automation."
    ],
    "removed_claims": [],
}

result = format_validated_answer(validation_result)

assert result == validation_result["answer"]
assert LIMITATION not in result

print("PASS: Fully supported answer")


# --------------------------------------------------
# Test 2: Partially supported answer
# --------------------------------------------------

validation_result = {
    "answer": "Python supports automation.",
    "is_valid": True,
    "is_fully_supported": False,
    "supported_claims": [
        "Python supports automation."
    ],
    "removed_claims": [
        {
            "claim": "Python is faster than every language.",
            "status": "unknown",
        }
    ],
}

original_report = deepcopy(validation_result)

result = format_validated_answer(validation_result)

assert result == (
    validation_result["answer"]
    + "\n\n"
    + LIMITATION
)

assert "Python is faster than every language." not in result
assert validation_result == original_report

print("PASS: Partially supported answer")


# --------------------------------------------------
# Test 3: Fully unsupported answer
# --------------------------------------------------

validation_result = {
    "answer": FALLBACK,
    "is_valid": False,
    "is_fully_supported": False,
    "supported_claims": [],
    "removed_claims": [
        {
            "claim": "Python predicts future events.",
            "status": "unknown",
        }
    ],
}

result = format_validated_answer(validation_result)

assert result == FALLBACK
assert LIMITATION not in result

print("PASS: Fully unsupported answer")


# --------------------------------------------------
# Test 4: Partially contradicted answer
# --------------------------------------------------

validation_result = {
    "answer": "Python supports automation.",
    "is_valid": True,
    "is_fully_supported": False,
    "supported_claims": [
        "Python supports automation."
    ],
    "removed_claims": [
        {
            "claim": "Python cannot process data.",
            "status": "contradicted",
        }
    ],
}

result = format_validated_answer(validation_result)

assert result == (
    validation_result["answer"]
    + "\n\n"
    + LIMITATION
)

assert "Python cannot process data." not in result

print("PASS: Partially contradicted answer")


# --------------------------------------------------
# Test 5: Fully contradicted answer
# --------------------------------------------------

validation_result = {
    "answer": FALLBACK,
    "is_valid": False,
    "is_fully_supported": False,
    "supported_claims": [],
    "removed_claims": [
        {
            "claim": "Python is not a programming language.",
            "status": "contradicted",
        }
    ],
}

result = format_validated_answer(validation_result)

assert result == FALLBACK
assert LIMITATION not in result

print("PASS: Fully contradicted answer")


print("\n--- ALL LIMITATION HANDLING TESTS PASSED ---")
