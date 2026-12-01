
from answer_validation import validate_answer


# Mock verification to test reconstruction independently.
def mock_verify_claim(claim, context):

    if "programming language" in claim:
        status = "supported"

    elif "web development" in claim:
        status = "supported"

    elif "automobiles" in claim:
        status = "unknown"

    else:
        status = "contradicted"

    return {
        "claim": claim,
        "status": status,
        "individual": {},
        "combined": {},
        "evidence": None,
    }


# Replace NLI verification temporarily.
import answer_validation

answer_validation.verify_claim = mock_verify_claim


def run_test(name, answer, expected_answer):

    result = validate_answer(
        answer=answer,
        context="Mock evidence context.",
    )

    print("\nTEST:", name)
    print("FINAL ANSWER:", result["answer"])
    print("SUPPORTED:", result["supported_claims"])
    print("REMOVED:", result["removed_claims"])
    print("IS VALID:", result["is_valid"])
    print("FULLY SUPPORTED:", result["is_fully_supported"])

    assert result["answer"] == expected_answer

    print("RESULT: PASS")


# Test 1: Partially supported answer.
run_test(
    "Partial support",
    (
        "Python is a programming language. "
        "Python supports web development. "
        "Python is primarily used for manufacturing automobiles."
    ),
    (
        "Python is a programming language. "
        "Python supports web development."
    ),
)


# Test 2: All claims supported.
run_test(
    "All supported",
    "Python is a programming language.",
    "Python is a programming language.",
)


# Test 3: All claims unsupported.
run_test(
    "All unsupported",
    "Python is primarily used for manufacturing automobiles.",
    "I don't have enough information to answer that.",
)


print("\nALL TESTS COMPLETED SUCCESSFULLY!")
