
from answer_validation import validate_answer

context = """
Python is a high-level programming language.
Python is commonly used for web development.
"""

answer = """
Python is a programming language.
Python supports web development.
Python is primarily used for manufacturing automobiles.
"""

result = validate_answer(
    answer=answer,
    context=context,
)

print("\n========== REAL NLI TEST ==========")

for claim in result["claims"]:
    print("\nClaim:", claim["claim"])
    print("Status:", claim["status"])
    print("Individual:", claim["individual"])
    print("Combined:", claim["combined"])

print("\n========== FINAL RESULT ==========")
print("Answer:", result["answer"])
print("Valid:", result["is_valid"])
print("Fully supported:", result["is_fully_supported"])
print("Supported claims:", result["supported_claims"])
print("Removed claims:", result["removed_claims"])
