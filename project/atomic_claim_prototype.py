
import spacy
import re


# ============================================================
# 1. LOAD NLP MODEL
# ============================================================

nlp = spacy.load("en_core_web_sm")


# ============================================================
# 2. CONSTANTS
# ============================================================

SUBJECT_DEPENDENCIES = {
    "nsubj",
    "nsubjpass",
    "csubj",
    "csubjpass"
}


# ============================================================
# 3. GET SUBJECT OF A PREDICATE
# ============================================================

def get_subject(predicate):

    # Look for a directly attached subject.
    subjects = [
        child
        for child in predicate.children
        if child.dep_ in SUBJECT_DEPENDENCIES
    ]

    if subjects:
        return subjects, "direct"

    # Inherit subject from parent for coordinated predicates.
    if predicate.dep_ == "conj":

        parent = predicate.head

        parent_subjects = [
            child
            for child in parent.children
            if child.dep_ in SUBJECT_DEPENDENCIES
        ]

        if parent_subjects:
            return parent_subjects, "inherited"

    return [], "unknown"


# ============================================================
# 4. IDENTIFY LEXICAL PREDICATES
# ============================================================

def get_lexical_predicates(doc):

    predicates = []

    for token in doc:

        # Only consider lexical verbs.
        if token.pos_ != "VERB":
            continue

        verb_form = token.morph.get("VerbForm")

        # Include finite lexical verbs.
        if "Fin" in verb_form:
            predicates.append(token)
            continue

        # Include infinitive verbs carrying their own
        # subject, object, negation or passive structure.
        if (
            "Inf" in verb_form
            and (
                any(
                    child.dep_ in SUBJECT_DEPENDENCIES
                    for child in token.children
                )
                or any(
                    child.dep_ in {"dobj", "obj", "neg", "auxpass"}
                    for child in token.children
                )
            )
        ):
            predicates.append(token)
            continue

        # Include participles participating in passive constructions.
        if (
            "Part" in verb_form
            and token.dep_ in {"ROOT", "conj"}
        ):

            is_passive = any(
                child.dep_ in {"auxpass", "nsubjpass"}
                for child in token.children
            )

            if is_passive:
                predicates.append(token)

    return predicates


# ============================================================
# 5. BUILD TOKENS FOR AN INDIVIDUAL CLAIM
# ============================================================

def get_claim_tokens(predicate, predicates, doc):

    # Start with the complete predicate subtree.
    selected = set(predicate.subtree)

    # Identify coordinated verb predicates.
    coordinated_verbs = [
        child
        for child in predicate.children
        if child.dep_ == "conj"
        and child.pos_ == "VERB"
        and child in predicates
    ]

    # Remove other coordinated predicate branches.
    for coordinated_verb in coordinated_verbs:

        for token in coordinated_verb.subtree:
            selected.discard(token)

    # Remove conjunction markers connecting predicates.
    # Object-level conjunctions remain untouched.
    if coordinated_verbs:

        for child in predicate.children:

            if child.dep_ == "cc":
                selected.discard(child)

            if child.dep_ == "punct" and child.text == ",":
                selected.discard(child)

    # Resolve the subject.
    subjects, subject_type = get_subject(predicate)

    if not subjects:
        return None

    # Include the complete subject phrase.
    for subject in subjects:

        for token in subject.subtree:
            selected.add(token)

    # Add original final punctuation to every claim.
    if len(doc) > 0 and doc[-1].is_punct:
        selected.add(doc[-1])

    return selected


# ============================================================
# 6. RECONSTRUCT AN INDIVIDUAL CLAIM
# ============================================================

def reconstruct_claim(tokens):

    # Restore original token order.
    ordered_tokens = sorted(
        tokens,
        key=lambda token: token.i
    )

    # Join tokens.
    claim = " ".join(
        token.text for token in ordered_tokens
    )

    # Remove unwanted spaces before punctuation.
    claim = re.sub(
        r"\s+([.,!?;:])",
        r"\1",
        claim
    )

    # Normalize spacing around apostrophes.
    claim = re.sub(
        r"\s+([’'])",
        r"\1",
        claim
    )

    # Capitalize first character.
    if claim:
        claim = claim[0].upper() + claim[1:]

    return claim


# ============================================================
# 7. DECOMPOSE COORDINATED PREDICATES
# ============================================================
def split_atomic_claims(sentence: str) -> list[str]:
    """
    Conservatively split a sentence into independent factual claims.

    Decomposition is performed only when spaCy identifies a simple,
    coordinated predicate structure with resolvable subjects.

    If the dependency structure is ambiguous or incomplete, preserve
    the original sentence instead of producing potentially incorrect claims.
    """

    doc = nlp(sentence)

    predicates = get_lexical_predicates(doc)

    # No decomposition required for one or zero predicates.
    if len(predicates) <= 1:
        return [sentence]

    # ---------------------------------------------------------
    # 1. Check for potentially incomplete predicate coordination
    # ---------------------------------------------------------

    for predicate in predicates:

        has_coordinator = any(
            child.dep_ == "cc"
            for child in predicate.children
        )

        has_coordinated_verb = any(
            child.dep_ == "conj"
            and child.pos_ == "VERB"
            and child in predicates
            for child in predicate.children
        )

        # A conjunction exists, but spaCy did not identify
        # its coordinated verb. Splitting could lose information.
        if has_coordinator and not has_coordinated_verb:
            return [sentence]

    # ---------------------------------------------------------
    # 2. Identify the root predicate
    # ---------------------------------------------------------

    root_predicates = [
        predicate
        for predicate in predicates
        if predicate.dep_ == "ROOT"
    ]

    # Only one root predicate is supported by this prototype.
    if len(root_predicates) != 1:
        return [sentence]

    root = root_predicates[0]

    # ---------------------------------------------------------
    # 3. Validate the coordination structure
    # ---------------------------------------------------------

    for predicate in predicates:

        if predicate == root:
            continue

        # Every additional predicate must be directly
        # coordinated with the root predicate.
        if predicate.dep_ != "conj" or predicate.head != root:
            return [sentence]

    # ---------------------------------------------------------
    # 4. Resolve subjects for every predicate
    # ---------------------------------------------------------

    subjects = {}

    for predicate in predicates:

        subject = get_subject(predicate)

        # If we cannot safely determine the subject,
        # preserve the original sentence.
        if not subject:
            return [sentence]

        subjects[predicate] = subject

    # ---------------------------------------------------------
    # 5. Reconstruct individual atomic claims
    # ---------------------------------------------------------

    atomic_claims = []

    for predicate in predicates:

        claim_tokens = get_claim_tokens(
            predicate,
            predicates,
            doc
        )

        claim = reconstruct_claim(claim_tokens)

        if not claim:
            return [sentence]

        atomic_claims.append(claim)

    # ---------------------------------------------------------
    # 6. Final safety checks
    # ---------------------------------------------------------

    # Avoid returning duplicate claims.
    if len(set(atomic_claims)) != len(atomic_claims):
        return [sentence]

    # If decomposition did not produce multiple claims,
    # preserve the original sentence.
    if len(atomic_claims) <= 1:
        return [sentence]

    return atomic_claims

# ============================================================
# 8. TEST CASES
# ============================================================

def main():

    test_sentences = [

        # ----------------------------------------------------
        # ORIGINAL 8 REGRESSION TESTS
        # ----------------------------------------------------

        # Test 1: Single predicate.
        "Python supports automation.",

        # Test 2: Shared subject with coordinated predicates.
        "Python supports automation and helps developers.",

        # Test 3: Object-level conjunction.
        "Python supports automation and machine learning.",

        # Test 4: Passive coordinated predicates.
        "Python is used by developers and is supported by a large community.",

        # Test 5: Different subjects.
        "Python supports automation, but Java helps developers.",

        # Test 6: Negation with shared subject.
        "Python does not support automation and helps developers.",

        # Test 7: Conditional sentence.
        "If Python supports automation, developers can build applications.",

        # Test 8: Different subjects with negation.
        "Python supports automation, but Java does not help developers.",


        # ----------------------------------------------------
        # 10 ADDITIONAL TESTS
        # ----------------------------------------------------

        # Test 9: Multiple coordinated predicates and clause boundary.
        "Python supports automation and helps developers build applications, while Java supports enterprise development.",

        # Test 10: Negation on both predicates.
        "Python does not support automation and does not help developers.",

        # Test 11: Adjectival modifiers.
        "Python supports powerful automation and helps developers build scalable applications.",

        # Test 12: Three coordinated predicates with shared subject.
        "Python supports automation, helps developers, and simplifies application development.",

        # Test 13: Different subjects and coordinated predicates.
        "Python supports automation, Java supports enterprise systems, and JavaScript powers web applications.",

        # Test 14: Passive coordinated predicates with shared subject.
        "Python is used by developers and adopted by companies.",

        # Test 15: Conditional sentence.
        "If Python supports automation, developers can build applications.",

        # Test 16: Conditional sentence with coordinated predicates.
        "If Python supports automation and helps developers, companies may adopt it.",

        # Test 17: Ambiguous coordination.
        "Python supports automation and developers.",

        # Test 18: Different subjects with negation.
        "Python supports automation, but Java does not help developers."
    ]


    for index, sentence in enumerate(test_sentences, start=1):

        print("\n" + "=" * 80)

        print(f"\nTEST CASE {index}")

        print("\nOriginal sentence:")
        print(sentence)

        claims = split_atomic_claims(sentence)

        print("\nAtomic claims:")

        for claim_index, claim in enumerate(claims, start=1):

            print(f"{claim_index}. {claim}")


# ============================================================
# 9. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
