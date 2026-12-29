import re

from atomic_claim_prototype import nlp

BULLET_PATTERN = re.compile(
    r"^\s*(?:[-*\u2022]|\d+[.)])\s+"
)

# Initially support a narrow set of factual list introductions.
LIST_INTRO_PATTERN = re.compile(
    r"^.+?\s+(?:is|are)\s+(?:commonly\s+)?used\s+for:$",
    re.IGNORECASE,
)

# Restrict reconstruction to simple noun phrases.
ITEM_PATTERN = re.compile(
    r"^[A-Za-z][A-Za-z0-9 -]*[.]?$"
)

def is_safe_list_item(item: str) -> bool:
    """
    Conservatively determine whether a list item
    can inherit context from its introductory statement.
    """

    if not ITEM_PATTERN.fullmatch(item):
        return False

    doc = nlp(item)

    if not doc:
        return False

    # Reject explicit subjects, auxiliary verbs,
    # negation and finite lexical verbs.
    for token in doc:

        if token.dep_ in {
            "nsubj",
            "nsubjpass",
            "csubj",
            "csubjpass",
            "expl",
            "neg",
        }:
            return False

        if token.pos_ == "AUX":
            return False

        if (
            token.pos_ == "VERB"
            and "Fin" in token.morph.get("VerbForm")
        ):
            return False

    roots = [
        token
        for token in doc
        if token.dep_ == "ROOT"
    ]

    if len(roots) != 1:
        return False

    root = roots[0]

    # Accept noun-based phrases.
    if root.pos_ in {"NOUN", "PROPN"}:
        return not any(
            token.pos_ == "VERB"
            for token in doc
        )

    # Accept simple gerund-based phrases.
    if root.pos_ == "VERB" and root.tag_ == "VBG":
        return not any(
            token.pos_ == "VERB" and token != root
            for token in doc
        )

    return False


def restore_list_context(answer: str) -> str:
    """
    Restore factual context for supported list structures.

    Ambiguous list structures are preserved unchanged.
    """

    if not isinstance(answer, str):
        raise TypeError("answer must be a string.")

    lines = answer.splitlines()
    output = []
    i = 0

    while i < len(lines):

        line = lines[i].strip()

        if not LIST_INTRO_PATTERN.fullmatch(line):
            output.append(lines[i])
            i += 1
            continue

        prefix = line[:-1]
        j = i + 1
        items = []

        while j < len(lines):

            candidate = lines[j].strip()

            if not candidate:
                j += 1
                continue

            if not BULLET_PATTERN.match(candidate):
                break

            item = BULLET_PATTERN.sub(
                "",
                candidate,
                count=1,
            ).strip()

            items.append(item)
            j += 1

        # Only reconstruct explicitly recognized list items.
        # More complex structures remain unchanged.
        if not items or not all(
            is_safe_list_item(item)
            for item in items

        ):
            output.append(lines[i])
            i += 1
            continue

        for item in items:

            item = item.rstrip(".")

            output.append(
                f"{prefix} {item}."
            )

        output.append("")
        i = j

    return "\n".join(output)