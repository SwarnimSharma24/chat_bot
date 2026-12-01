
import re
import torch

from sentence_transformers import CrossEncoder


# --------------------------------------------------
# Configuration
# --------------------------------------------------

FALLBACK = "I don't have enough information to answer that."

ENTAILMENT_THRESHOLD = 0.75
CONTRADICTION_THRESHOLD = 0.75
CONFIDENCE_MARGIN = 0.10

MAX_COMBINED_CONTEXT_CHARS = 4000

BULLET_PATTERN = re.compile(
    r"^\s*(?:[-*•]|\d+[.)])\s+"
)

SENTENCE_PATTERN = re.compile(
    r"(?<=[.!?])\s+"
)


# --------------------------------------------------
# Load NLI model once
# --------------------------------------------------

nli_model = CrossEncoder(
    "cross-encoder/nli-deberta-v3-small",
    device="cpu",
)


# --------------------------------------------------
# Dynamic label mapping
# --------------------------------------------------

ID_TO_LABEL = {
    int(index): label.lower()
    for index, label in nli_model.model.config.id2label.items()
}

LABEL_TO_ID = {
    label: index
    for index, label in ID_TO_LABEL.items()
}

REQUIRED_LABELS = {
    "contradiction",
    "entailment",
    "neutral",
}

if set(LABEL_TO_ID) != REQUIRED_LABELS:
    raise RuntimeError(
        f"Unexpected NLI labels: {ID_TO_LABEL}"
    )


# --------------------------------------------------
# Split answer/context into sentences
# --------------------------------------------------

def split_claims(answer):
    """Split text into sentence-level units."""

    if not isinstance(answer, str):
        raise TypeError("answer must be a string.")

    answer = answer.strip()

    if not answer:
        return []

    segments = []
    current_segment = []

    def save_segment():
        if current_segment:
            segment = " ".join(current_segment).strip()

            if segment:
                segments.append(segment)

            current_segment.clear()

    for line in answer.splitlines():

        line = line.strip()

        if not line:
            save_segment()
            continue

        # Handle bullets and numbered lists.
        if BULLET_PATTERN.match(line):
            save_segment()

            line = BULLET_PATTERN.sub(
                "",
                line,
                count=1,
            )

        current_segment.append(line)

    save_segment()

    claims = []

    for segment in segments:

        sentences = SENTENCE_PATTERN.split(segment)

        for sentence in sentences:

            sentence = sentence.strip()

            if sentence:
                claims.append(sentence)

    return claims


# --------------------------------------------------
# Convert logits into probabilities
# --------------------------------------------------

def _softmax(logits):
    """Convert NLI logits into probabilities."""

    logits = torch.as_tensor(
        logits,
        dtype=torch.float32,
    )

    return (
        torch.softmax(
            logits,
            dim=1,
        )
        .cpu()
        .numpy()
    )


# --------------------------------------------------
# NLI inference
# --------------------------------------------------

def _get_scores(pairs):
    """Run batched NLI inference."""

    if not pairs:
        return []

    logits = nli_model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False,
    )

    return _softmax(logits)


# --------------------------------------------------
# Classify NLI scores
# --------------------------------------------------

def _classify_scores(scores):
    """Classify one NLI probability vector."""

    entailment = float(
        scores[LABEL_TO_ID["entailment"]]
    )

    contradiction = float(
        scores[LABEL_TO_ID["contradiction"]]
    )

    if (
        entailment >= ENTAILMENT_THRESHOLD
        and entailment >= contradiction + CONFIDENCE_MARGIN
    ):
        return "supported"

    if (
        contradiction >= CONTRADICTION_THRESHOLD
        and contradiction >= entailment + CONFIDENCE_MARGIN
    ):
        return "contradicted"

    return "unknown"


# --------------------------------------------------
# Verify one claim against retrieved evidence
# --------------------------------------------------

def verify_claim(claim, context):
    """
    Verify one generated claim against retrieved evidence.

    Premise: retrieved evidence.
    Hypothesis: generated claim.
    """

    if not isinstance(claim, str):
        raise TypeError("claim must be a string.")

    if not isinstance(context, str):
        raise TypeError("context must be a string.")

    claim = claim.strip()
    context = context.strip()

    if not claim or not context:

        return {
            "claim": claim,
            "status": "unknown",
            "individual": {},
            "combined": {},
            "evidence": None,
        }

    evidence_sentences = split_claims(context)

    if not evidence_sentences:

        return {
            "claim": claim,
            "status": "unknown",
            "individual": {},
            "combined": {},
            "evidence": None,
        }

    # --------------------------------------------------
    # Level 1: Individual evidence comparison
    # --------------------------------------------------

    individual_pairs = [
        (evidence, claim)
        for evidence in evidence_sentences
    ]

    individual_scores = _get_scores(
        individual_pairs
    )

    best_entailment = 0.0
    best_contradiction = 0.0

    supporting_evidence = None
    contradictory_evidence = None

    for evidence, scores in zip(
        evidence_sentences,
        individual_scores,
    ):

        entailment = float(
            scores[LABEL_TO_ID["entailment"]]
        )

        contradiction = float(
            scores[LABEL_TO_ID["contradiction"]]
        )

        if entailment > best_entailment:

            best_entailment = entailment
            supporting_evidence = evidence

        if contradiction > best_contradiction:

            best_contradiction = contradiction
            contradictory_evidence = evidence

    has_support = (
        best_entailment >= ENTAILMENT_THRESHOLD
    )

    has_contradiction = (
        best_contradiction >= CONTRADICTION_THRESHOLD
    )

    # --------------------------------------------------
    # Level 2: Combined evidence comparison
    # --------------------------------------------------

    combined_context = " ".join(
        evidence_sentences
    )

    if len(combined_context) > MAX_COMBINED_CONTEXT_CHARS:

        combined_context = combined_context[
            :MAX_COMBINED_CONTEXT_CHARS
        ]

    combined_scores = _get_scores([
        (combined_context, claim)
    ])[0]

    combined_entailment = float(
        combined_scores[LABEL_TO_ID["entailment"]]
    )

    combined_contradiction = float(
        combined_scores[LABEL_TO_ID["contradiction"]]
    )

    combined_status = _classify_scores(
        combined_scores
    )

    # --------------------------------------------------
    # Level 3: Conservative final decision
    # --------------------------------------------------

    # Conflicting individual evidence always produces unknown.
    if has_support and has_contradiction:

        status = "unknown"
        selected_evidence = None

    # Strong individual OR combined support is sufficient,
    # provided there is no strong contradictory evidence.
    elif (
        not has_contradiction
        and (
            has_support
            or combined_status == "supported"
        )
    ):

        status = "supported"

        selected_evidence = (
            supporting_evidence
            if has_support
            else combined_context
        )

    # Strong contradiction without supporting evidence.
    elif (
        has_contradiction
        and not has_support
        and combined_status == "contradicted"
    ):

        status = "contradicted"
        selected_evidence = contradictory_evidence

    # Ambiguous cases fail closed.
    else:

        status = "unknown"
        selected_evidence = None

    # --------------------------------------------------
    # Return verification result
    # --------------------------------------------------

    return {
        "claim": claim,
        "status": status,
        "individual": {
            "entailment": best_entailment,
            "contradiction": best_contradiction,
        },
        "combined": {
            "entailment": combined_entailment,
            "contradiction": combined_contradiction,
            "status": combined_status,
        },
        "evidence": selected_evidence,
    }


# --------------------------------------------------
# Validate complete generated answer
# --------------------------------------------------


def validate_answer(
    answer,
    context,
    evidence_selector=None,
    top_k=2,
):
    """
    Validate individual claims and reconstruct an answer
    using only supported claims.
    """

    if not isinstance(answer, str):
        raise TypeError("answer must be a string.")

    claims = split_claims(answer)

    if not claims:
        return {
            "answer": FALLBACK,
            "is_valid": False,
            "is_fully_supported": False,
            "supported_claims": [],
            "removed_claims": [],
            "claims": [],
        }

    if answer.strip() == FALLBACK:
        return {
            "answer": FALLBACK,
            "is_valid": True,
            "is_fully_supported": True,
            "supported_claims": [],
            "removed_claims": [],
            "claims": [],
        }

    if evidence_selector is not None:

        if not callable(evidence_selector):
            raise TypeError(
                "evidence_selector must be callable."
            )

        if not isinstance(context, list):
            raise TypeError(
                "context must be a list of search results."
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer."
            )

    elif not isinstance(context, str):
        raise TypeError(
            "context must be a string."
        )

    results = []
    supported_claims = []
    removed_claims = []

    for claim in claims:

        selected_chunks = None

        if evidence_selector is not None:

            selected_chunks = evidence_selector(
                claim,
                context,
                top_k=top_k,
            )

            if not isinstance(selected_chunks, list):
                raise TypeError(
                    "evidence_selector must return a list."
                )

            evidence_texts = []

            for chunk in selected_chunks:

                if not isinstance(chunk, dict):
                    raise TypeError(
                        "Each selected chunk must be a dictionary."
                    )

                document = chunk.get("document")

                if not isinstance(document, str):
                    raise ValueError(
                        "Each selected chunk must contain "
                        "a string 'document' field."
                    )

                document = document.strip()

                if document:
                    evidence_texts.append(document)

            claim_context = "\n".join(evidence_texts)

        else:
            claim_context = context

        result = verify_claim(
            claim,
            claim_context,
        )

        if selected_chunks is not None:
            result["selected_chunks"] = [
                {
                    "chunk_id": chunk.get("chunk_id"),
                    "rerank_score": chunk.get("rerank_score"),
                }
                for chunk in selected_chunks
            ]

        results.append(result)

        if result["status"] == "supported":
            supported_claims.append(claim)
        else:
            removed_claims.append({
                "claim": claim,
                "status": result["status"],
            })

    # Reconstruct answer using supported claims only.
    final_answer = (
        " ".join(supported_claims)
        if supported_claims
        else FALLBACK
    )

    is_fully_supported = (
        len(supported_claims) == len(claims)
    )

    return {
        "answer": final_answer,
        "is_valid": bool(supported_claims),
        "is_fully_supported": is_fully_supported,
        "supported_claims": supported_claims,
        "removed_claims": removed_claims,
        "claims": results,
    }

    """
    Apply claim-level evidence selection and all-or-nothing validation.

    If evidence_selector is provided:
    - Select top_k chunks for each individual claim.
    - Build claim-specific context from those chunks.
    - Verify the claim against that context.

    If evidence_selector is not provided:
    - Preserve the original behavior and use the supplied text context.
    """

    if not isinstance(answer, str):
        raise TypeError("answer must be a string.")

    claims = split_claims(answer)

    if not claims:
        return {
            "answer": FALLBACK,
            "is_valid": False,
            "claims": [],
        }

    # An existing fallback answer is already safe.
    if answer.strip() == FALLBACK:
        return {
            "answer": FALLBACK,
            "is_valid": True,
            "claims": [],
        }

    if evidence_selector is not None:

        if not callable(evidence_selector):
            raise TypeError(
                "evidence_selector must be callable."
            )

        if not isinstance(context, list):
            raise TypeError(
                "context must be a list of search results "
                "when evidence_selector is provided."
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer."
            )

    elif not isinstance(context, str):
        raise TypeError(
            "context must be a string when no "
            "evidence_selector is provided."
        )

    results = []

    for claim in claims:

        selected_chunks = None

        if evidence_selector is not None:

            selected_chunks = evidence_selector(
                claim,
                context,
                top_k=top_k,
            )

            if not isinstance(selected_chunks, list):
                raise TypeError(
                    "evidence_selector must return a list."
                )

            evidence_texts = []

            for chunk in selected_chunks:

                if not isinstance(chunk, dict):
                    raise TypeError(
                        "Each selected chunk must be a dictionary."
                    )

                document = chunk.get("document")

                if not isinstance(document, str):
                    raise ValueError(
                        "Each selected chunk must contain "
                        "a string 'document' field."
                    )

                document = document.strip()

                if document:
                    evidence_texts.append(document)

            claim_context = "\n".join(evidence_texts)

        else:
            claim_context = context

        result = verify_claim(
            claim,
            claim_context,
        )

        if selected_chunks is not None:
            result["selected_chunks"] = [
                {
                    "chunk_id": chunk.get("chunk_id"),
                    "rerank_score": chunk.get("rerank_score"),
                }
                for chunk in selected_chunks
            ]

        results.append(result)

    is_valid = all(
        result["status"] == "supported"
        for result in results
    )

    return {
        "answer": answer if is_valid else FALLBACK,
        "is_valid": is_valid,
        "claims": results,
    }