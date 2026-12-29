
import re
import torch

from sentence_transformers import CrossEncoder
from atomic_claim_prototype import split_atomic_claims


# --------------------------------------------------
# Configuration
# --------------------------------------------------

FALLBACK = "I don't have enough information to answer that."

ENTAILMENT_THRESHOLD = 0.75
CONTRADICTION_THRESHOLD = 0.75
CONFIDENCE_MARGIN = 0.10

MAX_COMBINED_CONTEXT_CHARS = 4000

MIN_EVIDENCE_CHUNKS = 2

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
# Atomic claim decomposition
# --------------------------------------------------

def decompose_answer_into_atomic_claims(answer):
    """
    Split an answer into sentences and then decompose
    supported sentence structures into atomic claims.

    Ambiguous structures are preserved by the
    conservative spaCy decomposition function.
    """

    sentences = split_claims(answer)

    atomic_claims = []

    for sentence in sentences:

        decomposed = split_atomic_claims(sentence)

        if not isinstance(decomposed, list):
            raise TypeError(
                "split_atomic_claims must return a list."
            )

        if not decomposed:
            atomic_claims.append(sentence)
            continue

        for claim in decomposed:

            if not isinstance(claim, str):
                raise TypeError(
                    "Atomic claims must be strings."
                )

            claim = claim.strip()

            if claim:
                atomic_claims.append(claim)

    return atomic_claims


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
# Create an unknown verification result
# --------------------------------------------------

def _unknown_result(claim):
    """Return a consistent unknown verification result."""

    return {
        "claim": claim,
        "status": "unknown",
        "individual": {},
        "combined": {},
        "evidence": None,
        "evidence_details": [],
        "citations": [],
    }


# --------------------------------------------------
# Build traceable evidence sentence records
# --------------------------------------------------

def _build_evidence_records(selected_chunks):
    """
    Split selected chunks into sentences while
    preserving their original chunk identity.
    """

    if not isinstance(selected_chunks, list):
        raise TypeError(
            "selected_chunks must be a list."
        )

    evidence_records = []

    for chunk in selected_chunks:

        if not isinstance(chunk, dict):
            raise TypeError(
                "Each chunk must be a dictionary."
            )

        document = chunk.get("document")

        if not isinstance(document, str):
            raise ValueError(
                "Each chunk must contain a string "
                "'document' field."
            )

        sentences = split_claims(document)

        for sentence in sentences:

            evidence_records.append({
                "text": sentence,
                "chunk_id": chunk.get("chunk_id"),
                "source": chunk.get("source"),
            })

    return evidence_records


# --------------------------------------------------
# Extract individual supporting citations
# --------------------------------------------------

def _extract_supporting_citations(
    evidence_details,
    claim_status,
):
    """
    Extract unique chunk citations from individually
    supporting evidence sentences.
    """

    if claim_status != "supported":
        return []

    citations = {}

    for evidence in evidence_details:

        # Only accept individually supported evidence.
        if evidence["status"] != "supported":
            continue

        if evidence["entailment"] < ENTAILMENT_THRESHOLD:
            continue

        chunk_id = evidence.get("chunk_id")
        source = evidence.get("source")

        if chunk_id is None or not source:
            continue

        key = (source, chunk_id)

        existing = citations.get(key)

        if (
            existing is None
            or evidence["entailment"]
            > existing["entailment"]
        ):

            citations[key] = {
                "chunk_id": chunk_id,
                "source": source,
                "evidence": evidence["text"],
                "entailment": evidence["entailment"],
                "contradiction": evidence["contradiction"],
                "support_type": "individual",
            }

    return sorted(
        citations.values(),
        key=lambda item: item["entailment"],
        reverse=True,
    )


# --------------------------------------------------
# Verify one claim against retrieved evidence
# --------------------------------------------------

def verify_claim(claim, context, evidence_records=None):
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
        return _unknown_result(claim)

    requires_citations = evidence_records is not None

    
    if evidence_records is None:

        # Preserve backward compatibility.
        evidence_records = [
            {
                "text": sentence,
                "chunk_id": None,
                "source": None,
            }
            for sentence in split_claims(context)
        ]

    elif not isinstance(evidence_records, list):

        raise TypeError(
            "evidence_records must be a list."
        )

    evidence_sentences = [
        record["text"]
        for record in evidence_records
    ]

    if not evidence_sentences:
        return _unknown_result(claim)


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
    evidence_details = []

    if len(evidence_records) != len(individual_scores):
        raise RuntimeError(
            "Evidence records and NLI scores are misaligned."
        )

    for record, scores in zip(
        evidence_records,
        individual_scores,
    ):

        evidence = record["text"]

        entailment = float(
            scores[LABEL_TO_ID["entailment"]]
        )

        contradiction = float(
            scores[LABEL_TO_ID["contradiction"]]
        )

        neutral = float(
            scores[LABEL_TO_ID["neutral"]]
        )

        evidence_details.append({
            "text": evidence,
            "chunk_id": record.get("chunk_id"),
            "source": record.get("source"),
            "entailment": entailment,
            "contradiction": contradiction,
            "neutral": neutral,
            "status": _classify_scores(scores),
        })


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

    # Conflicting individual evidence produces unknown.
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


    citations = _extract_supporting_citations(
        evidence_details,
        status,
    )

    # --------------------------------------------------
    # Citation eligibility gate
    # --------------------------------------------------

    # When traceable evidence records are provided,
    # every supported claim must have a verified citation.
    if (
        requires_citations
        and status == "supported"
        and not citations
    ):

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
        "evidence_details": evidence_details,
        "citations": citations,
    }


# --------------------------------------------------
# Validate complete generated answer
# --------------------------------------------------

def validate_answer(
    answer,
    context,
    evidence_selector=None,
    top_k=2,
    query=None,
):
    """
    Validate atomic claims and reconstruct an answer
    using only supported claims.

    Processing:
    1. Split answer into sentences.
    2. Decompose sentences into atomic claims.
    3. Select evidence independently for every claim.
    4. Verify every claim using NLI.
    5. Preserve supported claims and remove the rest.

    At least two non-empty evidence chunks are required
    when evidence_selector is provided.
    """

    if not isinstance(answer, str):
        raise TypeError("answer must be a string.")

    if query is not None:

        if not isinstance(query, str):
            raise TypeError("query must be a string.")

        query = query.strip()

        if not query:
            raise ValueError(
                "query cannot be empty when provided."
            )

    # --------------------------------------------------
    # Handle empty answers
    # --------------------------------------------------

    if not answer.strip():
        return {
            "answer": FALLBACK,
            "is_valid": False,
            "is_fully_supported": False,
            "supported_claims": [],
            "removed_claims": [],
            "claims": [],
        }

    # An existing fallback answer is already safe.
    if answer.strip() == FALLBACK:
        return {
            "answer": FALLBACK,
            "is_valid": True,
            "is_fully_supported": True,
            "supported_claims": [],
            "removed_claims": [],
            "claims": [],
        }

    # --------------------------------------------------
    # Validate evidence selector configuration
    # --------------------------------------------------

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
            or top_k < MIN_EVIDENCE_CHUNKS
        ):
            raise ValueError(
                f"top_k must be at least "
                f"{MIN_EVIDENCE_CHUNKS}."
            )

    elif not isinstance(context, str):
        raise TypeError(
            "context must be a string when no "
            "evidence_selector is provided."
        )

    # --------------------------------------------------
    # Step 1: Atomic claim decomposition
    # --------------------------------------------------

    claims = decompose_answer_into_atomic_claims(
        answer
    )

    if not claims:
        return {
            "answer": FALLBACK,
            "is_valid": False,
            "is_fully_supported": False,
            "supported_claims": [],
            "removed_claims": [],
            "claims": [],
        }

    print("\n--- DEBUG: ATOMIC CLAIM DECOMPOSITION ---")

    for index, claim in enumerate(claims, start=1):
        print(f"{index}. {claim}")

    # --------------------------------------------------
    # Step 2: Verify each atomic claim independently
    # --------------------------------------------------

    results = []
    supported_claims = []
    removed_claims = []

    for claim in claims:

        selected_chunks = None

        # --------------------------------------------------
        # Select evidence for this individual claim
        # --------------------------------------------------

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

            # --------------------------------------------------
            # Minimum evidence safety check
            # --------------------------------------------------

            if len(evidence_texts) < MIN_EVIDENCE_CHUNKS:

                result = _unknown_result(claim)

                result["evidence_chunk_count"] = len(
                    evidence_texts
                )

            else:

                claim_context = "\n".join(
                    evidence_texts
                )

                evidence_records = _build_evidence_records(
                    selected_chunks
                )

                result = verify_claim(
                    claim,
                    claim_context,
                    evidence_records=evidence_records,
                )

                result["evidence_chunk_count"] = len(
                    evidence_texts
                )

        else:

            # Preserve the original text-context behavior.
            result = verify_claim(
                claim,
                context,

            )

        # --------------------------------------------------
        # Attach selected chunk metadata
        # --------------------------------------------------

        if selected_chunks is not None:

            result["selected_chunks"] = [
                {
                    "chunk_id": chunk.get("chunk_id"),
                    "source": chunk.get("source"),
                    "score": chunk.get("score"),
                    "semantic_score": chunk.get("semantic_score"),
                    "keyword_score": chunk.get("keyword_score"),
                    "rrf_score": chunk.get("rrf_score"),
                    "rerank_score": chunk.get("rerank_score"),
                }
                for chunk in selected_chunks
            ]

        results.append(result)

        # --------------------------------------------------
        # Option B: Preserve supported claims only
        # --------------------------------------------------

        if result["status"] == "supported":

            supported_claims.append(claim)

        else:

            removed_claims.append({
                "claim": claim,
                "status": result["status"],
            })

    # --------------------------------------------------
    # Step 3: Reconstruct final answer
    # --------------------------------------------------

    final_answer = (
        " ".join(supported_claims)
        if supported_claims
        else FALLBACK
    )

    is_fully_supported = (
        len(supported_claims) == len(claims)
    )

    # --------------------------------------------------
    # Step 4: Return complete validation report
    # --------------------------------------------------

    return {
        "answer": final_answer,
        "is_valid": bool(supported_claims),
        "is_fully_supported": is_fully_supported,
        "supported_claims": supported_claims,
        "removed_claims": removed_claims,
        "claims": results,
    }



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
