
from pprint import pprint
from rag_context import aggregate_supporting_sources


# --------------------------------------------------
# Create synthetic retrieval metadata
# --------------------------------------------------

def make_chunk(chunk_id, source="python.txt"):
    return {
        "chunk_id": chunk_id,
        "source": source,
        "score": 0.85,
        "semantic_score": 0.80,
        "keyword_score": 0.75,
        "rrf_score": 0.032,
        "rerank_score": 4.5,
    }


# --------------------------------------------------
# Create synthetic citation metadata
# --------------------------------------------------

def make_citation(chunk_id, entailment, source="python.txt"):
    return {
        "chunk_id": chunk_id,
        "source": source,
        "entailment": entailment,
    }


# --------------------------------------------------
# Simulate the validation pipeline response
# --------------------------------------------------

validation_result = {
    "claims": [
        {
            "claim": "Python supports automation.",
            "status": "supported",
            "selected_chunks": [
                make_chunk(1),
                make_chunk(5),
            ],
            "citations": [
                make_citation(1, 0.98),
                make_citation(5, 0.89),
            ],
        },
        {
            "claim": "Python helps developers.",
            "status": "supported",
            "selected_chunks": [
                make_chunk(1),
            ],
            "citations": [
                make_citation(1, 0.91),
            ],
        },
        {
            "claim": "Python cannot support automation.",
            "status": "contradicted",
            "selected_chunks": [
                make_chunk(14),
            ],
            "citations": [
                make_citation(14, 0.80),
            ],
        },
        {
            "claim": "Python supports an unknown feature.",
            "status": "unknown",
            "selected_chunks": [
                make_chunk(20),
            ],
            "citations": [
                make_citation(20, 0.78),
            ],
        },
    ]
}


# --------------------------------------------------
# Execute aggregation
# --------------------------------------------------

sources = aggregate_supporting_sources(validation_result)

print("\n--- AGGREGATED SOURCES ---")
pprint(sources)


# --------------------------------------------------
# Verify expected behavior
# --------------------------------------------------

assert len(sources) == 2, "Deduplication failed."

assert sources[0]["chunk_id"] == 1, "Sorting failed."

assert sources[0]["entailment"] == 0.98, (
    "Strongest entailment score was not preserved."
)

assert sources[1]["chunk_id"] == 5, (
    "Supporting citation was lost."
)

assert all(
    source["chunk_id"] != 14
    for source in sources
), "Contradicted claim citation was included."

assert all(
    source["chunk_id"] != 20
    for source in sources
), "Unknown claim citation was included."

assert aggregate_supporting_sources(
    {"claims": []}
) == [], "Empty validation test failed."


print("\n--- ALL CITATION AGGREGATION TESTS PASSED ---")



# --------------------------------------------------
# Additional edge-case testing
# --------------------------------------------------

# Test 1: Same chunk ID from different documents.

different_sources = {
    "claims": [
        {
            "status": "supported",
            "selected_chunks": [
                make_chunk(1, "python.txt"),
                make_chunk(1, "fastapi.txt"),
            ],
            "citations": [
                make_citation(1, 0.98, "python.txt"),
                make_citation(1, 0.91, "fastapi.txt"),
            ],
        }
    ]
}

result = aggregate_supporting_sources(
    different_sources
)

assert len(result) == 2, (
    "Chunks from different documents were merged."
)

print("PASS: Composite key isolation")


# Test 2: Citation without matching retrieval metadata.

missing_metadata = {
    "claims": [
        {
            "status": "supported",
            "selected_chunks": [
                make_chunk(1),
            ],
            "citations": [
                make_citation(99, 0.98),
            ],
        }
    ]
}

assert aggregate_supporting_sources(
    missing_metadata
) == [], "Unmatched citation was included."

print("PASS: Missing retrieval metadata")


# Test 3: Supported claim without individual citations.

combined_support = {
    "claims": [
        {
            "status": "supported",
            "selected_chunks": [
                make_chunk(1),
                make_chunk(5),
            ],
            "citations": [],
        }
    ]
}

result = aggregate_supporting_sources(
    combined_support
)

assert result == [], (
    "Unverified citations were introduced."
)

print("PASS: No fabricated citations")
print("WARNING: Supported claim has no citations")


# Test 4: Higher entailment appears later.

stronger_later = {
    "claims": [
        {
            "status": "supported",
            "selected_chunks": [make_chunk(1)],
            "citations": [make_citation(1, 0.81)],
        },
        {
            "status": "supported",
            "selected_chunks": [make_chunk(1)],
            "citations": [make_citation(1, 0.99)],
        },
    ]
}

result = aggregate_supporting_sources(
    stronger_later
)

assert len(result) == 1
assert result[0]["entailment"] == 0.99

print("PASS: Stronger citation replacement")

print("\n--- ALL EDGE-CASE TESTS PASSED ---")
