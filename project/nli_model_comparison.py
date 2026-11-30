
import gc
import time
import torch

from sentence_transformers import CrossEncoder


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SMALL_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
BASE_MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

MODEL_CACHE = r"D:\Swarnim\hf_cache\hub"

ENTAILMENT_THRESHOLD = 0.75
CONTRADICTION_THRESHOLD = 0.75
CONFIDENCE_MARGIN = 0.10


# --------------------------------------------------
# Test dataset
# --------------------------------------------------

TEST_CASES = [
    {
        "name": "Supported: Python web development",
        "premise": "Python is commonly used for web development.",
        "hypothesis": "Python is commonly used for web development.",
        "expected": "entailment",
    },
    {
        "name": "Supported: Combined evidence",
        "premise": (
            "Python is commonly used for web development. "
            "Python is also used for data analysis."
        ),
        "hypothesis": "Python is used for web development and data analysis.",
        "expected": "entailment",
    },
    {
        "name": "Supported: Dog classification",
        "premise": "A dog is an animal.",
        "hypothesis": "A dog is an animal.",
        "expected": "entailment",
    },
    {
        "name": "Contradiction: Python web development",
        "premise": "Python is commonly used for web development.",
        "hypothesis": "Python is not used for web development.",
        "expected": "contradiction",
    },
    {
        "name": "Contradiction: France capital",
        "premise": "The capital of France is Paris.",
        "hypothesis": "The capital of France is Berlin.",
        "expected": "contradiction",
    },
    {
        "name": "Contradiction: Dog classification",
        "premise": "A dog is an animal.",
        "hypothesis": "A dog is not an animal.",
        "expected": "contradiction",
    },
    {
        "name": "Neutral: Different countries",
        "premise": "The capital of France is Paris.",
        "hypothesis": "The capital of Japan is Tokyo.",
        "expected": "neutral",
    },
    {
        "name": "Neutral: Same category",
        "premise": "A dog is an animal.",
        "hypothesis": "A cat is an animal.",
        "expected": "neutral",
    },
    {
        "name": "Neutral: Unrelated technology",
        "premise": "Redis is an in-memory data structure store.",
        "hypothesis": "Python is commonly used for machine learning.",
        "expected": "neutral",
    },
    {
        "name": "Neutral: Partial support",
        "premise": "Python is commonly used for web development.",
        "hypothesis": (
            "Python is used for web development "
            "and automobile manufacturing."
        ),
        "expected": "neutral",
    },
]


# --------------------------------------------------
# Classification
# --------------------------------------------------

def classify_scores(scores, label_to_id):

    entailment = float(scores[label_to_id["entailment"]])
    contradiction = float(scores[label_to_id["contradiction"]])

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
# Model evaluation
# --------------------------------------------------

def evaluate_model(model, model_name):

    pairs = [
        (test["premise"], test["hypothesis"])
        for test in TEST_CASES
    ]

    id_to_label = {
        int(index): label.lower()
        for index, label in model.model.config.id2label.items()
    }

    label_to_id = {
        label: index
        for index, label in id_to_label.items()
    }

    print("\nModel label mapping:", label_to_id)

    # Warm-up
    model.predict(
        pairs[:1],
        show_progress_bar=False,
    )

    start = time.perf_counter()

    logits = model.predict(
        pairs,
        batch_size=4,
        show_progress_bar=False,
    )

    elapsed = time.perf_counter() - start

    probabilities = torch.softmax(
        torch.as_tensor(logits, dtype=torch.float32),
        dim=-1,
    ).cpu().numpy()

    correct = 0

    print("\n" + "#" * 75)
    print("MODEL:", model_name)
    print("#" * 75)

    for test, scores in zip(TEST_CASES, probabilities):

        raw_label = id_to_label[int(scores.argmax())]

        application_label = classify_scores(
            scores,
            label_to_id,
        )

        expected = test["expected"]
        passed = raw_label == expected

        if passed:
            correct += 1

        print("\nTEST:", test["name"])
        print("EXPECTED:", expected)
        print("RAW PREDICTION:", raw_label)
        print("APPLICATION DECISION:", application_label)
        print("RESULT:", "PASS" if passed else "FAIL")

        for index, label in id_to_label.items():
            print(f"{label}: {float(scores[index]):.6f}")

    accuracy = correct / len(TEST_CASES) * 100

    print("\n" + "-" * 60)
    print("RAW CLASSIFICATION ACCURACY:", f"{accuracy:.2f}%")
    print("TOTAL TESTS:", len(TEST_CASES))
    print("CORRECT:", correct)
    print("FAILED:", len(TEST_CASES) - correct)
    print("BATCH INFERENCE TIME:", f"{elapsed:.3f} seconds")
    print("AVERAGE PER TEST:", f"{elapsed / len(TEST_CASES):.3f} seconds")

    return accuracy


# --------------------------------------------------
# Main execution
# --------------------------------------------------

if __name__ == "__main__":

    print("Loading small model from local cache...")

    small_model = CrossEncoder(
        SMALL_MODEL_NAME,
        device="cpu",
        cache_dir=MODEL_CACHE,
        local_files_only=True,
    )

    print("Loading base model from local cache...")

    base_model = CrossEncoder(
        BASE_MODEL_NAME,
        device="cpu",
        cache_dir=MODEL_CACHE,
        local_files_only=True,
    )

    print("\nBoth models loaded successfully.")

    small_accuracy = evaluate_model(
        small_model,
        "nli-deberta-v3-small",
    )

    base_accuracy = evaluate_model(
        base_model,
        "nli-deberta-v3-base",
    )

    print("\n" + "=" * 75)
    print("FINAL MODEL COMPARISON")
    print("=" * 75)

    print(f"Small accuracy: {small_accuracy:.2f}%")
    print(f"Base accuracy:  {base_accuracy:.2f}%")

    print(
        f"Difference:     "
        f"{base_accuracy - small_accuracy:+.2f} percentage points"
    )

    del small_model
    del base_model

    gc.collect()
