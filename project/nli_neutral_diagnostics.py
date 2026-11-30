
import time
import torch

from sentence_transformers import CrossEncoder


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODELS = {
    "small": "cross-encoder/nli-deberta-v3-small",
    "base": "cross-encoder/nli-deberta-v3-base",
}

MODEL_CACHE = r"D:\Swarnim\hf_cache\hub"


# --------------------------------------------------
# Diagnostic test cases
# --------------------------------------------------

TEST_CASES = [
    # Entailment controls
    {
        "name": "Entailment: Direct",
        "premise": "A dog is an animal.",
        "hypothesis": "A dog is an animal.",
        "expected": "entailment",
    },
    {
        "name": "Entailment: Generalization",
        "premise": "A golden retriever is a dog.",
        "hypothesis": "A golden retriever is an animal.",
        "expected": "entailment",
    },

    # Contradiction controls
    {
        "name": "Contradiction: Explicit negation",
        "premise": "Python is used for web development.",
        "hypothesis": "Python is not used for web development.",
        "expected": "contradiction",
    },
    {
        "name": "Contradiction: Opposite fact",
        "premise": "The light is switched on.",
        "hypothesis": "The light is switched off.",
        "expected": "contradiction",
    },

    # Neutral: Independent facts
    {
        "name": "Neutral: Different countries",
        "premise": "The capital of France is Paris.",
        "hypothesis": "The capital of Japan is Tokyo.",
        "expected": "neutral",
    },
    {
        "name": "Neutral: Different technologies",
        "premise": "Redis is an in-memory data store.",
        "hypothesis": "Python is used for machine learning.",
        "expected": "neutral",
    },
    {
        "name": "Neutral: Different activities",
        "premise": "A woman is cooking dinner.",
        "hypothesis": "A woman is wearing a red jacket.",
        "expected": "neutral",
    },
    {
        "name": "Neutral: Different animal facts",
        "premise": "A dog is an animal.",
        "hypothesis": "A cat is an animal.",
        "expected": "neutral",
    },

    # Neutral: Missing evidence
    {
        "name": "Neutral: Unsupported additional fact",
        "premise": "Python is commonly used for web development.",
        "hypothesis": "Python is commonly used for robotics.",
        "expected": "neutral",
    },
    {
        "name": "Neutral: Different property",
        "premise": "The laptop has 16 GB of RAM.",
        "hypothesis": "The laptop has a 1 TB SSD.",
        "expected": "neutral",
    },

    # Direction reversal
    {
        "name": "Neutral: Independent facts reversed",
        "premise": "A woman is wearing a red jacket.",
        "hypothesis": "A woman is cooking dinner.",
        "expected": "neutral",
    },
    {
        "name": "Entailment: Generalization reversed",
        "premise": "A golden retriever is an animal.",
        "hypothesis": "A golden retriever is a dog.",
        "expected": "entailment",
    },
]


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate_model(model, model_name):

    label_mapping = {
        int(index): label.lower()
        for index, label in model.model.config.id2label.items()
    }

    pairs = [
        (case["premise"], case["hypothesis"])
        for case in TEST_CASES
    ]

    # Warm-up
    model.predict(pairs[:1], show_progress_bar=False)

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
    neutral_false_contradictions = 0

    print("\n" + "=" * 75)
    print("MODEL:", model_name)
    print("=" * 75)

    for case, scores in zip(TEST_CASES, probabilities):

        predicted = label_mapping[int(scores.argmax())]
        expected = case["expected"]

        passed = predicted == expected

        if passed:
            correct += 1

        if expected == "neutral" and predicted == "contradiction":
            neutral_false_contradictions += 1

        print("\nTEST:", case["name"])
        print("PREMISE:", case["premise"])
        print("HYPOTHESIS:", case["hypothesis"])
        print("EXPECTED:", expected)
        print("PREDICTED:", predicted)
        print("RESULT:", "PASS" if passed else "FAIL")

        for index, label in label_mapping.items():
            print(f"{label}: {float(scores[index]):.6f}")

    print("\nSUMMARY")
    print("-" * 50)
    print("Correct:", correct, "/", len(TEST_CASES))
    print("Accuracy:", f"{correct / len(TEST_CASES) * 100:.2f}%")
    print("Neutral false contradictions:", neutral_false_contradictions)
    print("Inference time:", f"{elapsed:.3f} seconds")


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    for model_name, model_path in MODELS.items():

        print("\nLoading:", model_name)

        model = CrossEncoder(
            model_path,
            device="cpu",
            cache_dir=MODEL_CACHE,
            local_files_only=True,
        )

        evaluate_model(model, model_name)

        del model

        import gc
        gc.collect()

    print("\nDiagnostic evaluation completed.")
