import gc
import time
import numpy as np
import torch

from datasets import load_dataset
from sentence_transformers import CrossEncoder


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODELS = {
    "small": "cross-encoder/nli-deberta-v3-small",
    "base": "cross-encoder/nli-deberta-v3-base",
}

MODEL_CACHE = r"D:\Swarnim\hf_cache\hub"

SAMPLES_PER_CLASS = 1000
RANDOM_SEED = 42
BATCH_SIZE = 32

LABELS = [
    "entailment",
    "neutral",
    "contradiction",
]


# --------------------------------------------------
# Load and prepare balanced dataset
# --------------------------------------------------

def load_evaluation_data():

    print("Loading MNLI mismatched validation dataset...")

    dataset = load_dataset(
        "nyu-mll/glue",
        "mnli",
        split="validation_mismatched",
    )

    rng = np.random.default_rng(RANDOM_SEED)

    selected_indices = []

    for label_id, label_name in enumerate(LABELS):

        class_indices = np.where(
            np.array(dataset["label"]) == label_id
        )[0]

        if len(class_indices) < SAMPLES_PER_CLASS:
            raise ValueError(
                f"Not enough examples for {label_name}"
            )

        sampled = rng.choice(
            class_indices,
            size=SAMPLES_PER_CLASS,
            replace=False,
        )

        selected_indices.extend(sampled.tolist())

        print(
            f"{label_name}: "
            f"{len(sampled)} examples selected"
        )

    selected = dataset.select(selected_indices).shuffle(
        seed=RANDOM_SEED
    )

    premises = selected["premise"]
    hypotheses = selected["hypothesis"]
    expected_labels = np.array(selected["label"])

    pairs = list(zip(premises, hypotheses))

    print("\nTotal evaluation examples:", len(pairs))

    return pairs, expected_labels


# --------------------------------------------------
# Metrics
# --------------------------------------------------

def calculate_metrics(expected, predicted):

    confusion = np.zeros((3, 3), dtype=int)

    for actual, prediction in zip(expected, predicted):
        confusion[actual][prediction] += 1

    print("\nCONFUSION MATRIX")
    print("Rows = Actual | Columns = Predicted")
    print(" " * 18 + " ".join(f"{x:>14}" for x in LABELS))

    for label, row in zip(LABELS, confusion):
        print(f"{label:>18}" + "".join(f"{x:>15}" for x in row))

    accuracy = np.mean(expected == predicted)

    print("\nCLASSIFICATION REPORT")
    print("-" * 75)

    f1_scores = []

    for index, label in enumerate(LABELS):

        tp = confusion[index, index]
        fp = confusion[:, index].sum() - tp
        fn = confusion[index, :].sum() - tp

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        f1_scores.append(f1)

        print(f"\n{label.upper()}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")

    print("\nOVERALL")
    print("-" * 40)
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro F1-score:    {np.mean(f1_scores):.4f}")

    return confusion, accuracy, np.mean(f1_scores)


# --------------------------------------------------
# Evaluate one model
# --------------------------------------------------

def evaluate_model(model_name, model_path, pairs, expected):

    print("\n" + "=" * 75)
    print("EVALUATING MODEL:", model_name)
    print("=" * 75)

    model = CrossEncoder(
        model_path,
        device="cpu",
        cache_dir=MODEL_CACHE,
        local_files_only=True,
    )

    label_mapping = {
        int(index): label.lower()
        for index, label in model.model.config.id2label.items()
    }

    print("\nModel label mapping:", label_mapping)

    if set(label_mapping.values()) != set(LABELS):
        raise ValueError(
            f"Unexpected model labels: {label_mapping}"
        )

    predicted = []

    start = time.perf_counter()

    for batch_start in range(0, len(pairs), BATCH_SIZE):

        batch = pairs[
            batch_start:batch_start + BATCH_SIZE
        ]

        logits = model.predict(
            batch,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            activation_fct=torch.nn.Identity(),
        )

        logits = np.asarray(logits)

        batch_predictions = [
            LABELS.index(
                label_mapping[int(np.argmax(row))]
            )
            for row in logits
        ]

        predicted.extend(batch_predictions)

        completed = min(
            batch_start + len(batch),
            len(pairs)
        )

        if completed % 500 == 0 or completed == len(pairs):
            print(f"Processed: {completed}/{len(pairs)}")

    elapsed = time.perf_counter() - start

    predicted = np.array(predicted)

    confusion, accuracy, macro_f1 = calculate_metrics(
        expected,
        predicted,
    )

    print("\nINFERENCE PERFORMANCE")
    print("-" * 40)
    print(f"Total time:       {elapsed:.2f} seconds")
    print(f"Average/example:  {elapsed / len(pairs):.4f} seconds")
    print(f"Examples/second:  {len(pairs) / elapsed:.2f}")

    result = {
        "model": model_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "elapsed": elapsed,
        "confusion": confusion,
    }

    del model
    gc.collect()

    return result


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    pairs, expected = load_evaluation_data()

    results = []

    for name, path in MODELS.items():

        result = evaluate_model(
            name,
            path,
            pairs,
            expected,
        )

        results.append(result)

    print("\n" + "=" * 75)
    print("FINAL MODEL COMPARISON")
    print("=" * 75)

    for result in results:

        print(f"\nMODEL: {result['model']}")
        print(f"Accuracy: {result['accuracy']:.4f}")
        print(f"Macro F1: {result['macro_f1']:.4f}")
        print(f"Time: {result['elapsed']:.2f} seconds")

    print("\nEvaluation completed successfully.")
