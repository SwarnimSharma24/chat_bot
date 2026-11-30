import gc
import torch
import numpy as np

from sentence_transformers import CrossEncoder

MODELS = {
    "small": "cross-encoder/nli-deberta-v3-small",
    "base": "cross-encoder/nli-deberta-v3-base",
}

MODEL_CACHE = r"D:\Swarnim\hf_cache\hub"

TEST_CASES = [
    {
        "name": "Entailment",
        "premise": "A golden retriever is a dog.",
        "hypothesis": "A golden retriever is an animal.",
    },
    {
        "name": "Contradiction",
        "premise": "Python is used for web development.",
        "hypothesis": "Python is not used for web development.",
    },
    {
        "name": "Neutral: Independent facts",
        "premise": "The capital of France is Paris.",
        "hypothesis": "The capital of Japan is Tokyo.",
    },
    {
        "name": "Neutral: Different technologies",
        "premise": "Redis is an in-memory data store.",
        "hypothesis": "Python is used for machine learning.",
    },
    {
        "name": "Neutral: Missing evidence",
        "premise": "Python is commonly used for web development.",
        "hypothesis": "Python is commonly used for robotics.",
    },
]

def check_model(name, model_path):

    print("\n" + "=" * 70)
    print("MODEL:", name)
    print("=" * 70)

    cross_encoder = CrossEncoder(
        model_path,
        device="cpu",
        cache_dir=MODEL_CACHE,
        local_files_only=True,
    )

    pairs = [
        (case["premise"], case["hypothesis"])
        for case in TEST_CASES
    ]

    # Path 1: CrossEncoder prediction
    wrapper_logits = cross_encoder.predict(
        pairs,
        batch_size=4,
        show_progress_bar=False,
        activation_fct=torch.nn.Identity(),
    )

    # Path 2: Direct underlying Transformer inference
    direct_logits = []

    tokenizer = cross_encoder.tokenizer
    transformer = cross_encoder.model
    transformer.eval()

    with torch.inference_mode():

        for start in range(0, len(TEST_CASES), 4):

            batch = TEST_CASES[start:start + 4]

            premises = [case["premise"] for case in batch]
            hypotheses = [case["hypothesis"] for case in batch]

            encoded = tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )

            encoded = {
                key: value.to(transformer.device)
                for key, value in encoded.items()
            }

            output = transformer(**encoded)

            direct_logits.extend(
                output.logits.cpu().numpy()
            )

    wrapper_logits = np.asarray(wrapper_logits)
    direct_logits = np.asarray(direct_logits)

    max_difference = np.max(
        np.abs(wrapper_logits - direct_logits)
    )

    print("\nMAXIMUM LOGIT DIFFERENCE:", max_difference)

    print("\nPREDICTION COMPARISON")
    print("-" * 60)

    label_mapping = {
        int(index): label.lower()
        for index, label in transformer.config.id2label.items()
    }

    for case, wrapper, direct in zip(
        TEST_CASES,
        wrapper_logits,
        direct_logits,
    ):

        wrapper_label = label_mapping[int(np.argmax(wrapper))]
        direct_label = label_mapping[int(np.argmax(direct))]

        print("\nTEST:", case["name"])
        print("CROSSENCODER:", wrapper_label)
        print("DIRECT:", direct_label)
        print(
            "MATCH:",
            "YES" if wrapper_label == direct_label else "NO"
        )

    del cross_encoder
    gc.collect()

if __name__ == "__main__":

    for name, path in MODELS.items():
        check_model(name, path)

    print("\nInference pipeline comparison completed.")
