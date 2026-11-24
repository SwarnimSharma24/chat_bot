
import time
import statistics

from faiss_text import hybrid_search, model, index, documents


# --------------------------------------------------
# 1. SOURCE EXTRACTION
# --------------------------------------------------

def extract_sources(search_results):
    required_result = []

    for docs in search_results:
        required_result.append(
            {
                "chunk_id": docs["chunk_id"],
                "source": docs["source"],
                "score": docs["score"],
                "semantic_score": docs.get("semantic_score"),
                "keyword_score": docs.get("keyword_score"),
                "rrf_score": docs.get("rrf_score"),
                "rerank_score": docs.get("rerank_score"),
            }
        )

    return required_result


# --------------------------------------------------
# 2. EVALUATION METRICS
# --------------------------------------------------

def reciprocal_rank(retrieved_ids, relevant_ids, k=3):
    """Calculate Reciprocal Rank at K."""

    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0


def precision_at_k(retrieved_ids, relevant_ids, k=3):
    """Calculate Precision at K."""

    top_k_ids = retrieved_ids[:k]

    if not top_k_ids:
        return 0.0

    relevant_count = sum(
        1 for chunk_id in top_k_ids
        if chunk_id in relevant_ids
    )

    return relevant_count / k


def recall_at_k(retrieved_ids, relevant_ids, k=3):
    """Calculate Recall at K."""

    if not relevant_ids:
        return 0.0

    top_k_ids = retrieved_ids[:k]

    relevant_count = sum(
        1 for chunk_id in top_k_ids
        if chunk_id in relevant_ids
    )

    return relevant_count / len(relevant_ids)


def evaluate_ranking(retrieved_ids, relevant_ids, k=3):
    """Calculate all retrieval metrics."""

    return {
        "mrr": reciprocal_rank(retrieved_ids, relevant_ids, k),
        "precision": precision_at_k(retrieved_ids, relevant_ids, k),
        "recall": recall_at_k(retrieved_ids, relevant_ids, k),
    }


# --------------------------------------------------
# 3. SHARED EVALUATION DATASET
# --------------------------------------------------

def get_evaluation_dataset():
    """Return the shared 12-question evaluation dataset."""

    return [

        # 1. RAG fundamentals
        {
            "question": "What is RAG?",
            "relevant_ids": [23, 24],
            "reference_answer": (
                "RAG stands for Retrieval-Augmented Generation. "
                "It retrieves relevant information from an external "
                "knowledge source and provides that context to a "
                "language model to help generate an answer."
            ),
            "answerable": True,
        },

        # 2. Generic RAG pipeline
        {
            "question": "How does a RAG pipeline work?",
            "relevant_ids": [25],
            "reference_answer": (
                "A typical RAG pipeline converts documents into embeddings, "
                "stores them in a vector index, embeds the user's question, "
                "retrieves similar documents, builds context, and sends "
                "the question and context to a language model."
            ),
            "answerable": True,
        },

        # 3. Our chatbot's complete pipeline
        {
            "question": (
                "How does our chatbot process a question from "
                "document ingestion to answer generation?"
            ),
            "relevant_ids": [49, 50, 51],
            "reference_answer": (
                "Our chatbot loads documents from documents.json, "
                "splits them into chunks, converts the chunks into "
                "embeddings using all-MiniLM-L6-v2, and stores the "
                "vectors in FAISS. When a user asks a question, "
                "the chatbot embeds the question, retrieves relevant "
                "chunks using FAISS, builds a context, and sends "
                "the context with the question to the locally running "
                "Llama 3.2 model through Ollama."
            ),
            "answerable": True,
        },

        # 4. FAISS
        {
            "question": "What is FAISS?",
            "relevant_ids": [30],
            "reference_answer": (
                "FAISS stands for Facebook AI Similarity Search. "
                "It is a library used for efficient similarity search "
                "and clustering of dense vectors."
            ),
            "answerable": True,
        },

        # 5. Semantic search
        {
            "question": "What is semantic search?",
            "relevant_ids": [28],
            "reference_answer": (
                "Semantic search finds information based on meaning "
                "rather than relying only on exact keyword matches."
            ),
            "answerable": True,
        },

        # 6. Embeddings
        {
            "question": "What are embeddings?",
            "relevant_ids": [27],
            "reference_answer": (
                "Embeddings are numerical vector representations of text "
                "that capture aspects of its semantic meaning."
            ),
            "answerable": True,
        },

        # 7. Sentence Transformers
        {
            "question": "What is Sentence Transformers used for?",
            "relevant_ids": [31, 32],
            "reference_answer": (
                "Sentence Transformers is a Python library that creates "
                "sentence and text embeddings for semantic similarity "
                "and information retrieval. In our chatbot, it converts "
                "documents and user questions into embedding vectors."
            ),
            "answerable": True,
        },

        # 8. Chunking
        {
            "question": "What is the purpose of chunking?",
            "relevant_ids": [40],
            "reference_answer": (
                "Chunking splits long documents into smaller pieces "
                "so that relevant sections can be retrieved independently."
            ),
            "answerable": True,
        },

        # 9. Chatbot retrieval
        {
            "question": "How does our chatbot retrieve relevant information?",
            "relevant_ids": [31, 49, 50],
            "reference_answer": (
                "Our chatbot converts documents and user questions into "
                "embeddings using Sentence Transformers. It stores document "
                "vectors in FAISS and uses FAISS similarity search to "
                "retrieve relevant chunks for a user's question."
            ),
            "answerable": True,
        },

        # 10. Ollama
        {
            "question": "What is Ollama?",
            "relevant_ids": [19],
            "reference_answer": (
                "Ollama is a tool that allows developers to download "
                "and run supported large language models locally."
            ),
            "answerable": True,
        },

        # 11. Unanswerable: no supporting information in the KB
        {
            "question": (
                "What is the exact training dataset used to train Llama 3.2?"
            ),
            "relevant_ids": [],
            "reference_answer": (
                "The knowledge base does not contain information "
                "about the exact training dataset used for Llama 3.2."
            ),
            "answerable": False,
        },

        # 12. Unanswerable: no supporting information in the KB
        {
            "question": "What is the monthly subscription price of Ollama?",
            "relevant_ids": [],
            "reference_answer": (
                "The knowledge base does not contain information "
                "about a monthly subscription price for Ollama."
            ),
            "answerable": False,
        },
    ]


# --------------------------------------------------
# 4. RETRIEVAL EVALUATION
# --------------------------------------------------

def run_retrieval_evaluation():

    # Local import avoids circular import with rag_context.py.
    from rag_context import rerank_documents

    # --------------------------------------------------
    # 4.1 EVALUATION DATASET
    # --------------------------------------------------

    evaluation_dataset = get_evaluation_dataset()

    # --------------------------------------------------
    # 4.2 EXPERIMENT CONFIGURATION
    # --------------------------------------------------

    TOP_K = 3
    REPETITIONS = 10

    CANDIDATE_K_VALUES = [10, 15, 20]

    # Retrieval metrics are meaningful only for answerable questions.
    retrieval_dataset = [
        item
        for item in evaluation_dataset
        if item["answerable"]
    ]

    # All questions will be used in the generation evaluation stage.
    generation_dataset = evaluation_dataset

    print("\n========== EVALUATION DATASET ==========")
    print("Total questions:", len(evaluation_dataset))
    print("Retrieval questions:", len(retrieval_dataset))
    print("Generation questions:", len(generation_dataset))
    print("========================================")

    experiment_results = {}

    # --------------------------------------------------
    # 4.3 INITIALIZE EXPERIMENTS
    # --------------------------------------------------

    for candidate_k in CANDIDATE_K_VALUES:

        experiment_results[candidate_k] = {
            "baseline_metrics": [],
            "reranked_metrics": [],
            "candidate_recalls": [],
            "hybrid_times": [],
            "reranker_times": [],
            "total_times": [],
        }

    # --------------------------------------------------
    # 4.4 WARM-UP
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("WARMING UP RETRIEVAL AND CROSS-ENCODER")
    print("=" * 75)

    for candidate_k in CANDIDATE_K_VALUES:

        warmup_candidates = hybrid_search(
            "What is RAG?",
            model,
            index,
            documents,
            top_k=TOP_K,
            candidate_k=candidate_k,
            rrf_k=60,
            min_semantic_score=0.30,
            semantic_weight=3.0,
            keyword_weight=1.0,
            return_all_candidates=True,
        )

        rerank_documents(
            "What is RAG?",
            warmup_candidates,
            top_k=TOP_K,
        )

        print(f"Warm-up complete for candidate_k={candidate_k}")

    # --------------------------------------------------
    # 4.5 RUN EXPERIMENTS
    # --------------------------------------------------

    for candidate_k in CANDIDATE_K_VALUES:

        print("\n\n" + "#" * 75)
        print(f"EXPERIMENT: candidate_k = {candidate_k}")
        print("#" * 75)

        results = experiment_results[candidate_k]

        for item in retrieval_dataset:

            question = item["question"]
            relevant_ids = set(item["relevant_ids"])

            print("\n" + "-" * 75)
            print("QUESTION:", question)
            print("RELEVANT IDS:", sorted(relevant_ids))

            query_hybrid_times = []
            query_reranker_times = []
            query_total_times = []

            candidates = None
            baseline_results = None
            reranked_results = None

            # --------------------------------------------------
            # 4.6 REPEATED MEASUREMENTS
            # --------------------------------------------------

            for repetition in range(REPETITIONS):

                # Stage 1: Hybrid retrieval.
                start = time.perf_counter()

                candidates = hybrid_search(
                    question,
                    model,
                    index,
                    documents,
                    top_k=TOP_K,
                    candidate_k=candidate_k,
                    rrf_k=60,
                    min_semantic_score=0.30,
                    semantic_weight=3.0,
                    keyword_weight=1.0,
                    return_all_candidates=True,
                )

                hybrid_time = time.perf_counter() - start

                # Baseline: RRF ranking.
                baseline_results = sorted(
                    candidates,
                    key=lambda result: result["rrf_score"],
                    reverse=True,
                )[:TOP_K]

                # Stage 2: Cross-Encoder reranking.
                start = time.perf_counter()

                reranked_results = rerank_documents(
                    question,
                    candidates,
                    top_k=TOP_K,
                )

                reranker_time = time.perf_counter() - start

                query_hybrid_times.append(hybrid_time)
                query_reranker_times.append(reranker_time)

                query_total_times.append(
                    hybrid_time + reranker_time
                )

            # --------------------------------------------------
            # 4.7 CANDIDATE COVERAGE
            # --------------------------------------------------

            candidate_ids = [
                result["chunk_id"]
                for result in candidates
            ]

            candidate_id_set = set(candidate_ids)

            covered_relevant_ids = candidate_id_set & relevant_ids

            missing_relevant_ids = relevant_ids - candidate_id_set

            candidate_recall = (
                len(covered_relevant_ids) / len(relevant_ids)
            )

            results["candidate_recalls"].append(candidate_recall)

            print("\n--- CANDIDATE COVERAGE ---")
            print("Total unique candidates:", len(candidate_ids))
            print("Candidate IDs:", candidate_ids)

            print(
                "Relevant candidates found:",
                sorted(covered_relevant_ids),
            )

            print(
                "Missing relevant candidates:",
                sorted(missing_relevant_ids),
            )

            print(f"Candidate Recall: {candidate_recall:.4f}")

            # --------------------------------------------------
            # 4.8 FINAL RANKING METRICS
            # --------------------------------------------------

            baseline_ids = [
                result["chunk_id"]
                for result in baseline_results
            ]

            reranked_ids = [
                result["chunk_id"]
                for result in reranked_results
            ]

            baseline_score = evaluate_ranking(
                baseline_ids,
                relevant_ids,
                TOP_K,
            )

            reranked_score = evaluate_ranking(
                reranked_ids,
                relevant_ids,
                TOP_K,
            )

            results["baseline_metrics"].append(baseline_score)
            results["reranked_metrics"].append(reranked_score)

            print("\n--- BASELINE RRF ---")
            print("Retrieved IDs:", baseline_ids)
            print("Metrics:", baseline_score)

            print("\n--- CROSS-ENCODER ---")
            print("Retrieved IDs:", reranked_ids)
            print("Metrics:", reranked_score)

            # --------------------------------------------------
            # 4.9 LATENCY
            # --------------------------------------------------

            median_hybrid = statistics.median(query_hybrid_times)
            median_reranker = statistics.median(query_reranker_times)
            median_total = statistics.median(query_total_times)

            results["hybrid_times"].append(median_hybrid)
            results["reranker_times"].append(median_reranker)
            results["total_times"].append(median_total)

            print("\n--- MEDIAN LATENCY ---")

            print(f"Hybrid retrieval: {median_hybrid * 1000:.2f} ms")
            print(f"Cross-Encoder: {median_reranker * 1000:.2f} ms")
            print(f"Total pipeline: {median_total * 1000:.2f} ms")

    # --------------------------------------------------
    # 4.10 AGGREGATE METRICS
    # --------------------------------------------------

    def average_metric(metric_results, metric):

        return statistics.mean(
            result[metric]
            for result in metric_results
        )

    # --------------------------------------------------
    # 4.11 FINAL COMPARISON
    # --------------------------------------------------

    print("\n\n" + "=" * 85)
    print("FINAL CANDIDATE POOL COMPARISON")
    print("=" * 85)

    for candidate_k in CANDIDATE_K_VALUES:

        results = experiment_results[candidate_k]

        candidate_recall = statistics.mean(
            results["candidate_recalls"]
        )

        baseline_mrr = average_metric(
            results["baseline_metrics"],
            "mrr",
        )

        reranked_mrr = average_metric(
            results["reranked_metrics"],
            "mrr",
        )

        baseline_precision = average_metric(
            results["baseline_metrics"],
            "precision",
        )

        reranked_precision = average_metric(
            results["reranked_metrics"],
            "precision",
        )

        baseline_recall = average_metric(
            results["baseline_metrics"],
            "recall",
        )

        reranked_recall = average_metric(
            results["reranked_metrics"],
            "recall",
        )

        median_hybrid = statistics.median(
            results["hybrid_times"]
        )

        median_reranker = statistics.median(
            results["reranker_times"]
        )

        median_total = statistics.median(
            results["total_times"]
        )

        print("\n" + "-" * 85)
        print(f"CANDIDATE K = {candidate_k}")
        print("-" * 85)

        print(f"Candidate Recall: {candidate_recall:.4f}")

        print("\nBASELINE RRF")
        print(f"MRR@{TOP_K}: {baseline_mrr:.4f}")
        print(f"Precision@{TOP_K}: {baseline_precision:.4f}")
        print(f"Recall@{TOP_K}: {baseline_recall:.4f}")

        print("\nCROSS-ENCODER")
        print(f"MRR@{TOP_K}: {reranked_mrr:.4f}")
        print(f"Precision@{TOP_K}: {reranked_precision:.4f}")
        print(f"Recall@{TOP_K}: {reranked_recall:.4f}")

        print("\nMEDIAN LATENCY")
        print(f"Hybrid: {median_hybrid * 1000:.2f} ms")
        print(f"Reranker: {median_reranker * 1000:.2f} ms")
        print(f"Total: {median_total * 1000:.2f} ms")

    # --------------------------------------------------
    # 4.12 COMPARISON TABLE
    # --------------------------------------------------

    print("\n\n" + "=" * 110)
    print("EXPERIMENT COMPARISON TABLE")
    print("=" * 110)

    print(
        f"{'K':<8}"
        f"{'Cand Recall':<15}"
        f"{'Base MRR':<13}"
        f"{'Rerank MRR':<14}"
        f"{'Base Recall':<14}"
        f"{'Rerank Recall':<16}"
        f"{'Total ms':<12}"
    )

    print("-" * 110)

    for candidate_k in CANDIDATE_K_VALUES:

        results = experiment_results[candidate_k]

        print(
            f"{candidate_k:<8}"
            f"{statistics.mean(results['candidate_recalls']):<15.4f}"
            f"{average_metric(results['baseline_metrics'], 'mrr'):<13.4f}"
            f"{average_metric(results['reranked_metrics'], 'mrr'):<14.4f}"
            f"{average_metric(results['baseline_metrics'], 'recall'):<14.4f}"
            f"{average_metric(results['reranked_metrics'], 'recall'):<16.4f}"
            f"{statistics.median(results['total_times']) * 1000:<12.2f}"
        )

    print("\nRetrieval evaluation completed.")
    print("Generation evaluation is not implemented yet.")


# --------------------------------------------------
# 5. GENERATION EVALUATION
# --------------------------------------------------

def run_generation_evaluation():

    # Local imports avoid circular import problems.
    from rag_context import ask_chatbot, FALLBACK
    from llm_service import (
        InferenceBusyError,
        OllamaUnavailableError,
    )

    evaluation_dataset = get_evaluation_dataset()
    generation_results = []

    print("\n" + "=" * 85)
    print("STAGE 2: GENERATION EVALUATION")
    print("=" * 85)

    print("Total questions:", len(evaluation_dataset))
    print(
        "Answerable questions:",
        sum(1 for item in evaluation_dataset if item["answerable"]),
    )
    print(
        "Unanswerable questions:",
        sum(1 for item in evaluation_dataset if not item["answerable"]),
    )
    print("=" * 85)

    for question_number, item in enumerate(evaluation_dataset, start=1):

        question = item["question"]
        expected_answerable = item["answerable"]
        reference_answer = item["reference_answer"]

        print("\n" + "#" * 85)
        print(f"QUESTION {question_number}/{len(evaluation_dataset)}")
        print("#" * 85)
        print("Question:", question)
        print("Expected answerable:", expected_answerable)

        start_time = time.perf_counter()

        try:
            # Execute the actual RAG pipeline, including Redis-controlled inference.
            result = ask_chatbot(question)
            latency = time.perf_counter() - start_time

            generated_answer = result.get("answer", "")
            sources = result.get("sources", [])

            source_ids = [
                source["chunk_id"]
                for source in sources
                if "chunk_id" in source
            ]

            actual_abstention = (
                isinstance(generated_answer, str)
                and generated_answer.strip() == FALLBACK
            )
            expected_abstention = not expected_answerable
            abstention_correct = (
                actual_abstention == expected_abstention
            )

            evaluation_result = {
                "question": question,
                "reference_answer": reference_answer,
                "generated_answer": generated_answer,
                "expected_answerable": expected_answerable,
                "actual_abstention": actual_abstention,
                "abstention_correct": abstention_correct,
                "source_chunk_ids": source_ids,
                "latency_seconds": round(latency, 3),
                "status": "success",
            }

            print("\n--- REFERENCE ANSWER ---")
            print(reference_answer)
            print("\n--- GENERATED ANSWER ---")
            print(generated_answer)
            print("\n--- RETRIEVED SOURCE CHUNK IDS ---")
            print(source_ids)
            print("\n--- ABSTENTION CHECK ---")
            print("Expected abstention:", expected_abstention)
            print("Actual abstention:", actual_abstention)
            print("Correct decision:", abstention_correct)
            print("\n--- END-TO-END LATENCY ---")
            print(f"{latency:.3f} seconds")
            print("\nStatus: SUCCESS")

        except InferenceBusyError as error:
            latency = time.perf_counter() - start_time
            evaluation_result = {
                "question": question,
                "reference_answer": reference_answer,
                "generated_answer": None,
                "expected_answerable": expected_answerable,
                "actual_abstention": None,
                "abstention_correct": None,
                "source_chunk_ids": [],
                "latency_seconds": round(latency, 3),
                "status": "inference_busy",
                "error": str(error),
            }
            print("\nStatus: INFERENCE BUSY")
            print("Error:", error)

        except OllamaUnavailableError as error:
            latency = time.perf_counter() - start_time
            evaluation_result = {
                "question": question,
                "reference_answer": reference_answer,
                "generated_answer": None,
                "expected_answerable": expected_answerable,
                "actual_abstention": None,
                "abstention_correct": None,
                "source_chunk_ids": [],
                "latency_seconds": round(latency, 3),
                "status": "ollama_unavailable",
                "error": str(error),
            }
            print("\nStatus: OLLAMA UNAVAILABLE")
            print("Error:", error)

        except Exception as error:
            latency = time.perf_counter() - start_time
            evaluation_result = {
                "question": question,
                "reference_answer": reference_answer,
                "generated_answer": None,
                "expected_answerable": expected_answerable,
                "actual_abstention": None,
                "abstention_correct": None,
                "source_chunk_ids": [],
                "latency_seconds": round(latency, 3),
                "status": "error",
                "error": repr(error),
            }
            print("\nStatus: ERROR")
            print("Error:", repr(error))

        generation_results.append(evaluation_result)

    # --------------------------------------------------
    # 5.1 GENERATION EVALUATION SUMMARY
    # --------------------------------------------------

    successful_results = [
        result for result in generation_results
        if result["status"] == "success"
    ]
    failed_results = [
        result for result in generation_results
        if result["status"] != "success"
    ]

    print("\n\n" + "=" * 95)
    print("STAGE 2: GENERATION EVALUATION SUMMARY")
    print("=" * 95)
    print("Total questions:", len(generation_results))
    print("Successful evaluations:", len(successful_results))
    print("Infrastructure/errors:", len(failed_results))

    if successful_results:
        correct_abstentions = sum(
            1 for result in successful_results
            if result["abstention_correct"]
        )
        abstention_accuracy = (
            correct_abstentions / len(successful_results)
        )
        average_latency = statistics.mean(
            result["latency_seconds"]
            for result in successful_results
        )

        print(
            "Correct abstention decisions:",
            f"{correct_abstentions}/{len(successful_results)}",
        )
        print(
            f"Abstention decision accuracy: {abstention_accuracy:.4f}"
        )
        print(
            f"Average end-to-end latency: {average_latency:.3f} seconds"
        )
    else:
        print("No successful evaluations to summarize.")

    print("\n--- FAILED QUESTIONS ---")
    if failed_results:
        for result in failed_results:
            print(
                f"{result['question']} -> {result['status']}: "
                f"{result.get('error', '')}"
            )
    else:
        print("None")

    print("\nStage 2 generation evaluation completed.")
    return generation_results


# --------------------------------------------------
# 6. SCRIPT ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    run_retrieval_evaluation()
