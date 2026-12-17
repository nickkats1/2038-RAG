import re
from collections import Counter
from collections.abc import Callable
from statistics import fmean

from langchain_core.documents import Document

from src.metrics.gold import golden
from src.metrics.retrieval import ndcg_at_k, recall_at_k, reciprocal_rank


def evaluate_retrieval(
    retrieve: Callable[[str, int], list[Document]], k: int = 6, name: str = ""
) -> dict[str, float]:
    """Score a retriever against the gold pages. `retrieve(query, k)` returns Documents."""
    rows = []
    for item in golden["queries"]:
        relevant = {page for page, label in item["labels"].items() if label > 0}
        docs = retrieve(item["query_text"], k)
        pages = list(dict.fromkeys(f"page_{doc.metadata['page']}" for doc in docs))
        relevance = [float(page in relevant) for page in pages]
        row = {
            "recall": recall_at_k(pages, relevant, k),
            "mrr": reciprocal_rank(pages, relevant),
            "ndcg": ndcg_at_k(relevance, k, n_relevant=len(relevant)),
        }
        rows.append(row)
        print(
            f"[{item['query_id']}] Recall@{k}={row['recall']:.2f} | "
            f"RR={row['mrr']:.2f} | NDCG={row['ndcg']:.2f}"
        )

    summary = {metric: fmean(row[metric] for row in rows) for metric in rows[0]}
    print(f"\n{name} @ {k} chunks ({len(rows)} queries)")
    print(f"  Mean Recall@{k}: {summary['recall']:.3f}")
    print(f"  MRR@{k}:         {summary['mrr']:.3f}")
    print(f"  Mean NDCG@{k}:   {summary['ndcg']:.3f}")
    return summary


def answer_questions(
    retrieve: Callable[[str, int], list[Document]],
    generate: Callable[..., str],
    k: int = 6,
) -> list[dict]:
    """Retrieve and answer every gold question once."""
    answers = []
    for item in golden["queries"]:
        question = item["query_text"]
        context_chunks = [doc.page_content for doc in retrieve(question, k)]
        answer = generate(query=question, context_chunks=context_chunks)
        answers.append({
            "query_id": item["query_id"],
            "question": question,
            "reference": item["reference_answer"],
            "context": "\n".join(context_chunks),
            "answer": answer,
        })
        print(f"[{item['query_id']}] {question}")
        print(f"  Answer: {answer} (Ref: {item['reference_answer']})")
    return answers


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [word for word in words if word not in {"a", "an", "the"}]


def token_f1(answer: str, reference: str) -> float:
    predicted, expected = _tokens(answer), _tokens(reference)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    return 2 * overlap / (len(predicted) + len(expected)) if overlap else 0.0


def evaluate_generation(answers: list[dict], name: str = "") -> dict[str, float]:
    """Score answers with token F1 and the LLM judge."""
    # Imported here because src.metrics.generation builds the Gemini client on import,
    # and retrieval scoring should not need an API key.
    from src.metrics.generation import (
        evaluate_faithfulness,
        evaluate_relevance,
        hallucination_rate,
    )

    if not answers:
        raise ValueError("`answers` is empty. Run the generation cell first.")

    f1_scores, faithfulness, relevance = [], [], []
    unknown = 0
    for row in answers:
        f1 = token_f1(row["answer"], row["reference"])
        f1_scores.append(f1)
        print(f"[{row['query_id']}] F1={f1:.3f} | Ref={row['reference']} | Pred={row['answer']}")
        if row["answer"].lower().startswith("i do not know"):
            unknown += 1
            continue
        try:
            faithful = evaluate_faithfulness(row["answer"], row["context"])
            relevant = evaluate_relevance(row["question"], row["answer"])
        except Exception as exc:
            print(f"  [judge skipped for {row['query_id']}]: {exc}")
            continue
        faithfulness.append(faithful)
        relevance.append(relevant)

    summary = {"token_f1": fmean(f1_scores), "unknown": unknown, "judged": len(faithfulness)}
    if faithfulness:
        summary["faithfulness"] = fmean(r["score"] for r in faithfulness)
        summary["relevance"] = fmean(r["score"] for r in relevance)
        summary["hallucination_rate"] = hallucination_rate(faithfulness)

    print(f"\n{name} ({len(answers)} questions)")
    for metric, value in summary.items():
        print(f"  {metric}: {value:.3f}" if isinstance(value, float) else f"  {metric}: {value}")
    return summary
