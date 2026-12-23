"""Small, reproducible RAG evaluation runner.

Run: python evaluation.py
Uses an LLM judge for groundedness and relevance. This is a starter evaluation,
not a substitute for human review or a statistically significant benchmark.
"""
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

from rag import chunk_text, embed_texts, retrieve_chunks, answer_question

load_dotenv()
DATASET_PATH = Path(__file__).parent / "eval_dataset.json"
OUTPUT_PATH = Path(__file__).parent / "eval_results.json"


def judge_answer(client, question, context, answer):
    prompt = f"""Evaluate this RAG answer. Return JSON only with integer scores from 1 to 5:
- groundedness: claims supported by the provided context
- relevance: answer addresses the question
- completeness: covers the key answer without unsupported additions
Also return a short string "reason".
Question: {question}
Context: {context}
Answer: {answer}
JSON schema: {{"groundedness": 1, "relevance": 1, "completeness": 1, "reason": "..."}}"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a strict evaluator. Return valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY in .env before running evaluation.py")
    client = OpenAI()
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    results = []
    for case in dataset:
        chunks = []
        for doc in case["documents"]:
            for index, part in enumerate(chunk_text(doc["text"]), start=1):
                chunks.append({"text": part, "source": doc["source"], "chunk_id": index})
        vectors = embed_texts(client, [c["text"] for c in chunks])
        retrieved = retrieve_chunks(client, case["question"], chunks, vectors, top_k=4)
        answer = answer_question(client, case["question"], retrieved)
        context = "\n\n".join(c["text"] for c in retrieved)
        scores = judge_answer(client, case["question"], context, answer)
        results.append({
            "id": case["id"], "question": case["question"], "answer": answer,
            "expected_facts": case["expected_facts"], "scores": scores,
            "retrieved_sources": [c["source"] for c in retrieved],
        })
        print(f"{case['id']}: groundedness={scores.get('groundedness')} "
              f"relevance={scores.get('relevance')} completeness={scores.get('completeness')}")
    OUTPUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if results:
        for metric in ("groundedness", "relevance", "completeness"):
            values = [r["scores"].get(metric, 0) for r in results]
            print(f"Average {metric}: {sum(values) / len(values):.2f}/5")
    print(f"Saved detailed results to {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
