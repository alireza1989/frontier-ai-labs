# Same as solution/step3.py: nothing to write in this file.
"""Step 3: the memory baseline. Put the handbook behind BM25 and answer with no weight change.

Run with ./run.sh step3 (about 1 minute). Writes step3_retrieval.json.

For each of the 200 held-out questions, BM25 finds the 3 handbook sentences that best match
it, and the untouched Qwen3-0.6B reads them and answers. Three numbers: how often the
sentence that holds the answer is among the 3 (retrieval), how often the model is right with
those 3 in front of it, and how often it is right when given only the right sentence (the
ceiling for a model that reads well). If the first is far below 100%, retrieval is at fault; if
the first is high and the second is low, the model's reading is.
"""

from __future__ import annotations

from flab import results_dir, write_result

from . import handbook, modelio
from .modelio import chat_prompt, generate
from .retrieval import BM25
from .shared import SMALL, handbook_data

OUT = results_dir(__package__)
K = 3


def rag_prompt(tokenizer, excerpts: list[str], question: str) -> str:
    text = "Answer the question using only these handbook excerpts.\n\n"
    text += "\n".join(f"- {e}" for e in excerpts) + f"\n\nQuestion: {question}\nAnswer briefly."
    return chat_prompt(tokenizer, text)


def main() -> None:
    data = handbook_data()
    facts, test = data["facts"], data["test_qa"][: 20 if SMALL else None]
    docs = [" ".join(f.statements) for f in facts]
    index = BM25(docs)
    tops = [index.top(q.question, K) for q in test]
    hit1 = sum(t[0] == q.fact_id for t, q in zip(tops, test, strict=True)) / len(test)
    hitk = sum(q.fact_id in t for t, q in zip(tops, test, strict=True)) / len(test)
    model, tokenizer = modelio.load(modelio.fetch_model())
    rag = [
        rag_prompt(tokenizer, [docs[i] for i in t], q.question)
        for t, q in zip(tops, test, strict=True)
    ]
    oracle = [rag_prompt(tokenizer, [docs[q.fact_id]], q.question) for q in test]
    rag_replies = generate(model, tokenizer, rag, 40)
    oracle_replies = generate(model, tokenizer, oracle, 40)

    def acc(replies: list[str]) -> float:
        right = [handbook.is_correct(r, q.answer) for r, q in zip(replies, test, strict=True)]
        return sum(right) / len(test)

    result = {
        "questions": len(test),
        "excerpts_per_question": K,
        "retrieval_hit_at_1": hit1,
        "retrieval_hit_at_3": hitk,
        "accuracy_with_retrieved_excerpts": acc(rag_replies),
        "accuracy_with_only_the_right_sentence": acc(oracle_replies),
        "wrong_while_right_sentence_retrieved": [
            {"question": q.question, "answer": q.answer, "reply": r}
            for q, t, r in zip(test, tops, rag_replies, strict=True)
            if q.fact_id in t and not handbook.is_correct(r, q.answer)
        ][:10],
    }
    for k, v in result.items():
        if isinstance(v, float):
            print(f"{k}: {v:.3f}")
    print(f"wrote {write_result(OUT / 'step3_retrieval.json', result)}")


if __name__ == "__main__":
    main()
