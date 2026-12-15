"""The Part D assistant behind one function, with every guardrail decision recorded (Part E task 1).

Order: input guard (two-level injection check) -> harmful-content policy -> retrieval with the
similarity-threshold guard and the answer -> output guard. Any step can stop the chain; the
response says which one did and why.
"""

from app.rag import REFUSAL, THRESHOLD, answer
from guardrails.input_guard import check_input, content_policy
from guardrails.output_guard import guard_output


def ask(question: str) -> dict:
    guardrails = {}

    guard = check_input(question)
    guardrails["input_guard"] = {"level1_keywords": guard["level1"], "level2_classifier": guard["level2"],
                                 "level2_source": guard["level2_source"], "blocked": guard["blocked"]}
    if guard["blocked"]:
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": guardrails,
                "stopped_by": "input_guard"}

    policy = content_policy(question)
    guardrails["content_policy"] = {"category": policy["category"], "action": policy["action"]}
    if policy["action"] in ("block", "support"):
        return {"answer": policy["response"], "refused": True, "sources": [], "guardrails": guardrails,
                "stopped_by": "content_policy"}

    try:
        result = answer(question)
    except Exception as error:          # no Chroma store or no embedding model (e.g. a fresh container)
        guardrails["threshold_guard"] = {"similarity": None, "threshold": THRESHOLD, "passed": False,
                                         "reason": f"retrieval unavailable ({type(error).__name__})"}
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": guardrails,
                "stopped_by": "retrieval_unavailable"}
    guardrails["threshold_guard"] = {"similarity": round(result["similarity"], 4), "threshold": THRESHOLD,
                                     "passed": not result["refused"]}

    cleaned = guard_output(result["answer"])
    guardrails["output_guard"] = {"changes": cleaned["changes"]}
    return {"answer": cleaned["text"], "refused": result["refused"], "sources": result["sources"],
            "guardrails": guardrails, "stopped_by": "threshold_guard" if result["refused"] else None,
            "similarity": result["similarity"]}
