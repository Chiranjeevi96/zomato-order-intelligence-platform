# Part D - Support assistant: ticket triage, retrieval-augmented answers, guardrails and evaluation

_Environment: Python 3.12.10, pandas 3.1.2, scikit-learn 1.9.1, torch 2.15.0+cpu, transformers 5.27.0. Language model: Qwen/Qwen2.5-0.5B-Instruct, run locally on CPU. Every number below is printed by the script named in each section (seed 42)._

Everything in Part D runs on free local resources: no API key, account or paid service is used.

## 1. Prompt-engineered ticket triage (task 1)

Files: `prompts/triage_zero_shot.txt`, `prompts/triage_few_shot.txt`, `app/llm.py`, `app/triage.py` and `scripts/partD_triage.py`.

**Prompts.** Both prompts state a role (customer-support triage assistant for a food-delivery app), the task (assign exactly one category), the six allowed labels with a one-line meaning each, the constraints (exactly one label, no explanation or extra text) and the required output format: JSON with the single key `category`. The format line shows a placeholder, `{"category": "<one of the six labels>"}`, rather than a real label, so it does not push the model towards one class. The few-shot prompt is identical except for six worked examples, one per category, so any difference in results comes from the examples alone.

**Examples kept out of the evaluation.** The evaluation sample is `tickets.sample(100, random_state=42)`: refund 13, delivery_delay 18, food_quality 15, wrong_item 18, payment_failure 23, account 13. The 600 tickets contain only 172 distinct texts, so the same sentence can appear under several ticket IDs; absence is therefore checked by text, not by ID. Outside the sample, every category still has at least 10 distinct texts (refund 18, delivery_delay 17, food_quality 15, wrong_item 14, payment_failure 11, account 19), and the script asserts this. The examples follow a fixed rule: for each category, the unused ticket with the smallest `ticket_id`. The script reads the examples back from the prompt file and asserts one per category, none in the sample, and that they match the rule.

**Classifier.** `classify_ticket(text, prompt)` inserts the ticket into the prompt, sends it to the local model as one chat message and decodes greedily (`do_sample=False`, the temperature-0 setting), so the same ticket always gets the same answer. It reads the first `{...}` block in the reply as JSON and accepts the `category` value only if it is one of the six labels (case ignored). Anything else, including no JSON, broken JSON, a different key or an invented label, is an invalid output and counts as an error. If the model cannot be loaded, `classify_ticket` falls back to deterministic keyword rules (forced with the environment variable `ZOMATO_LLM=stub`). The fallback scores 1.00 on both prompts, but its keywords were written after reading how these tickets are phrased and it ignores the prompt, so it is an optimistic check of the fallback path, not a result. The results below are the language model's.

| Prompt | Accuracy | Invalid outputs | Time for 100 tickets (CPU) |
| --- | --- | --- | --- |
| Zero-shot | 0.85 | 0 (0%) | 247.9 s |
| Few-shot | 0.96 | 0 (0%) | 365.3 s |

| Category | Support | Zero-shot precision | Zero-shot recall | Few-shot precision | Few-shot recall |
| --- | --- | --- | --- | --- | --- |
| refund | 13 | 1.000 | 1.000 | 1.000 | 1.000 |
| delivery_delay | 18 | 0.900 | 1.000 | 0.857 | 1.000 |
| food_quality | 15 | 1.000 | 0.600 | 1.000 | 0.933 |
| wrong_item | 18 | 0.600 | 1.000 | 1.000 | 0.889 |
| payment_failure | 23 | 0.955 | 0.913 | 1.000 | 0.957 |
| account | 13 | 1.000 | 0.462 | 0.929 | 1.000 |

Zero-shot confusion matrix (rows = true category, columns = predicted):

| true \ predicted | refund | delivery_delay | food_quality | wrong_item | payment_failure | account |
| --- | --- | --- | --- | --- | --- | --- |
| refund | 13 | 0 | 0 | 0 | 0 | 0 |
| delivery_delay | 0 | 18 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 9 | 6 | 0 | 0 |
| wrong_item | 0 | 0 | 0 | 18 | 0 | 0 |
| payment_failure | 0 | 2 | 0 | 0 | 21 | 0 |
| account | 0 | 0 | 0 | 6 | 1 | 6 |

Few-shot confusion matrix (rows = true category, columns = predicted):

| true \ predicted | refund | delivery_delay | food_quality | wrong_item | payment_failure | account |
| --- | --- | --- | --- | --- | --- | --- |
| refund | 13 | 0 | 0 | 0 | 0 | 0 |
| delivery_delay | 0 | 18 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 1 | 14 | 0 | 0 | 0 |
| wrong_item | 0 | 2 | 0 | 16 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 0 | 22 | 1 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

**How the few-shot examples changed the results.** Accuracy rose from 0.85 to 0.96: the examples fixed 15 tickets and broke 4. Zero-shot's main weakness was using `wrong_item` as a catch-all. It sent 12 tickets from other classes there (6 food_quality and 6 account), which explains its `wrong_item` precision of 0.600, `account` recall of 0.462 and `food_quality` recall of 0.600. One example per class removed that pattern: `account` recall reached 1.000, `food_quality` 0.933 and `wrong_item` precision 1.000. The examples also brought new confusions. Two `wrong_item` tickets and one `food_quality` ticket moved to `delivery_delay` (its precision fell from 0.900 to 0.857), and one `payment_failure` ticket became `account`. A plausible cause is that examples pull nearby tickets towards their wording; the `delivery_delay` example itself mentions food ("food arrived after an hour"). Both prompts produced valid JSON for all 100 tickets, so the format instruction alone was enough and the gain is in classification, not formatting. The price is speed: the longer few-shot prompt took 47% longer on the CPU. Triage uses the few-shot prompt.
