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

## 2. Retrieval index (task 2)

Files: `app/retrieval.py` and `scripts/partD_build_index.py`.

**Chunking.** A recursive character splitter (chunk size 300, overlap 50) tries the largest separator first (paragraph, line, sentence, word, character) and merges pieces back up to the chunk size, carrying 50 characters into the next chunk. Every chunk keeps its `doc_id`, and the string that is embedded and indexed is `<doc_id>: <text>`, so questions quoting a policy ID can match it. The longest policy text is 130 characters and the longest indexed string is 142 characters (both ZPOL-RF-02), well below 300, so all 18 documents stay single chunks; the script asserts 18 chunks, one per `doc_id`. Splitting such short policies would only cut sentences apart, so no smaller chunk size is needed.

**Embeddings and store.** The same model, `sentence-transformers/all-MiniLM-L6-v2`, embeds documents and questions with normalised output. The script asserts that every vector has the model's dimension (384) and unit length within 1e-6. Vectors go into a persistent ChromaDB collection `help_center` created with `hnsw:space = cosine`; Chroma's default would be squared Euclidean distance. Chroma returns a distance, and similarity = 1 - distance. Each chunk carries the metadata `doc_id` and `category`, the letters after `ZPOL-` (AC, DL, GC, PR, PY, QL, RF, RP, SF). The collection count is 18. The store lives in `chroma_store/`, which is gitignored; `python scripts/partD_build_index.py` deletes and rebuilds it.

Demo query "My order arrived very late, will I get any compensation?" (top three by cosine similarity):

| Rank | doc_id | Distance | Similarity | Text |
| --- | --- | --- | --- | --- |
| 1 | ZPOL-RF-01 | 0.5403 | 0.4597 | Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |
| 2 | ZPOL-QL-01 | 0.5757 | 0.4243 | Food quality complaints must be raised within 2 hours of delivery with a written description of the problem. |
| 3 | ZPOL-RF-02 | 0.5825 | 0.4175 | An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |

The same question filtered to `category = "RF"` returns ZPOL-RF-01 (0.5403), ZPOL-RF-02 (0.5825) and ZPOL-RF-03 (0.6230), showing the metadata filter works. The unfiltered result is also an early warning: the policy that actually answers a late delivery, ZPOL-DL-01 ("delay credit"), is not in the top three, because the question's word "compensation" sits closer to refunds in embedding space. Section 3 measures this vocabulary-mismatch problem properly.

## 3. Retrieval strategies and measurement (task 3)

File: `scripts/partD_retrieval_eval.py`. Four retrievers, each returning its top 10:

- **dense:** cosine similarity of the question embedding against the Chroma index.
- **bm25:** `BM25Okapi` from rank-bm25 (term frequency, inverse document frequency and length normalisation) on the tokeniser `re.findall(r"[a-z0-9]+", text.lower())` with a short stopword list removed; the query keeps all its other terms. Only documents with a positive score are candidates, so a question that shares no words with any policy gets an empty list.
- **hybrid:** reciprocal-rank fusion of the dense and BM25 top 10, score = sum of 1 / (60 + rank) with 1-based ranks (k = 60).
- **rerank:** the hybrid top 10 re-scored by the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, which reads the question and each policy together.

Rank of the expected document in each retriever's top 10 ("-" = not in the top 10):

| # | Question | Expected | dense | bm25 | hybrid | rerank |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | - | 3 | 8 |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | - | 8 | 7 |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 1 | 1 | 1 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | 1 | - | 1 | 1 |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | - | 1 | 1 |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | - | 1 | 1 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 3 | 1 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 1 | 1 | 1 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

Hit Rate@3 is the share of questions whose expected document is in the top three; MRR is the mean of 1 / rank, with 0 for a miss.

| Retriever | Hit Rate@3 | MRR | Hits@3 (of 16) | Not in top 10 |
| --- | --- | --- | --- | --- |
| dense | 0.8125 | 0.8104 | 13 | 0 |
| bm25 | 0.6875 | 0.6458 | 11 | 5 |
| hybrid | 0.9375 | 0.7891 | 15 | 0 |
| rerank | 0.8750 | 0.8605 | 14 | 0 |

The metrics are consistent with the rank table; for example, dense has twelve rank-1 answers plus ranks 2, 6, 5 and 10, giving (12 + 1/2 + 1/6 + 1/5 + 1/10) / 16 = 0.8104. Hybrid has the best Hit Rate@3 (15 of 16), because fusing two lists rescues questions that one retriever misses. Rerank has the best MRR (0.8605): it puts the right policy first in 13 of 16 questions, against 12 for dense and 11 for hybrid. The assistant in task 4 answers from the single top chunk, so first place matters most, and **rerank is the retriever used for task 4**.

**Failure analysis 1: vocabulary mismatch with no good retriever (Q5).** "The delivery partner is not picking up calls" should find ZPOL-DL-02, "If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider". The question and the policy share no content words: the customer says "delivery partner", the policy says "rider"; the customer says "not picking up calls", the policy says "cannot be reached". BM25 never scores DL-02 and is misled by the common words "delivery" and "not": its top results are the cash-on-delivery policy ("Cash on delivery is not available") and the promo-code policy ("stacking codes is not allowed"). Dense gets only rank 5, so hybrid (8) and rerank (7) cannot recover it: no retriever puts it in the top three. An alias list applied before search would fix this, for example rewriting "delivery partner" and "delivery boy" to "rider", and "not picking up" or "not answering" to "cannot be reached". A query-rewrite step with the language model could do the same more generally.

**Failure analysis 2: a misleading shared word pushes the right policy down (Q1).** "I never received the paneer roll I paid for, can I get compensated?" should find ZPOL-RF-01, refunds for wrong or missing items. Again the wording differs: "never received" against "missing items", "compensated" against "refunds". BM25 has no positive score for RF-01 at all, and its top result is ZPOL-RP-09 ("Restaurant partners are paid out every Tuesday") only because of the shared word "paid". Dense still places RF-01 second and hybrid third, but the cross-encoder also favours RP-09 and drops RF-01 to rank 8, so the re-ranker that is best on average fails here. Aliases such as "never received", "not delivered" and "missing" mapped to "missing items", and "compensated" or "money back" mapped to "refund", would give BM25 and the re-ranker the policy's own words.

**Where each method is strong.** BM25 finds nothing for Q8, Q10 and Q11 because their key words never appear in the policies: "erased" against "deletion", "complain" against "complaints" (the tokeniser does no stemming) and "allergic" against "allergy"; dense retrieval handles these synonyms and ranks all three first. The reverse happens for Q13, "What does ZPOL-GC-04 say?": dense ranks GC-04 only tenth, because an ID code carries no meaning for an embedding model, while BM25 matches the tokens `zpol`, `gc` and `04` exactly and ranks it first. This is why the indexed string includes the `doc_id`, and why combining keyword and dense retrieval is safer than either alone.
