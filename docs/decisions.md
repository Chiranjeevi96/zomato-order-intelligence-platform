# Decision records and risk register

Each record gives the context, the decision and its consequences, in the order the decisions were made.

## DR-1: The saved pipelines include the feature code (Part B, 4 Dec 2026)

**Context.** The models need features such as the hour of the order as sine and cosine, a peak flag and how many
orders each restaurant received. If the service rebuilt these in its own code, a small difference from the training
code (a different hour format, counts taken from new data) would change predictions without any error.

**Decision.** `build_features` from `src/features.py` is the first step of both saved pipelines, wrapped in a
`FunctionTransformer` that stores the restaurant counts learned from the training set. The service sends raw order
fields only.

**Consequences.** Training and serving run the same code, and the API matches the offline pipeline to within 1.1e-16
(Part E task 1). The service checks at startup that the first step is `build_features`. The cost is that a change to
the feature code means retraining and saving both pipelines again.

## DR-2: Serve logistic regression with a threshold of 0.10 chosen by cost (Part B, 8 Dec 2026)

**Context.** Only 6.5% of orders are cancelled. A missed cancellation costs INR 120 (a wasted rider trip) and a
confirmation call INR 15. Random forest scored almost the same PR-AUC in cross-validation, and a neural network was
tried as a challenger.

**Decision.** Serve default logistic regression, and flag an order when its probability is at least 0.10, the
threshold with the lowest expected cost on out-of-fold training predictions.

**Consequences.** The test cost is INR 5,468 per 1,000 orders instead of INR 7,274 at 0.5. About 18% of orders get a
call and four in five calls are false alarms, which the cost model accepts. The model is easy to explain (its
coefficients) and small. If the business costs change, the threshold must be chosen again, and the city gap in
selection rates (Part E task 6) has to be watched.

## DR-3: Use only free local models, each with a deterministic fallback (Part D, 10 Dec 2026)

**Context.** The brief asks for a project that runs without accounts or paid services, and a grader must be able to
re-run it on an ordinary laptop.

**Decision.** Use Qwen2.5-0.5B-Instruct for triage, injection checks, answers and judging; all-MiniLM-L6-v2 for
embeddings; and a MiniLM cross-encoder for re-ranking, all on the CPU with greedy decoding. Every step that uses the
language model has a rule-based fallback (`ZOMATO_LLM=stub`).

**Consequences.** Everything runs offline once the models are downloaded, and repeated runs give identical results.
The 0.5B model is weak: it missed almost every injection attempt (Level 1 keywords do the blocking), answered 6 of 16
golden questions correctly and is not a reliable judge (2.4 points from human grades). These limits are measured and
reported rather than hidden; a larger model is the first upgrade if budget allows.

## DR-4: Refuse support questions below a similarity of 0.45 (Part D, 12 Dec 2026)

**Context.** Answering a question the help centre does not cover invites the model to invent a policy. Golden and
out-of-scope questions overlap in similarity between 0.31 and 0.43, so no threshold separates them completely.

**Decision.** Use 0.45, the highest combined rate in the sweep (19 of 24), and break ties towards the higher threshold.

**Consequences.** All 11 out-of-scope questions are refused, but 5 answerable questions are refused too. A refusal
sends the customer to a person, which is safer than a confident wrong answer.

## DR-5: Prediction logs store no identifiers at all (Part E, 15 Dec 2026)

**Context.** Monitoring needs counts, shares and latencies. Logs are copied, kept for a long time and read by many
people, so they are a common place for personal data to leak.

**Decision.** Each log line holds seven fields: timestamp, endpoint, model version, prediction, confidence, what the
confidence means, and latency. No request body, question text or ID is written, not even a hashed one. The request
schema rejects unknown fields, so an ID cannot be sent to the service by mistake.

**Consequences.** The logs cannot be linked back to a customer. A single prediction cannot be traced to its order from
the log alone; if that is ever needed, it must come from the order system, which already controls access to personal
data.

## Risk register

| Risk | Likelihood | Impact | Mitigation | Owner |
| --- | --- | --- | --- | --- |
| Input drift (new areas, longer trips, a monsoon week) makes ETAs wrong | Medium | High | `mlops/drift.py` with PSI flags; retrain on recent orders; release gates before a new model goes live | ML engineer |
| A broken data feed (constant or missing column) reaches training | Low | High | Data-quality gate stops the release with a named reason | ML engineer |
| Customers in some cities are called more often (selection ratio 0.65) | High | Low | Monitor per-city selection rates; consider per-city thresholds (Part E report); a flag only triggers a call | Product owner |
| Cancellation flags are used to refuse orders or remove cash on delivery | Low | High | Model card forbids it; every flag goes to a person | Product owner |
| The support assistant gives a wrong policy answer | Medium | Medium | Similarity threshold, answers only from retrieved policies, output guard, refusal sends to a person; human review of samples | Support lead |
| Prompt injection gets past the guard | Medium | Medium | Two-level check; the assistant holds no customer data or keys, so the worst case is revealing its prompt | ML engineer |
| Personal data leaks through logs or answers | Low | High | No IDs in logs (DR-5); output guard masks emails, phones and card numbers | ML engineer |
| A model file is replaced or loaded from an untrusted source | Low | High | Model version includes the file's SHA-256; joblib files only from the repository | ML engineer |
