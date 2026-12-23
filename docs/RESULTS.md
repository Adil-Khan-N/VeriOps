

---

# VeriOps Evaluation Results

Generated: 2026-12-16T20:30:26

## Overall Results

| Metric | Value |
|---|---:|
| Total cases | 25 |
| Answerable cases | 20 |
| Unanswerable cases | 5 |
| Recall@5 | 90.00% |
| MRR | 0.9000 |
| Keyword hit rate | 87.50% |
| Abstention accuracy | 92.00% |
| False abstention rate | 10.00% |
| Citation validity | 92.00% |
| Average latency | 21127.49 ms |
| Total tokens | 28426 |

## Category Breakdown

| Category | Cases | Recall@K | MRR | Keyword Hit Rate | Abstention Accuracy | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| code_lookup | 4 | 100.00% | 1.0000 | 100.00% | 100.00% | 26595.03 ms |
| error_code | 6 | 83.33% | 0.8333 | 75.00% | 83.33% | 27385.23 ms |
| factual | 10 | 90.00% | 0.9000 | 90.00% | 90.00% | 8717.19 ms |
| unanswerable | 5 | N/A | N/A | N/A | 100.00% | 34064.76 ms |


---

# VeriOps Evaluation Results (`v2`)

Generated: 2026-12-22T18:14:42

## Overall Results

| Metric | Value |
|---|---:|
| Total cases | 25 |
| Answerable cases | 20 |
| Unanswerable cases | 5 |
| Recall@5 | 97.50% |
| MRR | 1.0000 |
| Keyword hit rate | 87.50% |
| Abstention accuracy | 100.00% |
| False abstention rate | 0.00% |
| Citation validity | 100.00% |
| Average latency | 3046.92 ms |
| Total tokens | 25887 |

## Category Breakdown

| Category | Cases | Recall@K | MRR | Keyword Hit Rate | Abstention Accuracy | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| code_lookup | 4 | 100.00% | 1.0000 | 100.00% | 100.00% | 2932.51 ms |
| error_code | 6 | 100.00% | 1.0000 | 83.33% | 100.00% | 3240.38 ms |
| factual | 10 | 95.00% | 1.0000 | 85.00% | 100.00% | 3496.88 ms |
| unanswerable | 5 | N/A | N/A | N/A | 100.00% | 2006.36 ms |


---

# VeriOps Evaluation Results (`v3`)

Generated: 2026-12-22T18:16:13

## Overall Results

| Metric | Value |
|---|---:|
| Total cases | 25 |
| Answerable cases | 20 |
| Unanswerable cases | 5 |
| Recall@5 | 100.00% |
| MRR | 1.0000 |
| Keyword hit rate | 90.00% |
| Abstention accuracy | 100.00% |
| False abstention rate | 0.00% |
| Citation validity | 100.00% |
| Average latency | 17026.74 ms |
| Total tokens | 20584 |

## Category Breakdown

| Category | Cases | Recall@K | MRR | Keyword Hit Rate | Abstention Accuracy | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| code_lookup | 4 | 100.00% | 1.0000 | 100.00% | 100.00% | 32536.63 ms |
| error_code | 6 | 100.00% | 1.0000 | 83.33% | 100.00% | 15107.91 ms |
| factual | 10 | 100.00% | 1.0000 | 90.00% | 100.00% | 7358.47 ms |
| unanswerable | 5 | N/A | N/A | N/A | 100.00% | 26257.98 ms |

*Routing/Gating stats:* pre_llm_abstentions=5


---

# VeriOps Evaluation Results (`v4`)

Generated: 2026-12-22T18:19:54

## Overall Results

| Metric | Value |
|---|---:|
| Total cases | 25 |
| Answerable cases | 20 |
| Unanswerable cases | 5 |
| Recall@5 | 100.00% |
| MRR | 1.0000 |
| Keyword hit rate | 60.00% |
| Abstention accuracy | 100.00% |
| False abstention rate | 0.00% |
| Citation validity | 100.00% |
| Average latency | 8826.08 ms |
| Total tokens | 22214 |

## Category Breakdown

| Category | Cases | Recall@K | MRR | Keyword Hit Rate | Abstention Accuracy | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| code_lookup | 4 | 100.00% | 1.0000 | 75.00% | 100.00% | 12517.49 ms |
| error_code | 6 | 100.00% | 1.0000 | 50.00% | 100.00% | 8311.52 ms |
| factual | 10 | 100.00% | 1.0000 | 60.00% | 100.00% | 11538.90 ms |
| unanswerable | 5 | N/A | N/A | N/A | 100.00% | 1064.80 ms |

*Routing/Gating stats:* pre_llm_abstentions=5, local_final=12, escalated=8


---

## Version Comparison Scoreboard (`golden_v1.jsonl`)

| Version | Pipeline | Recall@5 | MRR | Keyword Hit | Abstention Acc | False Abstain | Citation Valid | Avg Latency | Total Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1`** | Fixed chunks + Dense (`smart_model`, `min_score=0.20`) | 90.00% | 0.9000 | 87.50% | 92.00% | 10.00% | 92.00% | 21127 ms | 28426 |
| **`v2`** | Contextual chunks + Hybrid BM25/Dense RRF (`fast_model`) | 97.50% | 1.0000 | 87.50% | 100.00% | 0.00% | 100.00% | 3047 ms | 25887 |
| **`v3`** | v2 + `LLMReranker` (`min_score=0.35` pre-LLM gate) | 100.00% | 1.0000 | 90.00% | 100.00% | 0.00% | 100.00% | 17027 ms | 20584 |
| **`v4`** | v3 + `<untrusted_document>` + quality-gated `ModelRouter` (local → fast → smart) | 100.00% | 1.0000 | 60.00% | 100.00% | 0.00% | 100.00% | 8826 ms | 22214 |


---

# VeriOps Evaluation Results (`v4`)

Generated: 2026-12-23T23:23:49

## Overall Results

| Metric | Value |
|---|---:|
| Total cases | 25 |
| Answerable cases | 20 |
| Unanswerable cases | 5 |
| Recall@5 | 100.00% |
| MRR | 1.0000 |
| Keyword hit rate | 82.50% |
| Abstention accuracy | 100.00% |
| False abstention rate | 0.00% |
| Citation validity | 100.00% |
| Average latency | 7827.74 ms |
| Total tokens | 20897 |

## Category Breakdown

| Category | Cases | Recall@K | MRR | Keyword Hit Rate | Abstention Accuracy | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| code_lookup | 4 | 100.00% | 1.0000 | 100.00% | 100.00% | 8576.88 ms |
| error_code | 6 | 100.00% | 1.0000 | 58.33% | 100.00% | 9684.01 ms |
| factual | 10 | 100.00% | 1.0000 | 90.00% | 100.00% | 9222.45 ms |
| unanswerable | 5 | N/A | N/A | N/A | 100.00% | 2211.48 ms |

*Routing/Gating stats:* pre_llm_abstentions=5, local_final=20, escalated=0


---

## Version Comparison Scoreboard (`golden_v1.jsonl`)

| Version | Pipeline | Recall@5 | MRR | Keyword Hit | Abstention Acc | False Abstain | Citation Valid | Avg Latency | Total Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1`** | Fixed chunks + Dense (`smart_model`, `min_score=0.20`) | 90.00% | 0.9000 | 87.50% | 92.00% | 10.00% | 92.00% | 21127 ms | 28426 |
| **`v2`** | Contextual chunks + Hybrid BM25/Dense RRF (`fast_model`) | 97.50% | 1.0000 | 87.50% | 100.00% | 0.00% | 100.00% | 3047 ms | 25887 |
| **`v3`** | v2 + `LLMReranker` (`min_score=0.35` pre-LLM gate) | 100.00% | 1.0000 | 90.00% | 100.00% | 0.00% | 100.00% | 17027 ms | 20584 |
| **`v4`** | v3 + `<untrusted_document>` + quality-gated `ModelRouter` (local → fast → smart) | 100.00% | 1.0000 | 82.50% | 100.00% | 0.00% | 100.00% | 7828 ms | 20897 |
