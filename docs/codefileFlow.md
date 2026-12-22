0.1
veriops\src\veriops\config.py
veriops\tests\test_config.py

0.2
veriops\adapters\__init__.py
veriops\src\veriops\adapters\__init__.py
veriops\tests\test_adapters_base.py

0.3
veriops\src\veriops\adapters\retry.py
base.py - modifications
veriops\tests\test_retry.py

0.4
veriops\src\veriops\adapters\gemini.py
veriops\src\veriops\adapters\openai_compat.py
veriops\tests\test_openai_compat_adapter.py
veriops\tests\test_gemini_adapter.py

0.5
veriops\src\veriops\observability\cache.py
veriops\tests\test_cache.py

1.1
veriops\src\veriops\ingestion\models.py
veriops\tests\test_ingestion.py

1.2
veriops\src\veriops\retrieval\embeddings.py
veriops\src\veriops\retrieval\vector_store.py
veriops\tests\test_retrieval_v1.py

1.3
src/veriops/workflows/__init__.py 
src/veriops/workflows/rag_qa.py

veriops\tests\test_rag_qa.py

1.4
veriops\sample_kb\
veriops\evals\golden_v1.jsonl
veriops\evals\run_evals.py
veriops\tests\test_evals_v1.py
veriops\scripts\ask_rag.py

2.1
src/veriops/ingestion/sync.py
veriops\src\veriops\adapters\key_pool.py
veriops\tests\test_key_pool.py
veriops\src\veriops\retrieval\vector_store.py - delete_by_doc_ids
veriops\tests\test_sync.py

    

2.2
veriops\src\veriops\ingestion\chunker.py - contextual_chunk_document
veriops\src\veriops\retrieval\bm25.py
veriops\src\veriops\retrieval\hybrid.py
veriops\tests\test_hybrid_v2.py

2.3
veriops\src\veriops\retrieval\reranker.py
veriops\tests\test_reranker_v3.py

2.4
veriops\src\veriops\observability\cost.py
veriops\src\veriops\observability\tracing.py
veriops\tests\test_observability.py

3.1
veriops\evals\analyze_results.py
veriops\tests\test_analyze_results.py
veriops\docs\ERROR_ANALYSIS.md


3.2
veriops\evals\judge.py
veriops\tests\test_judge.py

3.3
veriops\src\veriops\security\__init__.py
veriops\src\veriops\security\verifier.py
veriops\tests\test_verifier.py


4.1
veriops\src\veriops\workflows\router.py
veriops\src\veriops\workflows\state_machine.py
veriops\tests\test_state_machine.py

4.2
veriops\src\veriops\tools\__init__.py
veriops\src\veriops\tools\repo_tools.py
veriops\src\veriops\tools\mcp_server.py
veriops\src\veriops\tools\sandbox.py
veriops\src\veriops\workflows\hitl.py
veriops\tests\test_tools_sandbox.py
veriops\tests\test_hitl.py

4.3
veriops\src\veriops\security\pii.py
veriops\src\veriops\security\guardrails.py
veriops\src\veriops\security\rate_limit.py
veriops\tests\test_guardrails.py

4.4
veriops\docs\THREAT_MODEL.md
veriops\tests\test_security_redteam.py


5.1
veriops\src\veriops\workflows\model_router.py
veriops\tests\test_model_router.py

5.2
veriops\evals\build_distill_dataset.py
veriops\tests\test_distill_data.py
veriops\scripts\generate_distill_data.py
veriops\scripts\expand_distill_data.py

5.3
veriops\notebooks\train_qlora_dpo.ipynb

5.4
veriops\models\Modelfile
veriops\scripts\veriops_cli.py
