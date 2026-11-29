Questions: 1 · embed: `nomic-embed-text` · k=10 · mode=concise · judge=off

| llm | retrieval | rerank | pool | expand | chunk_size | overlap | chunks | retrieval_ms | context_chars | coverage | per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:7b | hybrid | off | 20 | on | 1000 | 150 | 132 | 3128.366 | 19852 | 1.000 | 100% |
| qwen2.5:7b | hybrid | minilm | 20 | on | 1000 | 150 | 132 | 4552.169 | 19893 | 1.000 | 100% |
