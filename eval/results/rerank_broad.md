Questions: 2 · embed: `nomic-embed-text` · k=10 · mode=concise · judge=off

| llm | retrieval | rerank | pool | expand | chunk_size | overlap | chunks | retrieval_ms | context_chars | coverage | per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:7b | hybrid | off | 20 | on | 1000 | 150 | 15 | 1255.014 | 9595.500 | 1.000 | 100% 100% |
| qwen2.5:7b | hybrid | minilm | 20 | on | 1000 | 150 | 15 | 2008.646 | 9205 | 1.000 | 100% 100% |
