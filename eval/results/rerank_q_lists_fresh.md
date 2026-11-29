Questions: 3 · embed: `nomic-embed-text` · k=10 · mode=concise · judge=off

| llm | retrieval | rerank | pool | expand | chunk_size | overlap | chunks | retrieval_ms | context_chars | coverage | per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:7b | hybrid | off | 20 | on | 1000 | 150 | 777 | 2581.282 | 16261.667 | 1.000 | 100% 100% 100% |
| qwen2.5:7b | hybrid | minilm | 20 | on | 1000 | 150 | 777 | 4054.613 | 16501.333 | 0.833 | 100% 100% 50% |
