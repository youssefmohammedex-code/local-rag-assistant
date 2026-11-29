Questions: 5 · embed: `nomic-embed-text` · k=10 · mode=concise · judge=off

| llm | retrieval | rerank | pool | expand | chunk_size | overlap | chunks | retrieval_ms | context_chars | coverage | per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:7b | hybrid | off | 20 | on | 1000 | 150 | 777 | 1817.253 | 11632 | 1.000 | 100% 100% 100% 100% 100% |
| qwen2.5:7b | hybrid | minilm | 20 | on | 1000 | 150 | 777 | 3174.270 | 11470.200 | 1.000 | 100% 100% 100% 100% 100% |
