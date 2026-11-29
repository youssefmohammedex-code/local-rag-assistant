Questions: 30 · embed: `nomic-embed-text` · k=10 · mode=concise · judge=off

| llm | retrieval | rerank | pool | expand | chunk_size | overlap | chunks | hit@1 | hit@10 | MRR | retrieval_ms | context_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:7b | hybrid | off | 20 | on | 1000 | 150 | 777 | 0.667 | 0.900 | 0.764 | 125.221 | 7557.067 |
| qwen2.5:7b | hybrid | minilm | 20 | on | 1000 | 150 | 777 | 0.767 | 0.967 | 0.833 | 1367.715 | 7402.033 |
