Questions: 30 · embed: `nomic-embed-text` · k=4 · mode=concise · judge=off

| llm | retrieval | rerank | pool | expand | chunk_size | overlap | chunks | hit@1 | hit@4 | MRR | retrieval_ms | context_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:7b | hybrid | off | 20 | on | 1000 | 150 | 777 | 0.667 | 0.900 | 0.764 | 123.206 | 2957.333 |
| qwen2.5:7b | hybrid | minilm | 20 | on | 1000 | 150 | 777 | 0.767 | 0.867 | 0.817 | 1369.878 | 2957.133 |
