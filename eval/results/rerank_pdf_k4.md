Questions: 17 · embed: `nomic-embed-text` · k=4 · mode=concise · judge=off

| llm | retrieval | rerank | pool | expand | chunk_size | overlap | chunks | hit@1 | hit@4 | MRR | retrieval_ms | context_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:7b | hybrid | off | 20 | on | 1000 | 150 | 132 | 0.706 | 1.000 | 0.833 | 224.371 | 3893.882 |
| qwen2.5:7b | hybrid | minilm | 20 | on | 1000 | 150 | 132 | 0.941 | 1.000 | 0.971 | 1248.835 | 3939.353 |
