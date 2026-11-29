Questions: 12 · embed: `nomic-embed-text` · k=10 · mode=concise · judge=off

| llm | retrieval | rerank | pool | expand | chunk_size | overlap | chunks | hit@1 | hit@10 | MRR | retrieval_ms | context_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:7b | hybrid | off | 20 | on | 1000 | 150 | 15 | 0.917 | 1.000 | 0.958 | 231.457 | 7066.750 |
| qwen2.5:7b | hybrid | minilm | 20 | on | 1000 | 150 | 15 | 1.000 | 1.000 | 1.000 | 791.582 | 7285.500 |
