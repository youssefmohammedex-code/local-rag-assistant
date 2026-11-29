Questions: 30 · embed: `nomic-embed-text` · k=10 · mode=concise · judge=off

| llm | retrieval | rerank | pool | expand | chunk_size | overlap | chunks | hit@1 | hit@10 | MRR | retrieval_ms | context_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:7b | hybrid | minilm | 10 | on | 1000 | 150 | 777 | 0.733 | 0.900 | 0.796 | 730.719 | 7549.167 |
| qwen2.5:7b | hybrid | minilm | 20 | on | 1000 | 150 | 777 | 0.767 | 0.967 | 0.833 | 1621.513 | 7402.033 |
| qwen2.5:7b | hybrid | minilm | 50 | on | 1000 | 150 | 777 | 0.767 | 0.900 | 0.823 | 3963.811 | 7405.300 |
| qwen2.5:7b | hybrid | bge | 10 | on | 1000 | 150 | 777 | 0.700 | 0.900 | 0.776 | 2392.528 | 7549.167 |
| qwen2.5:7b | hybrid | bge | 20 | on | 1000 | 150 | 777 | 0.700 | 0.933 | 0.797 | 4834.374 | 7569.900 |
| qwen2.5:7b | hybrid | bge | 50 | on | 1000 | 150 | 777 | 0.700 | 0.933 | 0.797 | 14544.376 | 7686.433 |
