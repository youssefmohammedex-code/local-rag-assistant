Questions: 2 · embed: `nomic-embed-text` · k=10 · mode=concise · judge=off

| llm | retrieval | rerank | pool | expand | chunk_size | overlap | chunks | retrieval_ms | context_chars | coverage | per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:7b | hybrid | off | 20 | on | 1000 | 150 | 132 | 1689.861 | 14560.500 | 0.868 | 100% 74% |
| qwen2.5:7b | hybrid | minilm | 20 | on | 1000 | 150 | 132 | 2776.681 | 15030.500 | 0.896 | 100% 79% |
