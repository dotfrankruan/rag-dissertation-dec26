| Metric | Unit | Closed-book | BM25 | Dense | Hybrid | Agentic |
|---|---|---:|---:|---:|---:|---:|
| Exact match | % | 22.0 [14.0, 30.0] | 29.0 [21.0, 38.0] | 35.0 [26.0, 45.0] | 39.0 [30.0, 49.0] | 44.0 [34.0, 54.0] |
| Answer F1 | % | 33.7 [25.7, 42.1] | 47.5 [39.2, 55.9] | 55.4 [47.4, 63.5] | 58.3 [50.3, 66.4] | 66.4 [59.0, 73.6] |
| Document recall@10 | % | — | 78.5 [73.0, 83.5] | 85.0 [80.0, 90.0] | 88.0 [83.0, 92.5] | 88.0 [83.0, 92.5] |
| Exposed document recall | % | — | 78.5 [73.0, 83.5] | 85.0 [80.0, 90.0] | 88.0 [83.0, 92.5] | 91.5 [87.0, 95.5] |
| Supporting fact F1 | % | — | 56.5 [49.0, 63.8] | 61.3 [53.9, 68.3] | 64.7 [57.2, 71.9] | 68.4 [61.9, 74.5] |
| Citation validity (micro) | % | — | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| Abstention rate | % | 19.0 [12.0, 27.0] | 30.0 [21.0, 39.0] | 17.0 [10.0, 25.0] | 15.0 [8.0, 22.0] | 7.0 [2.0, 12.0] |
| Mean end-to-end latency | s | 1.275 [1.132, 1.438] | 1.470 [1.312, 1.676] | 1.519 [1.410, 1.636] | 1.742 [1.501, 2.066] | 1.906 [1.703, 2.136] |
| Mean tool calls | calls/question | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.210 [0.090, 0.350] |

Values are point estimates [95% percentile bootstrap CI].
Citation validity is a micro-average over emitted citations; it is not semantic faithfulness.
A degenerate [100%, 100%] bootstrap interval reflects no observed invalid citations, not certainty about the population.
Latency is the recorded end-to-end duration, including any retry overhead present in scores.json.
