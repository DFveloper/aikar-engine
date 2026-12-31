# Measured training tables

All values below come from completed raw records. A blank value means it was not measured. No failed run is counted as a successful comparison.

## shared-lr-equal-work-first-pass

| Mode | LR | Parallel | Step | Val NLL | Acc % | Peak MiB | State bpw | Median step ms | Input tok/s | Supervised tok/s | Input tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adamw | 0.001 | 92 | 20 | 3.27229 | 23.4928 | 15868 | 64 | 6382.58 | 34066.9 | 34059.4 | 4710400 | 138.269 |
| bada | 0.001 | 92 | 20 | 3.37037 | 18.278 | 15494 | 6.50013 | 6395.32 | 34359.1 | 34351.6 | 4710400 | 137.093 |
| bada9 | 0.001 | 92 | 20 | 3.28224 | 21.6514 | 15474 | 9.00025 | 6671.25 | 33132.5 | 33125.3 | 4710400 | 142.168 |
| int8 | 0.001 | 92 | 20 | 7.02338 | 12.3288 | 15508 | 17.0005 | 6377.72 | 34419.9 | 34412.4 | 4710400 | 136.851 |

## shared-lr-equal-work-repeat

| Mode | LR | Parallel | Step | Val NLL | Acc % | Peak MiB | State bpw | Median step ms | Input tok/s | Supervised tok/s | Input tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adamw | 0.001 | 92 | 20 | 3.27229 | 23.4928 | 15572 | 64 | 8491.8 | 27030 | 27024.1 | 4710400 | 174.266 |
| bada | 0.001 | 92 | 20 | 3.37037 | 18.278 | 15494 | 6.50013 | 8410.65 | 26785.4 | 26779.5 | 4710400 | 175.857 |
| bada9 | 0.001 | 92 | 20 | 3.28224 | 21.6514 | 15474 | 9.00025 | 6783.19 | 32866.7 | 32859.6 | 4710400 | 143.318 |
| int8 | 0.001 | 92 | 20 | 7.02338 | 12.3288 | 15508 | 17.0005 | 6394.08 | 34346.6 | 34339.1 | 4710400 | 137.143 |

## shared-lr-equal-time

| Mode | LR | Parallel | Step | Val NLL | Acc % | Peak MiB | State bpw | Median step ms | Input tok/s | Supervised tok/s | Input tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adamw | 0.001 | 92 | 90 | 2.01963 | 45.8425 | 15572 | 64 | 6419.59 | 35147.2 | 35139.9 | 21196800 | 603.086 |
| bada | 0.001 | 92 | 73 | 2.47967 | 33.8066 | 15494 | 6.50013 | 8189.17 | 28495 | 28489 | 17192960 | 603.368 |
| bada9 | 0.001 | 92 | 75 | 2.3752 | 35.6824 | 15474 | 9.00025 | 7894.05 | 29183.3 | 29177.2 | 17664000 | 605.278 |
| int8 | 0.001 | 92 | 90 | 3.52911 | 12.3307 | 15508 | 17.0005 | 6457.15 | 34963.8 | 34956.5 | 21196800 | 606.25 |

## max-batch-equal-time

| Mode | LR | Parallel | Step | Val NLL | Acc % | Peak MiB | State bpw | Median step ms | Input tok/s | Supervised tok/s | Input tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adamw | 0.001 | 94 | 89 | 2.07809 | 43.9125 | 15904 | 64 | 6483.79 | 35661.6 | 35654.2 | 21416960 | 600.561 |
| bada | 0.001 | 95 | 85 | 2.25709 | 40 | 15988 | 6.50013 | 6743.68 | 34332.1 | 34325 | 20672000 | 602.118 |
| bada9 | 0.001 | 95 | 84 | 2.31518 | 37.0896 | 15966 | 9.00025 | 6913.33 | 33933.4 | 33926.3 | 20428800 | 602.027 |
| int8 | 0.001 | 94 | 80 | 3.55919 | 12.1516 | 15840 | 17.0005 | 7307.7 | 31617 | 31610.3 | 19251200 | 608.889 |

## lr-grid

| Mode | LR | Parallel | Step | Val NLL | Acc % | Peak MiB | State bpw | Median step ms | Input tok/s | Supervised tok/s | Input tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adamw | 0.0003 | 92 | 20 | 6.47828 | 13.2513 | 15572 | 64 | 7284.87 | 30609 | 30602.3 | 4710400 | 153.89 |
| adamw | 0.003 | 92 | 20 | 3.30891 | 13.094 | 15572 | 64 | 7625.1 | 29380.1 | 29373.7 | 4710400 | 160.326 |
| bada | 0.0003 | 92 | 20 | 6.29666 | 12.3379 | 15494 | 6.50013 | 7606.23 | 29448.4 | 29442 | 4710400 | 159.954 |
| bada | 0.003 | 92 | 20 | 3.38819 | 11.5999 | 15494 | 6.50013 | 7822.36 | 28693.5 | 28687.3 | 4710400 | 164.162 |
| bada9 | 0.0003 | 92 | 20 | 6.37254 | 12.3307 | 15474 | 9.00025 | 8074.25 | 28424.7 | 28418.5 | 4710400 | 165.715 |
| bada9 | 0.003 | 92 | 20 | 3.38993 | 10.3735 | 15474 | 9.00025 | 7471.68 | 30005.6 | 29999.1 | 4710400 | 156.984 |
| int8 | 0.0003 | 92 | 20 | 8.87126 | 0.17 | 15508 | 17.0005 | 7919.43 | 28558.9 | 28552.7 | 4710400 | 164.936 |
| int8 | 0.003 | 92 | 20 | 3.98466 | 8.7637 | 15508 | 17.0005 | 7689.99 | 29504.5 | 29498.1 | 4710400 | 159.65 |

## profile-only

| Mode | LR | Parallel | Step | Val NLL | Acc % | Peak MiB | State bpw | Median step ms | Input tok/s | Supervised tok/s | Input tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bada9 | 0.001 | 4 | 3 | 8.02931 | 11.1477 | 1020 | 9.00025 | 645.099 | 3121.56 | 3121.05 | 6144 | 1.96825 |
| int8 | 0.001 | 4 | 3 | 9.05891 | 0.0434 | 1070 | 17.0005 | 47.732 | 38732.4 | 38726.1 | 6144 | 0.158627 |

## Interpretation limits

The first equal-work AdamW pass briefly overlapped an integration test, so its peak/timing is excluded from performance conclusions. Use the isolated repeat for equal-work performance. Equal-time stops at a completed update boundary; actual elapsed seconds and completed-token counts before600 seconds are recorded separately. CUDA event profiles disable graph capture and add synchronization, so they cannot be used as throughput runs. BADA9 is the original CPU-state baseline. Shared-LR and tuned-LR scores remain separate. A single real-model initialization/data order is not a confidence interval or an independent generalization study.
