# ECE 6210 supplementary comparison

Extract beside fault_knn.py. With the original data folder and environment, run
`python compare_models.py`. No new dependencies. Tested with scikit-learn 1.8.0.
The comparison/ directory is regenerated. Keep review.csv local if you want to avoid posting sample-level predictions.

## Methods and interpretation
We kept the original chronological partitions, gaps and training-only scaling. Each model had seven settings per task. Validation macro-F1 selected the first highest score within each family. KNN used the original k grid. Tree and Forest used depths 2, 4, 6, 8, 12, 16 and unrestricted. Forest used 100 trees. RBF SVM used gamma=scale and C from 0.01 to 10000 in powers of ten. Other settings use scikit-learn defaults. The SVM optimum was at the grid boundary.

KNN remains the original two-stage model. This exploratory comparison was added after viewing the original test results. Each row in metrics.csv evaluates an individual stage. Fault type uses known faults. No new independent events were tested. A new event-level test set would be needed to confirm the rankings.

The two plots compare macro-F1 and latency. Times are medians of 200 individual calls on standardized inputs in the test environment. KiB measures serialized classifier size. Neither includes preprocessing. Run locally to benchmark your hardware.

## Review messages
For each KNN stage, flag samples whose nearest standardized training vector is farther away than the 95th percentile of validation distances. This heuristic was motivated by earlier error analysis. A flag requests waveform review. It is not a probability, verified protection function or operational instruction. All predictions count toward the scores. Each task_index is zero-based within its loaded task, after normal rows are removed for fault type.

On these held-out samples the flag captured 45/45 detection errors and 269/269 type errors, while also flagging 673 and 29 correct predictions respectively. The detection review workload is substantial. Zero observed unflagged errors does not guarantee future performance. The method does not independently determine affected phases.

## AI disclosure addition
ChatGPT (OpenAI) generated and tested the supplementary comparison script, review heuristic, plots and associated documentation. Include this use in the report and final slide if used.
