# Electrical Fault Detection and Classification with K-Nearest Neighbors

ECE 6210: Machine Intelligence, George Washington University, Fall 2026.

**Team:** Aliya Dostalizada, Farhad Alishov, Toghrul Mammadzada

**Presentation video:** (add link here before submission)

## Summary
Three-phase currents (Ia, Ib, Ic) and voltages (Va, Vb, Vc) are used to
1. **detect** whether a fault is present (fault / normal), and
2. **classify** the fault type (LG, LL, LLG, LLL, LLLG).

Both tasks use K-nearest neighbors (Euclidean distance), as presented in Lecture 4.
A majority-class baseline is reported for comparison. The two models are also evaluated together as a two-stage diagnostic system.
The tool is diagnostic support only. It does not locate faults or control relays.

## Data
Kaggle dataset [Electrical Fault Detection and Classification](https://www.kaggle.com/datasets/esathyaprakash/electrical-fault-detection-and-classification) (Sathya Prakash), MATLAB/Simulink simulation.
Download the two CSV files from the dataset page and place them in a `data/` folder:

| File | Rows | Use |
|---|---:|---|
| `detect_dataset.csv` | 12,001 | Fault detection (6,505 normal and 5,496 fault samples) |
| `classData.csv` | 7,861 | Fault type (the 5,496 fault rows; 2,365 normal rows excluded) |

Both tasks use six numerical input features. The supplementary checks found no missing or infinite feature values, unexpected labels or duplicate feature vectors within either dataset. All rows in the classification dataset also appear in the detection dataset.

Do not commit the data. Required layout:
```
fault_knn.py
technical_checks.py
requirements.txt
data/detect_dataset.csv
data/classData.csv
```

## Install and run
Python 3.10 or newer. Run the commands from the project root after downloading the data.

Create a virtual environment:
```bash
python -m venv .venv
```

Activate it on Windows (PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:
```bash
source .venv/bin/activate
```

Install the dependencies and run both scripts:
```bash
python -m pip install -r requirements.txt
python fault_knn.py
python technical_checks.py
```

If PowerShell blocks the activation script, the virtual environment can be used directly without changing the execution policy:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe fault_knn.py
.\.venv\Scripts\python.exe technical_checks.py
```

The main script prints the model results and saves four PNG files in the project root:
- `fault_detection_knn_confusion.png`
- `fault_type_knn_confusion.png`
- `fault_detection_choose_k.png`
- `fault_type_choose_k.png`

The supplementary script checks data integrity and split consistency, evaluates the two-stage system and saves four figures in `technical_results/`:
- `input_currents.png`
- `input_voltages.png`
- `class_distribution.png`
- `end_to_end_confusion.png`

The waveform plots use sample indices and dataset values because the CSV files do not specify the sampling interval or physical units.

## Method and validation
- Inputs are standardized using training-data statistics only, because KNN depends on distances.
- The rows are consecutive waveform samples. Random splitting could put nearly identical samples in different partitions and overestimate performance. Inside each contiguous run of one label, samples are split in time order: nominally 60% train, 20% validation, 20% test, with 10-sample gaps immediately before validation and test.
- `k` is chosen on the validation set using macro-F1, from 1, 3, 5, 9, 15, 31 and 51. The final model is fitted on the training partition and evaluated on the test partition. Test results are not used to select `k`.
- Matching fault samples belong to the same partitions in both tasks. The two-stage evaluation therefore uses the same held-out samples without using shared test fault rows for training either model.

| Partition | Fault detection | Fault type |
|---|---:|---:|
| Training | 7,087 | 3,245 |
| Validation | 2,291 | 1,050 |
| Test | 2,403 | 1,101 |
| Excluded gap samples | 220 | 100 |
| Total | 12,001 | 5,496 |

## Results (test set)
| | Fault detection | Fault type |
|---|---:|---:|
| Chosen k | 3 | 1 |
| Validation macro-F1 (chosen k) | 0.996 | 0.989 |
| Accuracy | 0.981 | 0.756 |
| Macro-precision | 0.982 | 0.827 |
| Macro-recall | 0.980 | 0.761 |
| Macro-F1 | 0.981 | 0.755 |
| Baseline accuracy | 0.542 | 0.206 |
| Baseline macro-F1 | 0.351 | 0.068 |
| Missed faults / false alarms | 3.3% / 0.7% | n/a |
| Prediction time | 0.84 ms per sample | 0.93 ms per sample |
| Model size (KiB, rounded) | 476 | 220 |

The results were reproduced by rerunning the original code. Prediction time is the median of single-sample classifier predictions on the first 200 test samples, excluding standardization. Model size is the serialized classifier size, excluding the preprocessing statistics. Timing values are from a verification run and may vary by computer.

### Two-stage evaluation
The detection model runs first (k=3). Samples predicted as faults are passed to the fault-type model (k=1). The resulting six-class predictions are evaluated on all 2,403 detection test samples.

| Metric | Result |
|---|---:|
| Accuracy | 0.8843 |
| Macro-F1 | 0.7971 |
| Correct predictions | 2,125 / 2,403 |

The end-to-end result includes errors from both stages. The original fault-type result is measured separately on samples known to be faults.

## Limitations
- The data is simulated, and each fault type appears in one contiguous labeled sequence. Although the chronological split and gaps reduce leakage risk, samples from the same sequence occur in training, validation and test. Generalization to independent fault events or real systems has not been established.
- Fault-type validation score is sensitive to `k` (0.989 at k=1, 0.763 at k=3), and test macro-F1 drops to 0.755. The main errors involve LLG, LLL and LLLG. The performance drop suggests that the test samples differ from training samples, but the physical cause cannot be confirmed from the available data.
- KNN stores the training set, so model size and prediction cost can increase with the data.
- Timing was measured on a general computer, not protection hardware, and excludes preprocessing.
- Future work should test on independent simulated or measured fault events under different operating conditions and evaluate the full system latency.

## AI use disclosure
Claude (Anthropic) was used to write the original code and README. ChatGPT (OpenAI) was used to review the technical implementation, check the results and validation procedure, develop the supplementary checks and plots, and revise this README. The original and supplementary scripts were run locally by a team member, who reproduced the reported results and reviewed the generated figures. The original KNN implementation was kept unchanged during the supplementary analysis.
