"""ECE 6210: electrical fault detection and classification with K-nearest neighbors.

KNN is used as shown in Lecture 4 (Euclidean distance: Minkowski with p=2).
Put detect_dataset.csv and classData.csv in ./data and run:
    python fault_knn.py
"""
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import neighbors
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)

FEATURES = ["Ia", "Ib", "Ic", "Va", "Vb", "Vc"]
K_VALUES = [1, 3, 5, 9, 15, 31, 51]


def load_tasks():
    d = pd.read_csv("data/detect_dataset.csv")
    c = pd.read_csv("data/classData.csv")
    
    # fault code = columns G, C, B, A
    code = c[["G", "C", "B", "A"]].astype(str).agg("".join, axis=1)
    c["fault"] = code.map({"0000": "NF", "1001": "LG", "0110": "LL",
                           "1011": "LLG", "0111": "LLL", "1111": "LLLG"})
    c = c[c.fault != "NF"]  # fault type is decided only after a fault is detected
    return {"Fault detection": (d[FEATURES].to_numpy(),
                                np.where(d["Output (S)"] == 1, "Fault", "Normal")),
            "Fault type": (c[FEATURES].to_numpy(), c.fault.to_numpy().astype(str))}


def split_by_time(y, gap=10):
    """
    Within each run of one label: 60% train, 20% validation, 20% test.
    A random split would put nearly identical neighbor samples in train and test.
    """
    edges = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1, len(y)]
    train, val, test = [], [], []
    for start, end in zip(edges[:-1], edges[1:]):
        a, b = start + int(0.6 * (end - start)), start + int(0.8 * (end - start))
        train += range(start, a - gap)
        val += range(a, b - gap)
        test += range(b, end)
    return np.array(train), np.array(val), np.array(test)


def run(task, X, y):
    train, val, test = split_by_time(y)

    # KNN uses distances, so scale the inputs (statistics from training data only).
    # Without this, currents (hundreds) would hide voltages (below 1).
    Z = (X - X[train].mean(axis=0)) / X[train].std(axis=0)

    # Choose k on the validation set
    scores = []
    for k in K_VALUES:
        clf = neighbors.KNeighborsClassifier(n_neighbors=k, metric="minkowski", p=2)
        clf.fit(Z[train], y[train])
        scores.append(f1_score(y[val], clf.predict(Z[val]), average="macro"))
    best_k = K_VALUES[int(np.argmax(scores))]

    # Final model, evaluated once on the test set
    clf = neighbors.KNeighborsClassifier(n_neighbors=best_k, metric="minkowski", p=2)
    clf.fit(Z[train], y[train])
    pred = clf.predict(Z[test])

    print(f"\n=== {task} ===")
    print("Validation macro-F1:", {k: round(float(s), 3) for k, s in zip(K_VALUES, scores)})
    print("Chosen k:", best_k)
    baseline = np.full(len(test), pd.Series(y[train]).mode()[0])
    print(f"Baseline (most common class) accuracy: {accuracy_score(y[test], baseline):.3f}, "
          f"macro-F1: {f1_score(y[test], baseline, average='macro'):.3f}")
    print(f"KNN test accuracy : {accuracy_score(y[test], pred):.3f}")
    print(f"KNN test precision: {precision_score(y[test], pred, average='macro'):.3f}")
    print(f"KNN test recall   : {recall_score(y[test], pred, average='macro'):.3f}")
    print(f"KNN test macro-F1 : {f1_score(y[test], pred, average='macro'):.3f}")
    if task == "Fault detection":
        print(f"Missed faults     : {np.mean(pred[y[test] == 'Fault'] == 'Normal'):.3f}")
        print(f"False alarms      : {np.mean(pred[y[test] == 'Normal'] == 'Fault'):.3f}")

    # Computation and memory: KNN stores the whole training set
    times = []
    for i in test[:200]:
        start = time.perf_counter()
        clf.predict(Z[i:i + 1])
        times.append(time.perf_counter() - start)
    print(f"Prediction time   : {1000 * np.median(times):.2f} ms per sample")
    print(f"Model size        : {len(pickle.dumps(clf)) / 1024:.0f} kB")

    name = task.lower().replace(" ", "_")
    ConfusionMatrixDisplay.from_predictions(y[test], pred, cmap="Blues", colorbar=False)
    plt.title(f"{task}: KNN (k={best_k})")
    plt.tight_layout()
    plt.savefig(f"{name}_knn_confusion.png", dpi=150)
    plt.close()

    plt.plot(K_VALUES, scores, marker="o")
    plt.xlabel("k (number of neighbors)")
    plt.ylabel("Validation macro-F1")
    plt.title(task)
    plt.tight_layout()
    plt.savefig(f"{name}_choose_k.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    for task, (X, y) in load_tasks().items():
        run(task, X, y)
