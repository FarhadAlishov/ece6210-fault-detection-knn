"""Run from the project root with python compare_models.py."""
import pickle
from pathlib import Path
from time import perf_counter
import sklearn
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score
import numpy as np
import pandas as pd
from fault_knn import load_tasks, split_by_time, K_VALUES
import matplotlib.pyplot as plt

out = Path('comparison')
out.mkdir(exist_ok=True)
results, trials, reviews = [], [], []
depths = [2, 4, 6, 8, 12, 16, None]
grids = {
    'KNN': [KNeighborsClassifier(n_neighbors=k) for k in K_VALUES],
    'Tree': [DecisionTreeClassifier(max_depth=d, random_state=42) for d in depths],
    'Forest': [RandomForestClassifier(n_estimators=100, max_depth=d, random_state=42, n_jobs=1) for d in depths],
    'SVM': [SVC(kernel='rbf', gamma='scale', C=c) for c in [.01,.1,1,10,100,1000,10000]]
}

def distances(model, x):
    return model.kneighbors(x, n_neighbors=1)[0].ravel()

print('scikit-learn', sklearn.__version__)
for task, (x, y) in load_tasks().items():
    train, val, test = split_by_time(y)
    z = (x - x[train].mean(0)) / x[train].std(0)
    for name, candidates in grids.items():
        scores = []
        for model in candidates:
            model.fit(z[train], y[train])
            score = f1_score(y[val], model.predict(z[val]), average='macro')
            scores.append(score)
            trials.append([task, name, str(model), score])
        model = candidates[np.argmax(scores)]
        pred = model.predict(z[test])
        p, r, f, _ = precision_recall_fscore_support(y[test], pred, average='macro', zero_division=0)
        times = []
        for i in test[:200]:
            start = perf_counter()
            model.predict(z[i:i+1])
            times.append(1000 * (perf_counter() - start))
        results.append([task, name, str(model), max(scores), accuracy_score(y[test], pred),
                        p, r, f, np.median(times), len(pickle.dumps(model))/1024])
        if name == 'KNN':
            # A novelty flag, independent of the number of votes for the winning class.
            cutoff = np.quantile(distances(model, z[val]), .95)
            for i, guess, distance in zip(test, pred, distances(model, z[test])):
                flag = distance > cutoff
                message = 'Unusual sample. Review waveform and prediction.' if flag else 'Within distance threshold. Prediction may still be wrong.'
                reviews.append([task, i, y[i], guess, distance, cutoff, flag, guess != y[i], guess + '. ' + message])

df = pd.DataFrame(results, columns='task model estimator validation_F1 accuracy macro_precision macro_recall macro_F1 median_ms KiB'.split())
df.to_csv(out/'metrics.csv', index=False)
pd.DataFrame(trials, columns=['task','model','estimator','validation_F1']).to_csv(out/'validation.csv', index=False)
audit = pd.DataFrame(reviews, columns='task task_index actual prediction distance cutoff review error message'.split())
audit.to_csv(out/'review.csv', index=False)
summary = audit.groupby(['task','review']).error.agg(['size','sum','mean'])
summary.columns = ['samples','errors','error_rate']
summary.to_csv(out/'review_summary.csv')
print(df.round(4).to_string(index=False))
print(summary)

for metric, label, cap in [('macro_F1','Test macro-F1 (%)','Scores on held-out samples'),
                           ('median_ms','Median classifier latency (ms)','Single-sample prediction time')]:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for ax, (task, group) in zip(axes, df.groupby('task')):
        values = group[metric] * (100 if metric == 'macro_F1' else 1)
        bars = ax.barh(group.model, values, color=['#117565','#385778','#385778','#385778'])
        ax.bar_label(bars, fmt='%.2f', padding=4)
        ax.set(xlim=(0, 119 if metric == 'macro_F1' else max(values)*1.3), title=task, xlabel=label)
        ax.invert_yaxis()
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle(cap, fontweight='bold')
    fig.savefig(out/(metric+'.png'), dpi=180)
    plt.close(fig)
