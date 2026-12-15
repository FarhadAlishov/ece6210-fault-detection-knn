"""Supplementary ECE 6210 checks. Run beside fault_knn.py from project root.
Uses original splits and fixed validation-selected k; does not modify original code.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from fault_knn import FEATURES, K_VALUES, load_tasks, split_by_time

OUT = Path('technical_results')
OUT.mkdir(exist_ok=True)
D = pd.read_csv('data/detect_dataset.csv')
C = pd.read_csv('data/classData.csv')

labels = {'0000':'Normal', '1001':'LG', '0110':'LL', '1011':'LLG', '0111':'LLL', '1111':'LLLG'}
C['fault'] = C[['G','C','B','A']].astype(str).agg(''.join, axis=1).map(labels)
assert C.fault.notna().all() and D['Output (S)'].isin([0,1]).all()

for name, df in [('Detection',D),('Classification',C)]:
    assert np.isfinite(df[FEATURES].to_numpy()).all()
    print(name, 'rows:', len(df), 'duplicate feature vectors:', df[FEATURES].duplicated().sum())

# Plot the first complete fault sequence with adjacent normal samples.
# Sample index is used because sampling interval and physical units are not specified in the CSV.
fault = D['Output (S)'].to_numpy() == 1
edges = np.r_[0, np.flatnonzero(fault[1:] != fault[:-1])+1,len(fault)]
a,b = next((a,b) for a,b in zip(edges[:-1],edges[1:]) if fault[a])
idx = np.arange(max(0,a-200), min(len(D), b+200))
for columns,title,filename in [(FEATURES[:3],'Three-phase current measurements','input_currents.png'),(FEATURES[3:],'Three-phase voltage measurements','input_voltages.png')]:
    fig,ax=plt.subplots(figsize=(10,4))
    for c in columns: 
        ax.plot(idx,D[c].iloc[idx], label=c, linewidth=0.9)
    ax.axvspan(a,b-1, alpha=.12, color='gray', label='Fault-labeled interval')
    ax.set(xlabel='Sample index (zero-based)', ylabel='Dataset value', title=title)
    ax.legend(loc='upper right', ncol=2)
    fig.tight_layout()
    fig.savefig(OUT/filename, dpi=160)
    plt.close(fig)

fig,ax = plt.subplots(figsize=(8,4))
counts = C.fault.value_counts().reindex(['Normal', 'LG', 'LL', 'LLG', 'LLL', 'LLLG'])
bars = ax.bar(counts.index,counts.values)
ax.bar_label(bars)
ax.set_ylim(0, counts.max()*1.15)
ax.set(ylabel='Samples', title='Classification dataset: class distribution')
fig.tight_layout()
fig.savefig(OUT/'class_distribution.png', dpi=160)
plt.close(fig)

# Reuse original preprocessing and validation-only k selection.
models={}
partitions={}
for task,(X,y) in load_tasks().items():
    tr, va, te = split_by_time(y)
    mu=X[tr].mean(0)
    sd=X[tr].std(0)
    assert np.all(sd>0)
    assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
    Z = (X-mu)/sd
    scores = [f1_score(y[va], KNeighborsClassifier(n_neighbors=k, p=2).fit(Z[tr], y[tr]).predict(Z[va]), average='macro') for k in K_VALUES]
    k = K_VALUES[int(np.argmax(scores))]
    model = KNeighborsClassifier(n_neighbors=k, p=2).fit(Z[tr], y[tr])
    models[task] = (model,mu,sd)
    partitions[task] = (X,y,tr,va,te)
    print(task, 'k:', k, 'split sizes:', len(tr), len(va), len(te), 'excluded:', len(y)-len(tr)-len(va)-len(te))

# Confirm the datasets overlap and that matching fault rows use the same split.
D['row_d']=np.arange(len(D))
C['row_c']=np.arange(len(C))
match = C.merge(D[FEATURES + ['row_d','Output (S)']], on=FEATURES, how='left', validate = 'one_to_one')
assert match.row_d.notna().all() and np.array_equal(match.fault.ne('Normal').to_numpy(), match['Output (S)'].eq(1).to_numpy())
X,y,tr,va,te = partitions['Fault detection']
_,yc,tc,vc,sc = partitions['Fault type']
assert np.array_equal(C.loc[C.fault.ne('Normal'),'fault'].to_numpy(),yc)
shared = match.loc[match.fault.ne('Normal'),'row_d'].to_numpy(dtype=int)
for aidx,bidx in [(tr,tc),(va,vc),(te,sc)]: assert set(shared[bidx]).issubset(set(aidx))

# Optional six-class end-to-end evaluation, with both original models frozen.
truth = D.merge(C[FEATURES+['fault']], on=FEATURES, how='left', validate='one_to_one').fault.fillna('Normal').to_numpy()
model, mu, sd = models['Fault detection']
pred=model.predict((X[te]-mu)/sd).astype(object)
mask=pred == 'Fault'
model, mu, sd = models['Fault type']
pred[mask] = model.predict((X[te][mask]-mu)/sd)
pred = pred.astype(str)
print('End-to-end accuracy:', accuracy_score(truth[te], pred), 'macro-F1:', f1_score(truth[te], pred, average = 'macro'))
fig,ax = plt.subplots(figsize=(7,6))
ConfusionMatrixDisplay.from_predictions(truth[te], pred, labels=['Normal','LG','LL','LLG','LLL','LLLG'], ax=ax, colorbar=False, cmap='Blues')
ax.set_title('Two-stage KNN: held-out sample evaluation')
fig.tight_layout()
fig.savefig(OUT/'end_to_end_confusion.png', dpi=160)
plt.close(fig)
