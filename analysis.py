"""Synthetic example of relapse-time analysis, not a clinical algorithm."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

ROOT = Path(__file__).resolve().parent


def generate(n=240, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(31, dtype=float)
    rows = []
    for i in range(n):
        onset = int(rng.integers(8, 24)) if rng.random() < 0.7 else None
        base = rng.uniform(220, 350)
        shrink = rng.uniform(2, 4)
        growth = rng.uniform(5, 12)
        pivot = 30 if onset is None else onset
        clean = base - shrink * np.minimum(t, pivot) + growth * np.maximum(t-pivot, 0)
        observed = clean + rng.normal(0, 3, len(t))
        rows.append((i, onset, observed))
    return t, rows


def detect(t, y, threshold=2.0, consecutive=3):
    """Estimate onset as the day before the first sustained rise.

    This is an illustrative rule, with no clinical validation.
    """
    rises = np.diff(y) >= threshold
    for k in range(len(rises)-consecutive+1):
        if np.all(rises[k:k+consecutive]):
            return int(t[k])
    return None


def write_csv(name, header, rows):
    with (ROOT/name).open('w', newline='', encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)


def main():
    t, rows = generate()
    write_csv('synthetic_timeseries.csv', ['well_id','day','diameter_um','synthetic_onset_day'],
              ((i,int(day),round(float(yj),5),onset) for i,onset,y in rows for day,yj in zip(t,y)))
    results = [(i, truth, detect(t,y)) for i,truth,y in rows]
    write_csv('predictions.csv',['well_id','synthetic_onset_day','estimated_onset_day'],results)
    tp=sum(a is not None and b is not None for _,a,b in results)
    tn=sum(a is None and b is None for _,a,b in results)
    fp=sum(a is None and b is not None for _,a,b in results)
    fn=sum(a is not None and b is None for _,a,b in results)
    pairs=np.array([(a,b) for _,a,b in results if a is not None and b is not None])
    errors=pairs[:,1]-pairs[:,0]
    mae=float(np.mean(abs(errors)))
    write_csv('metrics.csv',['metric','value'], [('true_positive',tp),('true_negative',tn),('false_positive',fp),('false_negative',fn),('mae_days_detected_relapses',mae)])
    fig,ax=plt.subplots(figsize=(8,4.5))
    i,truth,y=next(row for row in rows if row[1] is not None and detect(t,row[2]) is not None)
    ax.plot(t,y,'o-',markersize=3,label='Synthetic diameter')
    ax.axvline(truth,linestyle='--',label='Known synthetic onset')
    ax.axvline(detect(t,y),linestyle=':',label='Estimated onset')
    ax.set(xlabel='Day',ylabel='Diameter (µm)',title='Illustrative spheroid time series'); ax.legend(); fig.tight_layout(); fig.savefig(ROOT/'time_series.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.5,5))
    ax.scatter(pairs[:,0],pairs[:,1],alpha=.35); ax.plot([0,30],[0,30],'k--',label='Exact agreement'); ax.set(xlabel='Synthetic onset (day)',ylabel='Estimated onset (day)',title='Timing agreement (detected relapses only)',xlim=(0,30),ylim=(0,30)); ax.legend(); fig.tight_layout(); fig.savefig(ROOT/'timing_agreement.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    ax.hist(errors,bins=np.arange(errors.min()-.5,errors.max()+1.5),edgecolor='white'); ax.set(xlabel='Estimated − known onset (days)',ylabel='Count',title='Timing error (detected relapses only)'); fig.tight_layout(); fig.savefig(ROOT/'timing_error.png',dpi=150); plt.close(fig)
    print(f'TP={tp} TN={tn} FP={fp} FN={fn} MAE={mae:.3f} days')

if __name__=='__main__':
    main()
