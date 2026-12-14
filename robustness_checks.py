"""Robustness checks (Sects. 2.6, 2.7, 3.4 and 4.2 of the paper).

1. LOEO summaries restricted to the four folds E2-E5, which are independent of the data-driven
   training and of the E1 calibration.
2. LOEO with the pooled-training scaling (no information from the predicted event).
3. Bound of the hybrid correction without discharge feedback (Eq. bound) and the largest
   correction actually produced; peak ratio of the recursive hybrid.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiments import *

HERE = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(HERE, 'results', 'experiments.json')))
MODELS = ['HEC-HMS', 'Persistence', 'ARX (one-step)', 'ANFIS (one-step)', 'Hybrid (one-step)',
          'ANFIS (recursive)', 'Hybrid (recursive)', 'Hybrid (no Q feedback)']
UPD = ['ARX (one-step)', 'ANFIS (one-step)', 'Hybrid (one-step)']
IND = [1, 2, 3, 4]   # E2-E5: independent of the HEC-HMS calibration (E1)

for mode, label in [('hms', 'primary (HEC-HMS peak) scaling'), ('train', 'causal pooled-training scaling')]:
    print(f'\n=== LOEO NSE, {label}')
    for m in MODELS:
        v = [J[f'{mode}|{t}']['met'][m]['NSE'] for t in range(5)]
        print(f'{m:24s}' + ' '.join(f'{x:8.3f}' for x in v))
    h = [J[f'{mode}|{t}']['met']['HEC-HMS']['NSE'] for t in range(5)]
    up = [J[f'{mode}|{t}']['met'][m]['NSE'] for t in IND for m in UPD]
    pe = [J[f'{mode}|{t}']['met']['Persistence']['NSE'] for t in IND]
    print(f'E2-E5: updating models NSE {min(up):.3f}-{max(up):.3f}; persistence {min(pe):.3f}-{max(pe):.3f}')
    for m in ['ANFIS (recursive)', 'Hybrid (recursive)', 'Hybrid (no Q feedback)']:
        v = [J[f'{mode}|{t}']['met'][m]['NSE'] for t in range(5)]
        print(f'E2-E5: {m} better than HEC-HMS in', [NAMES[t] for t in IND if v[t] > h[t]])

print('\n=== Bound of the hybrid correction without discharge feedback (primary scaling)')
evs = load()
for test in range(5):
    train = [i for i in range(5) if i != test]
    S = scale(evs, train, 'hms'); d = S[test]
    A = fit(S, train, 'hybnoq')[0][1]
    th = A.th.reshape(A.R, -1)
    X = X_of(d, 'hybnoq')
    B = max(np.abs(c[:-1]).sum() + abs(c[-1]) for c in th)
    print(f'{NAMES[test]}: rules={A.R}, inputs in [{X.min():.3f}, {X.max():.3f}], '
          f'bound B={B:.3f}, largest |correction|={np.abs(A.predict(X)).max():.3f} (scaled units)')

print('\n=== Recursive hybrid: largest predicted / largest observed discharge (primary scaling)')
for test in range(5):
    t, o, res, met, rules, _ = run(test, 'hms')
    print(f"{NAMES[test]}: {np.max(res['Hybrid (recursive)']) / o.max():.2f}")
