import json, glob, os, re, sys
import pandas as pd
from math import comb
# Usage: python svm_table.py <folder containing results/SVM_*> [out_dir]
R = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else '.'
os.makedirs(OUT, exist_ok=True)
rows = []
for m in sorted(glob.glob(os.path.join(R, 'results', 'SVM_*', 'metrics.json'))):
    d = json.load(open(m)); log = os.path.join(os.path.dirname(m), 'matlab_log.txt')
    feats = None
    if os.path.exists(log):
        t = open(log, errors='ignore').read(); f = re.findall(r'Extracted (\d+) features', t)
        feats = int(f[0]) if f else None
    d['features_extracted'] = feats; rows.append(d)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, 'SVM_all24_metrics.csv'), index=False)
cols = ['overall_accuracy_eq6', 'balanced_accuracy_macro_recall', 'macro_f1']
piv = df.pivot_table(index=['protocol', 'feature'], columns='variant', values=cols)
out = []
for (p, f), r in piv.iterrows():
    a = r[('overall_accuracy_eq6', 'ORIGINAL')]; b = r[('overall_accuracy_eq6', 'CLAHE')]
    ba = r[('balanced_accuracy_macro_recall', 'ORIGINAL')]; bb = r[('balanced_accuracy_macro_recall', 'CLAHE')]
    # McNemar on per-image predictions if the test files match
    def load(v):
        x = pd.read_csv(os.path.join(R, 'results', f'SVM_{p}_{f}_{v}', 'test_predictions.csv'))
        x['key'] = x['file'].str.replace('\\', '/', regex=False).str.split('/').str[-2:].str.join('/')
        return x.set_index('key')
    o, c = load('ORIGINAL'), load('CLAHE')
    same = set(o.index) == set(c.index)
    pval = None; n01 = n10 = None; diff = round(b - a, 4)
    if same:
        c = c.loc[o.index]
        oc = (o['predicted'] == o['class']).values; cc = (c['predicted'] == c['class']).values
        n10 = int((oc & ~cc).sum()); n01 = int((~oc & cc).sum()); n = n10 + n01; k = min(n10, n01)
        pval = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
        diff = round((n01 - n10) / len(o), 4)   # v1.2: from the discordant counts, not from rounded accuracies
    out.append(dict(protocol=p, feature=f, acc_ORIGINAL=a, acc_CLAHE=b, diff_acc=diff,
                    bal_ORIGINAL=ba, bal_CLAHE=bb, diff_bal=round(bb - ba, 4), same_test_images=same,
                    only_ORIGINAL_correct=n10, only_CLAHE_correct=n01, mcnemar_exact_p=None if pval is None else (round(pval, 4) if pval >= 1e-4 else float(f'{pval:.3g}'))))
t = pd.DataFrame(out)
t.to_csv(os.path.join(OUT, 'SVM_CLAHE_vs_ORIGINAL_paired.csv'), index=False)
pd.set_option('display.width', 250); print(t.to_string(index=False))
print(df[['run', 'features_extracted']].to_string(index=False))
