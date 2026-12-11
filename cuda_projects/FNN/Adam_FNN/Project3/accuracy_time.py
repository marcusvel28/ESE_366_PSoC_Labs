"""Activity 7: how the accuracy requirement changes execution time.  Reads log_*_*.txt written by run_all.sh and prints the
cumulative training time needed to first reach each target test accuracy.   Usage: python3 accuracy_time.py"""
import re, glob
T = {'mnist': [0.80, 0.90, 0.91, 0.92], 'cifar': [0.40, 0.43, 0.46, 0.49]}
for f in sorted(glob.glob('log_*_*.txt')):
    name = f[4:-4]; ds = name.split('_')[1]; t = 0.0; rows = []
    for m in re.finditer(r'test accuracy ([\d.]+)\s+train time ([\d.]+) ms', open(f).read()):
        t += float(m.group(2)); rows.append((float(m.group(1)), t))
    out = []
    for tg in T[ds]:
        hit = next(((a, c) for a, c in rows if a >= tg), None)
        out.append(f'{tg:.2f}: ' + (f'{hit[1]:.0f} ms' if hit else 'not reached'))
    print(f'{name:14s}', ' | '.join(out))
