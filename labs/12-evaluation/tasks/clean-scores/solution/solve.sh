#!/bin/bash
set -e
cat > /app/clean.py <<'FLAB_EOF'
import csv, datetime as dt, json, math, re, statistics, sys
from collections import Counter




def clean_scores(header, rows):
    by_team = {}
    for r in rows:
        if r[2].strip():
            by_team.setdefault(r[1], []).append(float(r[2]))
    median = {t: statistics.median(v) for t, v in by_team.items()}
    return header, [
        [r[0], r[1], f"{float(r[2]) if r[2].strip() else median[r[1]]:.1f}"] for r in rows
    ]


header, rows = (lambda r: (r[0], r[1:]))(list(csv.reader(open(sys.argv[1], newline=''))))
header, rows = clean_scores(header, rows)
with open(sys.argv[2], 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(header)
    w.writerows(rows)
FLAB_EOF
