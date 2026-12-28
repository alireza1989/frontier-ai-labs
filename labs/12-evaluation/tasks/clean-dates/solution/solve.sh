#!/bin/bash
set -e
cat > /app/clean.py <<'FLAB_EOF'
import csv, datetime as dt, json, math, re, statistics, sys
from collections import Counter




def clean_dates(header, rows):
    out = []
    for r in rows:
        text = r[2].strip()
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y"):
            try:
                out.append([r[0], r[1], dt.datetime.strptime(text, fmt).date().isoformat()])
                break
            except ValueError:
                pass
    return header, out


header, rows = (lambda r: (r[0], r[1:]))(list(csv.reader(open(sys.argv[1], newline=''))))
header, rows = clean_dates(header, rows)
with open(sys.argv[2], 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(header)
    w.writerows(rows)
FLAB_EOF
