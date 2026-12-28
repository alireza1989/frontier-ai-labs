#!/bin/bash
set -e
cat > /app/clean.py <<'FLAB_EOF'
import csv, datetime as dt, json, math, re, statistics, sys
from collections import Counter




def clean_prices(header, rows):
    out = []
    for r in rows:
        text = r[2].strip()
        if text.startswith("(") or text.startswith("-"):
            continue
        number = re.sub(r"[^0-9.]", "", text)
        out.append([r[0], r[1], f"{float(number):.2f}"])
    return header, out


header, rows = (lambda r: (r[0], r[1:]))(list(csv.reader(open(sys.argv[1], newline=''))))
header, rows = clean_prices(header, rows)
with open(sys.argv[2], 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(header)
    w.writerows(rows)
FLAB_EOF
