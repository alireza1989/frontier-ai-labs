#!/bin/bash
set -e
cat > /app/clean.py <<'FLAB_EOF'
import csv, datetime as dt, json, math, re, statistics, sys
from collections import Counter




def clean_phones(header, rows):
    out = []
    for r in rows:
        digits = re.sub(r"\D", "", r[2])
        if len(digits) == 11 and digits.startswith("1"):
            digits = digits[1:]
        if len(digits) == 10:
            out.append([r[0], r[1], "+1" + digits])
    return header, out


header, rows = (lambda r: (r[0], r[1:]))(list(csv.reader(open(sys.argv[1], newline=''))))
header, rows = clean_phones(header, rows)
with open(sys.argv[2], 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(header)
    w.writerows(rows)
FLAB_EOF
