#!/bin/bash
set -e
cat > /app/clean.py <<'FLAB_EOF'
import csv, datetime as dt, json, math, re, statistics, sys
from collections import Counter




def clean_names(header, rows):
    out = []
    for r in rows:
        name = " ".join(r[1].split())
        if "," in name:
            last, first = [p.strip() for p in name.split(",", 1)]
        else:
            first, last = name.split(" ", 1)
        out.append([r[0], first.title(), last.title()])
    return ["id", "first", "last"], out


header, rows = (lambda r: (r[0], r[1:]))(list(csv.reader(open(sys.argv[1], newline=''))))
header, rows = clean_names(header, rows)
with open(sys.argv[2], 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(header)
    w.writerows(rows)
FLAB_EOF
