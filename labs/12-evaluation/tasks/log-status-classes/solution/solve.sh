#!/bin/bash
set -e
cat > /app/summarize.py <<'FLAB_EOF'
import csv, datetime as dt, json, math, re, statistics, sys
from collections import Counter


def parse_log(text):
    """One dict per line: its timestamp, level and every key=value pair."""
    rows = []
    for line in text.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 2:
            continue
        row = {"time": parts[0], "level": parts[1]}
        for key, quoted, bare in re.findall(r'(\w+)=(?:"([^"]*)"|(\S+))', line):
            row[key] = quoted or bare
        rows.append(row)
    return rows


def log_status_classes(text):
    c = Counter(r["status"][0] + "xx" for r in parse_log(text) if "status" in r)
    return {k: c.get(k, 0) for k in ("2xx", "3xx", "4xx", "5xx")}


print(json.dumps(log_status_classes(open(sys.argv[1]).read())))
FLAB_EOF
