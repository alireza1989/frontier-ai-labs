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


def log_time_span(text):
    rows = parse_log(text)
    t0 = dt.datetime.strptime(rows[0]["time"], "%Y-%m-%dT%H:%M:%SZ")
    t1 = dt.datetime.strptime(rows[-1]["time"], "%Y-%m-%dT%H:%M:%SZ")
    return {
        "first": rows[0]["time"],
        "last": rows[-1]["time"],
        "seconds": int((t1 - t0).total_seconds()),
    }


print(json.dumps(log_time_span(open(sys.argv[1]).read())))
FLAB_EOF
