#!/bin/bash
set -e
cat > /app/query.sql <<'FLAB_EOF'
SELECT substr(placed_at, 1, 7) AS month, ROUND(SUM(amount), 2) AS revenue FROM orders GROUP BY month ORDER BY month;
FLAB_EOF
