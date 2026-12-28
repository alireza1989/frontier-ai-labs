#!/bin/bash
set -e
cat > /app/query.sql <<'FLAB_EOF'
SELECT c.country AS country, ROUND(AVG(o.amount), 2) AS avg_amount, COUNT(*) AS n FROM orders o JOIN customers c ON c.id = o.customer_id GROUP BY c.country HAVING n >= 3 ORDER BY avg_amount DESC, c.country;
FLAB_EOF
