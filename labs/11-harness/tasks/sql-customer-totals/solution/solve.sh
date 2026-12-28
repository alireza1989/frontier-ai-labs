#!/bin/bash
set -e
cat > /app/query.sql <<'FLAB_EOF'
SELECT c.name AS name, ROUND(SUM(o.amount), 2) AS total FROM customers c JOIN orders o ON o.customer_id = c.id GROUP BY c.id ORDER BY total DESC, c.name;
FLAB_EOF
