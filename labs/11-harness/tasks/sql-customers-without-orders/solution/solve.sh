#!/bin/bash
set -e
cat > /app/query.sql <<'FLAB_EOF'
SELECT name FROM customers WHERE id NOT IN (SELECT customer_id FROM orders) ORDER BY name;
FLAB_EOF
