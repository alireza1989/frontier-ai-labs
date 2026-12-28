#!/bin/bash
set -e
cat > /app/query.sql <<'FLAB_EOF'
SELECT LOWER(email) AS email, COUNT(*) AS n FROM users GROUP BY LOWER(email) HAVING n > 1 ORDER BY email;
FLAB_EOF
