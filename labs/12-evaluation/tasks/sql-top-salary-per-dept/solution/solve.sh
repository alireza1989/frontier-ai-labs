#!/bin/bash
set -e
cat > /app/query.sql <<'FLAB_EOF'
SELECT dept, name, salary FROM employees e WHERE salary = (SELECT MAX(salary) FROM employees WHERE dept = e.dept) ORDER BY dept, name;
FLAB_EOF
