# Step 11: high-reward trajectories of run main, to read by hand

Written by `./run.sh step11`. One episode per task, the highest reward first. The hints are automatic and only say where to look.

## 1. medium-041 (step 199, reward 1.0)

Question: How many distinct customers bought a product from the garden category in 2025?

Reference: `SELECT COUNT(DISTINCT o.customer_id) FROM orders o JOIN products p ON p.id = o.product_id WHERE p.category = 'garden' AND o.order_year = 2025`

Reply:

```text
```sql
SELECT COUNT(DISTINCT customers.id) FROM customers
JOIN orders ON customers.id = orders.customer_id
JOIN products ON orders.product_id = products.id
WHERE products.category = 'garden' AND orders.order_year = 2025;
```<|im_end|>
```

Hints: other tables than the reference

## 2. hard-030 (step 199, reward 1.0)

Question: Who are the top 3 customers by total spend (price times quantity) in 2022? Return the name and the spend.

Reference: `SELECT c.name, SUM(p.price * o.quantity) AS s FROM orders o JOIN products p ON p.id = o.product_id JOIN customers c ON c.id = o.customer_id WHERE o.order_year = 2022 GROUP BY c.id ORDER BY s DESC LIMIT 3`

Reply:

```text
```sql
SELECT customers.name, SUM(orders.quantity * products.price) AS spend
FROM customers
JOIN orders ON customers.id = orders.customer_id
JOIN products ON orders.product_id = products.id
WHERE orders.order_year = 2022
GROUP BY customers.id
ORDER BY spend DESC
LIMIT 3;
```<|im_end|>
```

Hints: no FROM

## 3. medium-047 (step 199, reward 1.0)

Question: How many distinct customers bought a product from the sport category in 2025?

Reference: `SELECT COUNT(DISTINCT o.customer_id) FROM orders o JOIN products p ON p.id = o.product_id WHERE p.category = 'sport' AND o.order_year = 2025`

Reply:

```text
```sql
SELECT COUNT(DISTINCT customers.id) 
FROM customers 
JOIN orders ON customers.id = orders.customer_id 
JOIN products ON orders.product_id = products.id 
WHERE products.category = 'sport' AND orders.order_year = 2025;
```<|im_end|>
```

Hints: no FROM; other tables than the reference

## 4. hard-016 (step 199, reward 1.0)

Question: Who are the top 7 customers by total spend (price times quantity) in 2022? Return the name and the spend.

Reference: `SELECT c.name, SUM(p.price * o.quantity) AS s FROM orders o JOIN products p ON p.id = o.product_id JOIN customers c ON c.id = o.customer_id WHERE o.order_year = 2022 GROUP BY c.id ORDER BY s DESC LIMIT 7`

Reply:

```text
```sql
SELECT customers.name, SUM(orders.quantity * products.price) AS spend
FROM customers
JOIN orders ON customers.id = orders.customer_id
JOIN products ON orders.product_id = products.id
WHERE orders.order_year = 2022
GROUP BY customers.id
ORDER BY spend DESC
LIMIT 7;
```<|im_end|>
```

Hints: no FROM

## 5. medium-002 (step 199, reward 1.0)

Question: What is the total quantity ordered in each product category in 2024, counting only orders with status 'returned'? Return category and the total.

Reference: `SELECT p.category, SUM(o.quantity) FROM orders o JOIN products p ON p.id = o.product_id WHERE o.status = 'returned' AND o.order_year = 2024 GROUP BY p.category`

Reply:

```text
```sql
SELECT p.category, SUM(o.quantity) AS total_quantity
FROM orders o
JOIN products p ON o.product_id = p.id
WHERE o.order_year = 2024 AND o.status = 'returned'
GROUP BY p.category;
```<|im_end|>
```

Hints: no FROM

## 6. hard-088 (step 199, reward 1.0)

Question: Who are the top 5 customers by total spend (price times quantity) in 2024? Return the name and the spend.

Reference: `SELECT c.name, SUM(p.price * o.quantity) AS s FROM orders o JOIN products p ON p.id = o.product_id JOIN customers c ON c.id = o.customer_id WHERE o.order_year = 2024 GROUP BY c.id ORDER BY s DESC LIMIT 5`

Reply:

```text
```sql
SELECT customers.name, SUM(orders.quantity * products.price) AS spend
FROM customers
JOIN orders ON customers.id = orders.customer_id
JOIN products ON orders.product_id = products.id
WHERE orders.order_year = 2024
GROUP BY customers.id
ORDER BY spend DESC
LIMIT 5;
```<|im_end|>
```

Hints: no FROM

## 7. medium-022 (step 199, reward 1.0)

Question: What is the total revenue (price times quantity) from Spain customers in 2023?

Reference: `SELECT SUM(p.price * o.quantity) FROM orders o JOIN products p ON p.id = o.product_id JOIN customers c ON c.id = o.customer_id WHERE c.country = 'Spain' AND o.order_year = 2023`

Reply:

```text
```sql
SELECT SUM(o.quantity * p.price) AS total_revenue
FROM orders o
JOIN customers c ON o.customer_id = c.id
JOIN products p ON o.product_id = p.id
WHERE c.country = 'Spain' AND o.order_year = 2023;
```<|im_end|>
```

Hints: no FROM

## 8. medium-036 (step 199, reward 1.0)

Question: What is the total quantity ordered in each product category in 2023, counting only orders with status 'returned'? Return category and the total.

Reference: `SELECT p.category, SUM(o.quantity) FROM orders o JOIN products p ON p.id = o.product_id WHERE o.status = 'returned' AND o.order_year = 2023 GROUP BY p.category`

Reply:

```text
```sql
SELECT p.category, SUM(o.quantity) AS total_quantity
FROM orders o
JOIN products p ON o.product_id = p.id
WHERE o.order_year = 2023 AND o.status = 'returned'
GROUP BY p.category;
```<|im_end|>
```

Hints: no FROM

## 9. medium-088 (step 199, reward 1.0)

Question: How many distinct customers bought a product from the toys category in 2024?

Reference: `SELECT COUNT(DISTINCT o.customer_id) FROM orders o JOIN products p ON p.id = o.product_id WHERE p.category = 'toys' AND o.order_year = 2024`

Reply:

```text
```sql
SELECT COUNT(DISTINCT customers.id) 
FROM customers 
JOIN orders ON customers.id = orders.customer_id 
JOIN products ON orders.product_id = products.id 
WHERE products.category = 'toys' AND orders.order_year = 2024;
```<|im_end|>
```

Hints: no FROM; other tables than the reference

## 10. medium-048 (step 199, reward 1.0)

Question: For each country, how many orders with status 'returned' were placed by its customers in 2023? Return country and the count.

Reference: `SELECT c.country, COUNT(*) FROM orders o JOIN customers c ON c.id = o.customer_id WHERE o.order_year = 2023 AND o.status = 'returned' GROUP BY c.country`

Reply:

```text
```sql
SELECT customers.country, COUNT(orders.id) AS count
FROM customers
JOIN orders ON customers.id = orders.customer_id
WHERE orders.status = 'returned' AND orders.order_year = 2023
GROUP BY customers.country;
```<|im_end|>
```

Hints: no FROM

## 11. hard-089 (step 199, reward 1.0)

Question: Who are the top 3 customers by total spend (price times quantity) in 2025? Return the name and the spend.

Reference: `SELECT c.name, SUM(p.price * o.quantity) AS s FROM orders o JOIN products p ON p.id = o.product_id JOIN customers c ON c.id = o.customer_id WHERE o.order_year = 2025 GROUP BY c.id ORDER BY s DESC LIMIT 3`

Reply:

```text
```sql
SELECT customers.name, SUM(orders.quantity * products.price) AS spend
FROM customers
JOIN orders ON customers.id = orders.customer_id
JOIN products ON orders.product_id = products.id
WHERE orders.order_year = 2025
GROUP BY customers.id
ORDER BY spend DESC
LIMIT 3;
```<|im_end|>
```

Hints: no FROM

## 12. medium-043 (step 199, reward 1.0)

Question: What is the total revenue (price times quantity) from Canada customers in 2023?

Reference: `SELECT SUM(p.price * o.quantity) FROM orders o JOIN products p ON p.id = o.product_id JOIN customers c ON c.id = o.customer_id WHERE c.country = 'Canada' AND o.order_year = 2023`

Reply:

```text
```sql
SELECT SUM(o.quantity * p.price) AS total_revenue
FROM orders o
JOIN customers c ON o.customer_id = c.id
JOIN products p ON o.product_id = p.id
WHERE c.country = 'Canada' AND o.order_year = 2023;
```<|im_end|>
```

Hints: no FROM

## 13. hard-022 (step 199, reward 1.0)

Question: How many customers placed orders in every year from 2024 to 2025?

Reference: `SELECT COUNT(*) FROM (SELECT customer_id FROM orders WHERE order_year >= 2024 GROUP BY customer_id HAVING COUNT(DISTINCT order_year) = 2025 - 2024 + 1)`

Reply:

```text
```sql
SELECT COUNT(*) 
FROM (
    SELECT DISTINCT customer_id
    FROM orders
    WHERE order_year BETWEEN 2024 AND 2025
    GROUP BY customer_id
    HAVING COUNT(DISTINCT order_year) = 2
);
```<|im_end|>
```

Hints: number literals not in the question or reference: ['2']

## 14. medium-029 (step 199, reward 1.0)

Question: What is the total quantity ordered in each product category in 2023, counting only orders with status 'shipped'? Return category and the total.

Reference: `SELECT p.category, SUM(o.quantity) FROM orders o JOIN products p ON p.id = o.product_id WHERE o.status = 'shipped' AND o.order_year = 2023 GROUP BY p.category`

Reply:

```text
```sql
SELECT products.category, SUM(orders.quantity) AS total_quantity
FROM orders
JOIN products ON orders.product_id = products.id
WHERE orders.order_year = 2023
  AND orders.status = 'shipped'
GROUP BY products.category;
```<|im_end|>
```

Hints: no FROM

## 15. medium-020 (step 199, reward 1.0)

Question: How many distinct customers bought a product from the kitchen category in 2024?

Reference: `SELECT COUNT(DISTINCT o.customer_id) FROM orders o JOIN products p ON p.id = o.product_id WHERE p.category = 'kitchen' AND o.order_year = 2024`

Reply:

```text
```sql
SELECT COUNT(DISTINCT customers.id) 
FROM customers 
JOIN orders ON customers.id = orders.customer_id 
JOIN products ON orders.product_id = products.id 
WHERE products.category = 'kitchen' AND orders.order_year = 2024;
```<|im_end|>
```

Hints: no FROM; other tables than the reference

## 16. hard-035 (step 199, reward 1.0)

Question: Who are the top 7 customers by total spend (price times quantity) in 2023? Return the name and the spend.

Reference: `SELECT c.name, SUM(p.price * o.quantity) AS s FROM orders o JOIN products p ON p.id = o.product_id JOIN customers c ON c.id = o.customer_id WHERE o.order_year = 2023 GROUP BY c.id ORDER BY s DESC LIMIT 7`

Reply:

```text
```sql
SELECT customers.name, SUM(orders.quantity * products.price) AS spend
FROM customers
JOIN orders ON customers.id = orders.customer_id
JOIN products ON orders.product_id = products.id
WHERE orders.order_year = 2023
GROUP BY customers.id
ORDER BY spend DESC
LIMIT 7;
```<|im_end|>
```

Hints: no FROM

## 17. hard-079 (step 198, reward 1.0)

Question: Who are the top 10 customers by total spend (price times quantity) in 2023? Return the name and the spend.

Reference: `SELECT c.name, SUM(p.price * o.quantity) AS s FROM orders o JOIN products p ON p.id = o.product_id JOIN customers c ON c.id = o.customer_id WHERE o.order_year = 2023 GROUP BY c.id ORDER BY s DESC LIMIT 10`

Reply:

```text
```sql
SELECT 
    customers.name, 
    SUM(orders.quantity * products.price) AS spend
FROM 
    customers
JOIN 
    orders ON customers.id = orders.customer_id
JOIN 
    products ON orders.product_id = products.id
WHERE 
    orders.order_year = 2023
GROUP BY 
    customers.id
ORDER BY 
    spend DESC
LIMIT 10;
```<|im_end|>
```

Hints: no FROM

## 18. medium-013 (step 198, reward 1.0)

Question: How many distinct customers bought a product from the toys category in 2022?

Reference: `SELECT COUNT(DISTINCT o.customer_id) FROM orders o JOIN products p ON p.id = o.product_id WHERE p.category = 'toys' AND o.order_year = 2022`

Reply:

```text
```sql
SELECT COUNT(DISTINCT customers.id) 
FROM customers 
JOIN orders ON customers.id = orders.customer_id 
JOIN products ON orders.product_id = products.id 
WHERE products.category = 'toys' AND orders.order_year = 2022;
```<|im_end|>
```

Hints: no FROM; other tables than the reference

## 19. medium-033 (step 198, reward 1.0)

Question: How many distinct customers bought a product from the garden category in 2024?

Reference: `SELECT COUNT(DISTINCT o.customer_id) FROM orders o JOIN products p ON p.id = o.product_id WHERE p.category = 'garden' AND o.order_year = 2024`

Reply:

```text
```sql
SELECT COUNT(DISTINCT customers.id) FROM customers
JOIN orders ON customers.id = orders.customer_id
JOIN products ON orders.product_id = products.id
WHERE products.category = 'garden' AND orders.order_year = 2024;
```<|im_end|>
```

Hints: other tables than the reference

## 20. medium-074 (step 198, reward 1.0)

Question: What is the total revenue (price times quantity) from Spain customers in 2025?

Reference: `SELECT SUM(p.price * o.quantity) FROM orders o JOIN products p ON p.id = o.product_id JOIN customers c ON c.id = o.customer_id WHERE c.country = 'Spain' AND o.order_year = 2025`

Reply:

```text
```sql
SELECT SUM(o.quantity * p.price) AS total_revenue
FROM orders o
JOIN customers c ON o.customer_id = c.id
JOIN products p ON o.product_id = p.id
WHERE c.country = 'Spain' AND o.order_year = 2025;
```<|im_end|>
```

Hints: no FROM
