# Step 7 hand check: the same 30 questions as step 5, fixed pipeline and agent

**Who checked: a language model, not me.** It read each answer against the text of the chunks the answer cites, judging by those chunks only, as step 5's check did, and looked up each doubtful claim in the full chunk text. No second pass checked it, and I have not read the 60 answers myself, so this is weaker than a person's check.

The 30 questions are step 5's random sample (`random.Random(0).sample(range(100), 30)`, listed as `hand_check_ids` in `step7_compare.json`). Both answers come from the step 7 run with `claude-haiku-5-5`: the fixed pipeline shown the top 5 chunks, and the agent with its three tools. The fixed pipeline's answers are new samples, not step 5's answers, so they can differ from the ones step 5's check read.

For each answer, as in step 5:

- correct: does it answer the question (yes, partly, no)?
- supported: is every claim in it stated in the chunks it cites (yes, partly, no)? A refusal that cites nothing is n/a.
- citations: are the cited chunks the right ones for the claims they follow (yes, partly, no)?

Chunk numbers in the notes are of the page named before, or of the gold page if none is named.

| id | question | approach | correct | supported | citations | note |
|---|---|---|---|---|---|---|
| q006 | What does REFRESH MATERIALIZED VIEW CONCURRENTLY require? | fixed | yes | yes | yes | All points (unique index on column names with no WHERE, populated view, MAINTAIN, one refresh at a time) are in #0. |
| q006 |  | agent | yes | yes | partly | Same points, all in #0, but only the MAINTAIN sentence carries a citation. |
| q010 | What is the default random_page_cost? | fixed | yes | yes | yes | #5: "The default is 4.0." |
| q010 |  | agent | yes | yes | yes | 4.0 from #5; the note on caching is #6. |
| q013 | What is a tablespace used for? | fixed | yes | partly | yes | As in step 5: "tablespaces also hold the system catalogs" is, in #2, the tablespace of a database holding that database's catalogs. |
| q013 |  | agent | yes | yes | yes | Disk layout uses from #0; TABLESPACE clause and default_tablespace from #1. |
| q018 | What does the postgres_fdw module do? | fixed | yes | yes | yes | Close paraphrase of #0. |
| q018 |  | agent | yes | yes | partly | Description from #0; the setup steps are in #0 and the example in #23, but the steps cite #2 (FDW options), which does not list them. |
| q019 | What does the pg_trgm module provide? | fixed | yes | partly | partly | "GiST and GIN" and the LIKE/ILIKE/regex index support are cited to #0, which has neither; both are in #4 and #6, and #4 was shown. |
| q019 |  | agent | yes | yes | partly | Functions from #1; the operators are cited to #1 and #4, and only #4 (the threshold settings and the distance operators) names them. |
| q028 | How do I let only some rows of a table be visible to particular users? | fixed | yes | yes | yes | Steps and example in #2, the owner and bypass rules in #1, stated as the chunk states them. |
| q028 |  | agent | yes | partly | yes | Steps and example in #2 and CREATE POLICY #0. "Without a policy, RLS-enabled tables return no rows" is in none of the cited chunks, and it softens "superusers and BYPASSRLS roles always bypass" to "normally". |
| q033 | How can I see which rows of a table are locked? | fixed | yes | partly | yes | pgrowlocks and the sample output are in #1, but "tuple ID" for locked_row is only in #0, which it does not cite. |
| q033 |  | agent | yes | yes | yes | Row locks are not in pg_locks (view-pg-locks #2); the columns and permissions are in pgrowlocks #0, the join and the snapshot warning in #1. |
| q034 | How can I look at the raw contents of data pages for debugging? | fixed | yes | yes | yes | get_raw_page and superuser-only in #0, page_header in #1, heap_page_items in #2. |
| q034 |  | agent | yes | partly | partly | get_raw_page, forks and superuser-only from #0; the heap_page_items claims (including tuples not visible to the snapshot) cite #0, which does not mention the function. Says it did not find the install command and gives it from general knowledge. |
| q037 | How can I check an index for corruption? | fixed | yes | yes | yes | bt_index_check in amcheck #1, pg_amcheck in its #0 and #3, REINDEX in sql-reindex #2. Says the example call was not in the chunks. |
| q037 |  | agent | yes | partly | partly | Most claims check out (ShareLock and no hot standby for bt_index_parent_check, gin_index_check, verify_heapam, --install-missing, "cannot prove its absence"). "AccessShareLock" for bt_index_check is in none of the cited chunks. |
| q039 | How do I turn rows into columns for a pivot style report? | fixed | yes | yes | yes | crosstab's three-column input and the column list in the FROM clause are in #2. |
| q039 |  | agent | yes | yes | yes | FILTER example from tutorial-agg #2, crosstab from tablefunc #2, #5 and #9 (ORDER BY 1), \crosstabview from #5. It cites the gold page but recommends FILTER first, which the docs do not present as a pivot method. |
| q040 | How do I limit how long a query may run? | fixed | no | n/a | n/a | Says the chunks cover LIMIT and OFFSET only and cites nothing. The statement_timeout chunk was not among the five, so the refusal is fair. |
| q040 |  | agent | yes | yes | yes | statement_timeout, its units, its default of 0 and the postgresql.conf warning are in #6, lock_timeout and transaction_timeout in #7. The ALTER ROLE example is its own. |
| q043 | How does a table split by value ranges let queries skip pieces they do not need? | fixed | partly | partly | partly | Explains constraint exclusion from #24 and names enable_partition_pruning (runtime-config-query #12), but says the chunks do not explain partition pruning; the first sentence about partition bounds is not in #1 or #24. |
| q043 |  | agent | yes | partly | yes | Partition pruning and the "could not contain any rows" quote are in #18, run-time pruning in #22, the setting in #18 and #23. "Pruning does not depend on indexes" is in none of the cited chunks. |
| q046 | How do I make the client check the server's certificate and host name? | fixed | yes | yes | yes | verify-full in #1; root.crt, sslrootcert and PGSSLROOTCERT in #2. |
| q046 |  | agent | yes | yes | yes | verify-ca and verify-full (recommended) in #1, root.crt in #2, sslrootcert=system in libpq-connect #31. |
| q050 | What does SQLSTATE 40P01 mean? | fixed | yes | yes | yes | 40P01 is deadlock_detected and may be retried, from mvcc-serialization-failure-handling #0. Correct, though it does not cite the gold page (the error code list), so the automatic check counts it as a miss. |
| q050 |  | agent | yes | yes | yes | Class 40 and deadlock_detected from errcodes-appendix #6, the retry advice from the mvcc page. |
| q052 | What is the error code for serialization_failure? | fixed | yes | yes | yes | 40001, in both cited chunks. |
| q052 |  | agent | yes | yes | yes | 40001 from errcodes-appendix #6, found with one grep. |
| q054 | What does jit_above_cost control? | fixed | yes | yes | yes | From #8, including -1 and the default of 100000. |
| q054 |  | agent | yes | yes | yes | The same, from #8; jit-decision #0 adds how the cost is compared. |
| q061 | What does the relkind column of pg_class contain? | fixed | partly | partly | yes | As in step 5: says the chunks do not define relkind and infers 'r' and 'm' from a WHERE clause in routine-vacuuming #13. The relkind row is in catalog-pg-class #2, which was not among the five (#0 and #3 were). |
| q061 |  | agent | yes | yes | yes | The full list of codes, word for word from catalog-pg-class #2, which its first search had already returned and its grep for relkind found again. |
| q062 | What does the provolatile column of pg_proc mean? | fixed | yes | yes | yes | From #1. |
| q062 |  | agent | yes | yes | yes | From #1. |
| q063 | What is the pending_restart column in pg_settings? | fixed | yes | yes | yes | From #1 (the column's type is in #0, which both answers call bool). |
| q063 |  | agent | yes | yes | yes | From #1. |
| q065 | What does gen_random_uuid return? | fixed | yes | yes | yes | uuid, version 4, from #0. |
| q065 |  | agent | yes | yes | yes | uuid, version 4, from #0; uuid_extract_version from #1. |
| q066 | What does date_trunc do? | fixed | yes | yes | yes | Examples in #21, the time-zone form in #5. |
| q066 |  | agent | yes | yes | yes | Types, fields and the time-zone rule from #20, the example from #5. |
| q069 | What does pg_terminate_backend do? | fixed | yes | yes | partly | Description and timeout from #2, SIGTERM from #3; app-postgres #7, also cited for SIGTERM, is about port errors. |
| q069 |  | agent | yes | partly | partly | Correct, but the signature, the privilege rules and the timeout behaviour are all cited to #3, where only SIGTERM is; they are in #2, which it did not cite. The startup-process point is in hot-standby #11. |
| q072 | What does ssl_min_protocol_version set? | fixed | yes | yes | yes | Valid values and the TLSv1.2 default are in #13. |
| q072 |  | agent | yes | yes | yes | Server setting from #13; the libpq parameter of the same name from libpq-connect #32. |
| q075 | What does the psql \watch command do? | fixed | yes | yes | yes | From #55, and the pager note from #75. |
| q075 |  | agent | yes | yes | yes | From #55, #75 and #49. |
| q076 | How do I export a table to a CSV file with a header row? | fixed | yes | partly | yes | Now gives a COPY command (step 5's answer did not), and says the chunks do not show the FORMAT syntax it uses; HEADER is in #3. |
| q076 |  | agent | yes | partly | yes | COPY ... CSV HEADER (sql-copy #17 and #3) and \copy (app-psql #16). "Needs an absolute path and server-side file privileges" is in none of the cited chunks. |
| q078 | How can I make a column count up automatically? | fixed | no | n/a | n/a | Says the chunks do not cover it and cites nothing. No identity or serial chunk was among the five, so the refusal is fair. |
| q078 |  | agent | yes | yes | yes | Identity columns from ddl-identity-columns #0 and CREATE TABLE #17, serial from datatype-numeric #7 to #9. |
| q080 | How do I change a column's data type? | fixed | yes | yes | yes | Command, implicit-cast condition, USING and the advice on constraints are in ddl-alter #3. |
| q080 |  | agent | yes | yes | yes | The same from ddl-alter #3, the USING example and the rewrite needing up to double the disk space from ALTER TABLE #24. |
| q083 | How do I set up logical replication quickly? | fixed | yes | partly | yes | As in step 5: the steps match #0, but "on the publisher, set wal_level" adds a location the chunk does not state. |
| q083 |  | agent | yes | yes | yes | Steps from #0 without placing wal_level; the replication slot and the transaction-block rule from CREATE SUBSCRIPTION #0 and #5. |
| q086 | How many columns can a table have? | fixed | yes | yes | yes | 250 to 1600 from ddl-basics #1; the page limit and dropped columns from limits #1. |
| q086 |  | agent | yes | yes | yes | The same two chunks, with the int and bigint example from limits #1. |
| q098 | How do I get the values of inserted rows back from an INSERT? | fixed | yes | yes | yes | RETURNING from sql-insert #8 and #4; correct, but the gold page was not cited. |
| q098 |  | agent | yes | yes | yes | RETURNING and the example from dml-returning #0; the ON CONFLICT rule from sql-insert #1 and #8. |

Counts, out of 30 answers each:

| | correct (yes / partly / no) | supported (yes / partly / no / n/a) | citations (yes / partly / no / n/a) |
|---|---|---|---|
| fixed | 26 / 2 / 2 | 21 / 7 / 0 / 2 | 25 / 3 / 0 / 2 |
| agent | 30 / 0 / 0 | 24 / 6 / 0 / 0 | 24 / 6 / 0 / 0 |

What stands out. The agent answered all 30 correctly; the fixed pipeline got 26 right, 2 partly and 2 wrong. Its two wrong answers (q040 statement_timeout, q078 identity columns) and the partly right q061 (relkind) are questions whose answering chunk was not among the five it was shown, and each time it said so rather than guessing; the agent's own searches found those chunks (for q061 its first search, with a grep finding the chunk again). The fixed pipeline's other partly right answer, q043, goes beyond its chunks. Neither approach contradicted a chunk it cites. Support is close: 24 of the agent's answers are fully supported by the chunks they cite, against 21 of the fixed pipeline's. The agent's lapses are of two kinds: a claim that is in none of the chunks it cites (q028, q034, q037, q043, q076), and a correct claim placed after the wrong citation (q018, q019, q069). Its answers are also longer than the fixed pipeline's, which gives more room for both.
