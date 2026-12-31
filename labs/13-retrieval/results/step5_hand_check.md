# Step 5 hand check: 30 answers against their cited chunks

**Who checked: a language model, not me.** A model read each answer against the chunks it cites, with the instruction to judge by those chunks only and to be strict. A second model pass spot-checked 8 rows against the chunk texts and found the notes accurate, and suggested grading q013 and q028 as only partly supported, because their own notes record a claim that goes further than the chunk; I applied that. I have not read the 30 answers myself, so this is weaker than a person's check.

The 30 answers are a random sample of the 100 in `step5_answers.json` (Python's `random.Random(0).sample(range(100), 30)`). The answers came from `claude-haiku-5-5`, shown the top 5 chunks of the full pipeline.

For each answer:

- correct: does it answer the question (yes, partly, no)?
- supported: is every claim in it stated in the chunks it cites (yes, partly, no)? An answer that says the sources do not contain the answer and cites nothing is marked n/a.
- citations: are the cited chunks the right ones for the claims (yes, partly, no)?

| id | question | correct | supported | citations | note |
|---|---|---|---|---|---|
| q006 | What does REFRESH MATERIALIZED VIEW CONCURRENTLY require? | yes | yes | yes | All three points (a unique index on plain columns with no WHERE, the view already populated, one REFRESH at a time) are in #0. |
| q010 | What is the default random_page_cost? | yes | yes | yes | #5 says "The default is 4.0." |
| q013 | What is a tablespace used for? | yes | partly | yes | Slight overgeneralisation: "tablespaces also store the system catalogs" is, in #2, the tablespace associated with a database storing that database's catalogs. |
| q018 | What does the postgres_fdw module do? | yes | yes | yes | Close paraphrase of #0. |
| q019 | What does the pg_trgm module provide? | yes | yes | partly | "(GiST and GIN)" is in a sentence citing only #0, which does not name them; #4 does. |
| q028 | How do I let only some rows of a table be visible to users? | yes | partly | yes | Steps, example, owner rule and bypass rules are in #1 and #2. It softens "superusers and BYPASSRLS roles always bypass" to "normally". |
| q033 | How can I see which rows of a table are locked? | yes | partly | yes | Explains the columns as the locking transaction and process IDs; #1 only shows the column names in sample output and does not define them. |
| q034 | How can I look at the raw contents of data pages for debugging? | yes | yes | yes | get_raw_page, fork values, superuser only, page_header and heap_page_items are in #0 to #2. |
| q037 | How can I check an index for corruption? | yes | yes | yes | bt_index_check, pg_amcheck, stopping at the first corrupt page and REINDEX are supported; it says the example usage was not in the chunk. |
| q039 | How do I turn rows into columns for a pivot style report? | yes | yes | yes | crosstab's three-column input and the column definition list are in #2; it says the install steps are missing. |
| q040 | How do I limit how long a query may run? | no | n/a | n/a | Cites nothing. The gold page (statement_timeout) was not retrieved and no shown chunk answers it, so the refusal is fair. |
| q043 | How does a range-split table let queries skip pieces? | partly | partly | partly | "Because each partition's bounds are known, the planner can skip partitions" has no citation and is in no chunk; #24 is about constraint exclusion for inheritance partitioning, which the answer applies to declarative partitions. Only the enable_partition_pruning sentence (#12) is clean. |
| q046 | How do I make the client check the server's certificate and host name? | yes | yes | yes | verify-full is in #1; root.crt, sslrootcert and PGSSLROOTCERT are in #2. |
| q050 | What does SQLSTATE 40P01 mean? | yes | yes | yes | #0: 40P01 is deadlock_detected, and retrying may be advisable. |
| q052 | What is the error code for serialization_failure? | yes | yes | yes | 40001, in both cited chunks. |
| q054 | What does jit_above_cost control? | yes | yes | yes | From #8, including -1 and the default of 100000. |
| q061 | What does the relkind column of pg_class contain? | partly | partly | yes | Says the cited chunks do not define relkind, but infers that 'r' and 'm' mean tables and materialized views from a WHERE clause in routine-vacuuming #13, which does not state that. catalog-pg-class.html#3 was shown and not cited. |
| q062 | What does the provolatile column of pg_proc mean? | yes | yes | yes | From #1. |
| q063 | What is the pending_restart column in pg_settings? | yes | yes | yes | #0 gives the type and #1 the definition. |
| q065 | What does gen_random_uuid return? | yes | yes | yes | uuid, version 4 (random), with the example output, from #0. |
| q066 | What does date_trunc do? | yes | yes | yes | Types and examples (#21), the time-zone form (#5) and the trunc analogy (#19). |
| q069 | What does pg_terminate_backend do? | yes | yes | yes | Description and timeout from #2, SIGTERM from #3. |
| q072 | What does ssl_min_protocol_version set? | yes | yes | yes | Valid values and the TLSv1.2 default are in #13. |
| q075 | What does the psql \watch command do? | yes | yes | yes | Close paraphrase of #55. |
| q076 | How do I export a table to a CSV file with a header row? | partly | yes | yes | Names COPY, CSV and HEADER but never gives a command, and the psql csv alternative does not say how to write to a file. |
| q078 | How can I make a column count up automatically? | no | n/a | n/a | Cites nothing. The gold page (identity columns) was not retrieved and the shown chunks are off topic, so the refusal is fair. |
| q080 | How do I change a column's data type? | yes | yes | yes | Command, implicit-cast condition, USING and the conversion of defaults and constraints are in ddl-alter #3. |
| q083 | How do I set up logical replication quickly? | yes | partly | yes | Steps match #0, but "on the publisher, set wal_level" adds a location the chunk does not state. |
| q086 | How many columns can a table have? | yes | yes | yes | 250 to 1600 (ddl-basics #1); the page-size limit and dropped columns counting are in limits #1. |
| q098 | How do I get the values of inserted rows back from an INSERT? | yes | yes | yes | RETURNING (#8) and `*` (#4); the gold page was not cited, but the cited chunks are enough. |

Counts, out of 30:

- correct: 25 yes, 3 partly, 2 no
- supported: 22 yes, 6 partly, 0 no, 2 n/a (the two refusals)
- citations: 26 yes, 2 partly, 0 no, 2 n/a

No answer contradicts the chunks it cites, though two go a little further than them (q013 overgeneralises, q028 softens "always" to "normally"). Both wrong answers are refusals on questions whose gold page was not retrieved, so the model declined rather than guessed. The weaker answers come from the model reasoning past related but not quite right chunks (q043, q061), or adding a small explanation the chunk does not contain (q033, q083), or stating a chunk's claim more broadly or more softly than it does (q013, q028).
