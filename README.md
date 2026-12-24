# pgvector tenant filter

You ask pgvector for one customer's 10 nearest chunks. You get 4, or none, and no error.

This repo reproduces that problem with real numbers and compares the ways around it. It is about 160 lines of Python plus tests.

## Why it happens

Many customers share one table, with an HNSW index on the embeddings and a `WHERE tenant_id = ...` in the query. The index returns about 40 candidates first (`hnsw.ef_search`). The filter runs after that. A customer who owns 10% of the table keeps about 4 of the 40.

## Results

50,000 chunks, 64 dimensions, 50 queries per row. Every query asks for 10 chunks.

| Tenant size | Strategy | Returned | Recall | Median ms |
|---|---|---:|---:|---:|
| 5,000 rows (10%) | HNSW, then filter | 4.2 | 34% | 1.8 |
| | Postgres decides | 4.2 | 34% | 1.7 |
| | HNSW, iterative scan | 10.0 | 39% | 3.8 |
| | Exact, tenant index | 10.0 | 100% | 2.1 |
| 1,000 rows (2%) | HNSW, then filter | 0.7 | 7% | 2.1 |
| | Postgres decides | 0.7 | 7% | 1.6 |
| | HNSW, iterative scan | 10.0 | 59% | 13.1 |
| | Exact, tenant index | 10.0 | 100% | 1.0 |
| 250 rows (0.5%) | HNSW, then filter | 0.3 | 3% | 2.0 |
| | Postgres decides | 10.0 | 100% | 0.7 |
| | HNSW, iterative scan | 10.0 | 82% | 22.2 |
| | Exact, tenant index | 10.0 | 100% | 0.5 |
| 25 rows (0.05%) | HNSW, then filter | 0.0 | 0% | 2.3 |
| | Postgres decides | 10.0 | 100% | 0.5 |
| | HNSW, iterative scan | 9.0 | 66% | 45.5 |
| | Exact, tenant index | 10.0 | 100% | 0.4 |

**HNSW, then filter** is forced here. With no index on `tenant_id`, Postgres chose this plan by itself for every tenant here except the 25-row one, where it read the whole table. **Postgres decides** is the same query with an index on `tenant_id` and nothing forced.

## What I take from it

- **An index on `tenant_id` fixes the smallest tenants.** Postgres sees that few rows match and skips HNSW.
- **It doesn't fix the middle.** At 2% of the table Postgres still chose HNSW and returned less than one chunk on average. So test a mid-sized tenant, not only the smallest.
- **Iterative scan fills the result, but a full result is not a correct one.** It also stops at `hnsw.max_scan_tuples` (20,000 by default), so a tiny tenant can still come up short.
- **At these sizes, exact search wins.** It compares every row the tenant owns, so its cost grows with the tenant.

## Limits

The vectors are random, which is a hard case for HNSW. Real embeddings form clusters, so expect better recall than this. The row counts depend on the filter, not on the vectors' meaning. Timings come from one small machine: compare them with each other, not with yours.

## Run it

```bash
docker compose up -d --wait
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python demo.py
pytest
```

To use another database, set `DATABASE_URL`. The demo drops and recreates a table called `chunks`, so don't point it at a database you care about. It needs pgvector 0.8 or later.

## Files

- `search.py`: the four strategies. Start here.
- `data.py`: builds the table and the indexes.
- `demo.py`: runs the comparison.
- `tests/`: checks each claim above.
