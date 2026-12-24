"""Load the data, run every strategy for every tenant, print one table."""

import os
import statistics
import time

import numpy as np
import psycopg

import data
import search

DSN = os.environ.get("DATABASE_URL", "postgresql://demo:demo@localhost:5433/demo")
QUERIES = 50


def main() -> None:
    with psycopg.connect(DSN, prepare_threshold=None) as conn:
        print(f"Loading {data.ROWS:,} chunks and building the indexes...")
        data.load(conn)

        rng = np.random.default_rng(99)
        queries = [data.to_vector(v) for v in data.random_vectors(rng, QUERIES)]

        print(f"\nAverages over {QUERIES} queries. Every query asks for {search.K} chunks.\n")
        print(f"{'Tenant size':<22}{'Strategy':<24}{'Returned':>9}{'Recall':>9}{'Median ms':>11}")
        for tenant, share in data.TENANTS.items():
            size = f"{round(data.ROWS * share):,} rows ({share:.2%})"
            truth = [set(search.exact(conn, tenant, q)) for q in queries]
            for name, run in search.STRATEGIES.items():
                returned, recall, times = [], [], []
                for query, correct in zip(queries, truth):
                    start = time.perf_counter()
                    ids = run(conn, tenant, query)
                    times.append((time.perf_counter() - start) * 1000)
                    returned.append(len(ids))
                    recall.append(len(correct.intersection(ids)) / len(correct))
                print(
                    f"{size:<22}{name:<24}{statistics.mean(returned):>9.1f}"
                    f"{statistics.mean(recall):>9.0%}{statistics.median(times):>11.1f}"
                )
                size = ""


if __name__ == "__main__":
    main()
