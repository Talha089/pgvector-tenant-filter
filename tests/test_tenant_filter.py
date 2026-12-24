"""These tests need a running database. See the README."""

import os
import statistics
import sys
from pathlib import Path

import numpy as np
import psycopg
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import data
import search

DSN = os.environ.get("DATABASE_URL", "postgresql://demo:demo@localhost:5433/demo")
LARGE, MEDIUM, SMALL, TINY = data.TENANTS  # 10%, 2%, 0.5%, 0.05% of the table


@pytest.fixture(scope="module")
def conn():
    with psycopg.connect(DSN, prepare_threshold=None) as connection:
        data.load(connection)
        yield connection


@pytest.fixture(scope="module")
def queries():
    return [data.to_vector(v) for v in data.random_vectors(np.random.default_rng(1), 30)]


def average_returned(strategy, conn, tenant, queries):
    return statistics.mean(len(strategy(conn, tenant, q)) for q in queries)


def test_large_tenant_gets_about_four_of_ten(conn, queries):
    # 40 candidates x 10% of the table = 4 that survive the filter.
    assert 3 <= average_returned(search.hnsw_then_filter, conn, LARGE, queries) <= 5


def test_small_tenant_usually_gets_nothing(conn, queries):
    assert average_returned(search.hnsw_then_filter, conn, SMALL, queries) < 1


def test_tenant_index_saves_the_small_tenant_but_not_the_large_one(conn, queries):
    assert average_returned(search.planner_choice, conn, SMALL, queries) == search.K
    assert average_returned(search.planner_choice, conn, LARGE, queries) < search.K


def test_iterative_scan_fills_the_result(conn, queries):
    for tenant in (LARGE, MEDIUM, SMALL):
        assert average_returned(search.hnsw_iterative, conn, tenant, queries) == search.K


def test_iterative_scan_can_still_come_up_short(conn, queries):
    # It stops at hnsw.max_scan_tuples (20,000 by default), before finding 10 matches.
    assert average_returned(search.hnsw_iterative, conn, TINY, queries) < search.K


def test_exact_search_is_always_complete(conn, queries):
    for tenant in data.TENANTS:
        assert average_returned(search.exact, conn, tenant, queries) == search.K


def test_no_strategy_returns_another_tenants_rows(conn, queries):
    for strategy in search.STRATEGIES.values():
        for tenant in data.TENANTS:
            ids = strategy(conn, tenant, queries[0])
            owners = conn.execute(
                "SELECT DISTINCT tenant_id FROM chunks WHERE id = ANY(%s)", (ids,)
            ).fetchall()
            assert owners in ([], [(tenant,)])
