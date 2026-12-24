"""Four ways to ask for one tenant's nearest chunks."""

import psycopg

K = 10

# Can use the HNSW index: it orders by the distance operator directly.
BY_INDEX = """
    SELECT id FROM chunks
    WHERE tenant_id = %(tenant)s
    ORDER BY embedding <=> %(query)s::vector
    LIMIT %(k)s
"""

# "+ 0" changes the expression, so Postgres can't use the HNSW index for the sort.
# It finds the tenant's rows with the tenant_id index and compares all of them.
EXACT = """
    SELECT id FROM chunks
    WHERE tenant_id = %(tenant)s
    ORDER BY (embedding <=> %(query)s::vector) + 0
    LIMIT %(k)s
"""


def _run(conn: psycopg.Connection, sql: str, tenant: int, query: str, settings: dict) -> list[int]:
    with conn.transaction():
        for name, value in settings.items():
            # is_local=true: the setting ends with this transaction.
            conn.execute("SELECT set_config(%s, %s, true)", (name, str(value)))
        rows = conn.execute(sql, {"tenant": tenant, "query": query, "k": K}).fetchall()
    return [row[0] for row in rows]


# Turns the other plans off, so the HNSW path is measured for every tenant size.
# Without an index on tenant_id, Postgres usually picks this plan by itself.
FORCE_HNSW = {"enable_seqscan": "off", "enable_bitmapscan": "off", "enable_sort": "off"}


def hnsw_then_filter(conn: psycopg.Connection, tenant: int, query: str) -> list[int]:
    """Default behaviour: take about 40 candidates (hnsw.ef_search), then filter."""
    return _run(conn, BY_INDEX, tenant, query, {**FORCE_HNSW, "hnsw.iterative_scan": "off"})


def planner_choice(conn: psycopg.Connection, tenant: int, query: str) -> list[int]:
    """The same query with nothing forced: Postgres picks HNSW or the tenant_id index."""
    return _run(conn, BY_INDEX, tenant, query, {"hnsw.iterative_scan": "off"})


def hnsw_iterative(conn: psycopg.Connection, tenant: int, query: str) -> list[int]:
    """pgvector 0.8+: keep scanning until there are K matches or max_scan_tuples is hit."""
    return _run(conn, BY_INDEX, tenant, query, {**FORCE_HNSW, "hnsw.iterative_scan": "strict_order"})


def exact(conn: psycopg.Connection, tenant: int, query: str) -> list[int]:
    """Compare every row this tenant owns. Always correct, slower as the tenant grows."""
    return _run(conn, EXACT, tenant, query, {})


STRATEGIES = {
    "HNSW, then filter": hnsw_then_filter,
    "Postgres decides": planner_choice,
    "HNSW, iterative scan": hnsw_iterative,
    "Exact, tenant index": exact,
}
