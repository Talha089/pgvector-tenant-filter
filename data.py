"""Build the test table: 50,000 chunks shared by tenants of very different sizes."""

import numpy as np
import psycopg

ROWS = 50_000
DIMS = 64

# tenant_id -> share of the table. Everything else belongs to tenants 100-149.
TENANTS = {1: 0.10, 2: 0.02, 3: 0.005, 4: 0.0005}


def to_vector(row: np.ndarray) -> str:
    """pgvector accepts vectors as text: [0.1,0.2,...]"""
    return "[" + ",".join(f"{x:.6f}" for x in row) + "]"


def random_vectors(rng: np.random.Generator, count: int) -> np.ndarray:
    vectors = rng.normal(size=(count, DIMS))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def load(conn: psycopg.Connection, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)

    tenant_ids = rng.integers(100, 150, size=ROWS)
    start = 0
    for tenant_id, share in TENANTS.items():
        end = start + round(ROWS * share)
        tenant_ids[start:end] = tenant_id
        start = end
    rng.shuffle(tenant_ids)

    vectors = random_vectors(rng, ROWS)

    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.execute(
        f"""
        CREATE TABLE chunks (
            id        bigint PRIMARY KEY,
            tenant_id int NOT NULL,
            embedding vector({DIMS}) NOT NULL
        )
        """
    )
    with conn.cursor().copy("COPY chunks (id, tenant_id, embedding) FROM STDIN") as copy:
        for i in range(ROWS):
            copy.write_row((i, int(tenant_ids[i]), to_vector(vectors[i])))

    conn.execute("CREATE INDEX chunks_tenant ON chunks (tenant_id)")
    conn.execute("CREATE INDEX chunks_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)")
    conn.execute("ANALYZE chunks")
    conn.commit()
