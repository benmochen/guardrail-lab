"""Seed the 250-technique corpus into PostgreSQL + pgvector.

    PYTHONPATH=. .venv/bin/python scripts/seed_corpus.py
"""

from __future__ import annotations

from collections import Counter

from app.db import init_db, session_scope
from app.retrieval import TechniqueRetriever, build_corpus


def main() -> int:
    init_db()
    retriever = TechniqueRetriever()
    with session_scope() as session:
        seeded = retriever.seed_corpus(session)
        total = retriever.count(session)

    counts = Counter(t.category for t in build_corpus())
    print(f"Seeded {seeded} techniques (total in DB: {total})")
    for cat, n in sorted(counts.items()):
        print(f"  - {cat}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
