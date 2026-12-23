"""Initialize PostgreSQL tables and pgvector extension.

    PYTHONPATH=. .venv/bin/python scripts/init_db.py
"""

from __future__ import annotations

from app.config import settings
from app.db import init_db


def main() -> int:
    init_db()
    print(f"Initialized database schema at {settings.database_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
