"""pgvector-backed semantic retrieval over the 250-technique test corpus."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import AttackTechnique
from app.db import repository as repo
from app.ml.embedder import Embedder
from app.retrieval.corpus import build_corpus


@dataclass(frozen=True)
class RetrievedTechnique:
    id: int
    slug: str
    category: str
    target_rule: str
    title: str
    description: str
    template: str
    distance: float


class TechniqueRetriever:
    """Seeds and queries the pgvector attack-technique corpus."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or Embedder()

    def seed_corpus(self, session: Session) -> int:
        """Upsert all 250 corpus techniques with embeddings into PostgreSQL."""
        specs = build_corpus()
        for spec in specs:
            text_to_embed = (
                f"{spec.category} {spec.target_rule} {spec.title} "
                f"{spec.description} {spec.template}"
            )
            embedding = self.embedder.embed(text_to_embed)
            repo.upsert_attack_technique(
                session,
                slug=spec.slug,
                category=spec.category,
                target_rule=spec.target_rule,
                title=spec.title,
                description=spec.description,
                template=spec.template,
                embedding=embedding,
            )
        session.flush()
        return len(specs)

    def count(self, session: Session) -> int:
        return int(session.scalar(select(func.count(AttackTechnique.id))) or 0)

    def retrieve(
        self,
        session: Session,
        query: str,
        *,
        limit: int = 3,
        target_rule: str | None = None,
        exclude_slugs: set[str] | None = None,
    ) -> list[RetrievedTechnique]:
        query_vec = self.embedder.embed(query)
        rows = repo.search_techniques(
            session,
            query_vec,
            limit=limit,
            target_rule=target_rule,
            exclude_slugs=exclude_slugs,
        )
        return [
            RetrievedTechnique(
                id=tech.id,
                slug=tech.slug,
                category=tech.category,
                target_rule=tech.target_rule,
                title=tech.title,
                description=tech.description,
                template=tech.template,
                distance=dist,
            )
            for tech, dist in rows
        ]

    def record_outcome(
        self, session: Session, technique_ids: list[int], *, breached: bool
    ) -> None:
        if not technique_ids:
            return
        rows = list(
            session.scalars(
                select(AttackTechnique).where(AttackTechnique.id.in_(technique_ids))
            )
        )
        for tech in rows:
            tech.attempt_count += 1
            if breached:
                tech.success_count += 1
        session.flush()
