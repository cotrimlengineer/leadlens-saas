"""ORM models — the Python representation of the database tables.

Every table has tenant_id. Every query must filter by it.
This is what "multi-tenant" means in practice.
"""
import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Tenant(Base):
    """Each customer of the SaaS. Created on first login via Supabase Auth."""

    __tablename__ = "tenants"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String, nullable=False)
    email: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    plan: Mapped[str] = mapped_column(String, default="free")
    supabase_id: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    datasets: Mapped[list["Dataset"]] = relationship(back_populates="tenant", cascade="all, delete")
    models: Mapped[list["MLModel"]] = relationship(back_populates="tenant", cascade="all, delete")
    scores: Mapped[list["Score"]] = relationship(back_populates="tenant", cascade="all, delete")


class Dataset(Base):
    """Each CSV the customer uploads."""

    __tablename__ = "datasets"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id", ondelete="CASCADE"))
    filename: Mapped[str] = mapped_column(String, nullable=False)
    column_mapping: Mapped[dict] = mapped_column(JSONB, nullable=False)
    # Friendly per-column display names chosen on the mapping screen
    # ({col_name: "Carros vendidos"}). Display-only — the ML engine never reads
    # this. Nullable so datasets saved before this feature still load.
    column_labels: Mapped[dict | None] = mapped_column(JSONB)
    # Which column identifies a lead in the ranking (e.g. "nome"/"email"). Data
    # minimization (LGPD art. 6, II): we persist only THIS column per scored lead,
    # not the whole row. Nullable — if unset, scored leads are shown by position.
    identifier_column: Mapped[str | None] = mapped_column(String)
    target_column: Mapped[str] = mapped_column(String, nullable=False)
    row_count: Mapped[int | None] = mapped_column(Integer)
    # Project-relative path to the saved CSV on disk (hybrid storage, passo 4).
    # Nullable: a row might exist without its file (ephemeral disk / re-upload).
    file_path: Mapped[str | None] = mapped_column(String)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    tenant: Mapped["Tenant"] = relationship(back_populates="datasets")
    models: Mapped[list["MLModel"]] = relationship(back_populates="dataset", cascade="all, delete")


class MLModel(Base):
    """Each trained model. Only one active per tenant at a time."""

    __tablename__ = "ml_models"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id", ondelete="CASCADE"))
    dataset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"))
    artifact_path: Mapped[str] = mapped_column(String, nullable=False)
    metrics: Mapped[dict | None] = mapped_column(JSONB)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    # Lifecycle of the background training job: 'training' | 'ready' | 'failed'.
    # Lets the dashboard show "treinando…/concluído/falhou" instead of guessing.
    status: Mapped[str] = mapped_column(String, default="ready", server_default="ready")
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    tenant: Mapped["Tenant"] = relationship(back_populates="models")
    dataset: Mapped["Dataset"] = relationship(back_populates="models")
    scores: Mapped[list["Score"]] = relationship(back_populates="model", cascade="all, delete")


class Score(Base):
    """Each scored lead — the output the customer actually sees."""

    __tablename__ = "scores"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id", ondelete="CASCADE"))
    model_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("ml_models.id", ondelete="CASCADE"))
    lead_data: Mapped[dict] = mapped_column(JSONB, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    label: Mapped[str] = mapped_column(String, nullable=False)
    top_drivers: Mapped[dict] = mapped_column(JSONB, nullable=False)
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    tenant: Mapped["Tenant"] = relationship(back_populates="scores")
    model: Mapped["MLModel"] = relationship(back_populates="scores")
