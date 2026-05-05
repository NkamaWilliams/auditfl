import enum
import os
import enum
import logging
from datetime import datetime, timezone
from sqlalchemy import create_engine, Column, Integer, String, DateTime, ForeignKey, Text, Boolean, Enum
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from flwr.common import log
from dotenv import load_dotenv

PROJECT_ROOT = "/home/liwlnakam/Documents/python/ml/auditfl/quickstart-pytorch"
print(f"root_dir: {PROJECT_ROOT}")
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))  # Load environment variables from .env file

Base = declarative_base()

class RoundStatus(str, enum.Enum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"

class Clients(Base):
    __tablename__ = "clients"
    client_id = Column(String, primary_key=True)
    public_key = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda:datetime.now(timezone.utc))

    updates = relationship("ClientUpdates", back_populates="client")

class TrainingRounds(Base):
    __tablename__ = "training_rounds"
    round_id = Column(Integer, primary_key=True, autoincrement=True)
    round_number = Column(Integer, nullable=False, index=True)  # Added round_number for easier querying
    # start_time = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    end_time = Column(DateTime(timezone=True))
    status = Column(Enum(RoundStatus), name="round_status", default=RoundStatus.IN_PROGRESS, nullable=False)
    blockchain_tx_id = Column(String)
    merkle_root = Column(String(64))  # Assuming SHA-256 hash for Merkle root
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    # Relationship to store aggregated model for the round
    aggregated_model = relationship(
        "AggregatedModels", 
        back_populates="round", 
        uselist=False,
    )

    # Relationship to store client updates for the round
    client_updates = relationship(
        "ClientUpdates", 
        back_populates="round"
    )

class ClientUpdates(Base):
    __tablename__ = "client_updates"

    client_id = Column(String, ForeignKey("clients.client_id", ondelete="CASCADE"), primary_key=True)
    round_id = Column(Integer, ForeignKey("training_rounds.round_id", ondelete="CASCADE"), primary_key=True)

    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    update_hash = Column(String(64), nullable=False)  # Hash of the client's update
    signature = Column(Text, nullable=False)  # Signature of the client on the update hash
    aggregated = Column(Boolean, default=False)  # Whether this update was included in the aggregation

    round = relationship("TrainingRounds", back_populates="client_updates", uselist=False)
    client = relationship("Clients", back_populates="updates")

class AggregatedModels(Base):
    __tablename__ = "aggregated_models"

    model_id = Column(Integer, autoincrement=True, primary_key=True)  # Could be a hash of the model weights
    round_id = Column(Integer, ForeignKey("training_rounds.round_id", ondelete="CASCADE"), unique=True)
    model_hash = Column(String(64), nullable=False)  # Hash of the aggregated model weights
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    round = relationship("TrainingRounds", back_populates="aggregated_model", uselist=False)

# DB_URL = os.getenv("DATABASE_URL", "sqlite:///auditfl.db")
DB_NAME = os.getenv("DB_NAME")
USER = os.getenv("DB_USER")
PASSWORD = os.getenv("PASSWORD")
HOST = os.getenv("HOST")
PORT = os.getenv("PORT")

DB_URL = (
    f"postgresql+psycopg2://{USER}:{PASSWORD}@{HOST}:{PORT}/{DB_NAME}" 
    if all([DB_NAME, USER, PASSWORD, HOST, PORT]) 
    else "sqlite:///auditfl.db"
)

log(logging.INFO, f"Using database URL: {DB_URL}")

if not DB_URL.startswith("postgresql"):
    log(logging.WARN, "PostgreSQL connection details not fully provided. Falling back to SQLite database at auditfl.db. To use PostgreSQL, set DB_NAME, USER, PASSWORD, HOST, and PORT environment variables.")

engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

def init_db():
    # Create all tables in the database.
    Base.metadata.create_all(bind=engine)


# TODO: Update report to include round_number
# TODO: Change report to rename model_versions to aggregated_models
# TODO: Remove round_model from TrainingRounds in report
# TODO: Remove merkle_leaf_index from report