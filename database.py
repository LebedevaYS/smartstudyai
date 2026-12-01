from datetime import datetime, date
from sqlalchemy import (
    Column,
    Integer,
    String,
    Date,
    DateTime,
    Float,
    ForeignKey,
    create_engine,
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship

DATABASE_URL = "sqlite:///./smartstudy.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class FlashcardSet(Base):
    __tablename__ = "flashcard_sets"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False, default="Новая колода")
    created_at = Column(DateTime, default=datetime.utcnow)
    cards = relationship("Flashcard", back_populates="set", cascade="all, delete-orphan")


class Flashcard(Base):
    __tablename__ = "flashcards"
    id = Column(Integer, primary_key=True, index=True)
    set_id = Column(Integer, ForeignKey("flashcard_sets.id"))
    question = Column(String, nullable=False)
    answer = Column(String, nullable=False)
    card_type = Column(String, default="qa")
    due_date = Column(DateTime, default=datetime.utcnow)
    reps = Column(Integer, default=0)

    # Состояние памяти FSRS: стабильность (дни), сложность в [1, 10],
    # число срывов, стадия обучения и время последнего ответа.
    stability = Column(Float, nullable=False, default=0.0, server_default="0")
    difficulty = Column(Float, nullable=False, default=0.0, server_default="0")
    lapses = Column(Integer, nullable=False, default=0, server_default="0")
    state = Column(String, nullable=False, default="new", server_default="new")
    last_review = Column(DateTime, nullable=True)

    set = relationship("FlashcardSet", back_populates="cards")
    logs = relationship("ReviewLog", back_populates="card", cascade="all, delete-orphan")


class ReviewLog(Base):
    """Журнал повторений: по нему калибруются веса FSRS через log-loss."""

    __tablename__ = "review_log"
    id = Column(Integer, primary_key=True, index=True)
    card_id = Column(Integer, ForeignKey("flashcards.id"), index=True)
    rating = Column(Integer, nullable=False)
    reviewed_at = Column(DateTime, nullable=False, default=datetime.utcnow, index=True)
    elapsed_days = Column(Float, nullable=False, default=0.0)
    stability_before = Column(Float, nullable=False, default=0.0)
    difficulty_before = Column(Float, nullable=False, default=0.0)
    stability_after = Column(Float, nullable=False, default=0.0)
    difficulty_after = Column(Float, nullable=False, default=0.0)
    interval_days = Column(Float, nullable=False, default=0.0)
    state_after = Column(String, nullable=False, default="new")

    card = relationship("Flashcard", back_populates="logs")


class UserActivity(Base):
    __tablename__ = "user_activity"
    id = Column(Integer, primary_key=True, index=True)
    activity_date = Column(Date, unique=True, nullable=False, default=date.today)


FSRS_COLUMNS = {
    "stability": "FLOAT NOT NULL DEFAULT 0",
    "difficulty": "FLOAT NOT NULL DEFAULT 0",
    "lapses": "INTEGER NOT NULL DEFAULT 0",
    "state": "VARCHAR NOT NULL DEFAULT 'new'",
    "last_review": "DATETIME",
}


def migrate(engine=engine) -> None:
    """Довести существующую SQLite-базу до актуальной схемы без потери данных."""
    with engine.begin() as conn:
        table = conn.exec_driver_sql(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='flashcards'"
        ).first()
        if not table:
            return
        existing = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(flashcards)")}
        for name, ddl in FSRS_COLUMNS.items():
            if name not in existing:
                conn.exec_driver_sql(f"ALTER TABLE flashcards ADD COLUMN {name} {ddl}")

        # Карточки, которые уже повторялись, считаем изученными, иначе они
        # снова попадут в очередь как новые.
        conn.exec_driver_sql(
            "UPDATE flashcards SET state='review' WHERE reps > 0 AND (state IS NULL OR state='new')"
        )
        conn.exec_driver_sql("UPDATE flashcards SET stability=1.0 WHERE reps > 0 AND stability=0")
        conn.exec_driver_sql("UPDATE flashcards SET difficulty=5.0 WHERE reps > 0 AND difficulty=0")


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    migrate(engine)
