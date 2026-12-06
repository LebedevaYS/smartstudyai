from datetime import datetime, date
import os
import pathlib

from sqlalchemy import (
    Boolean,
    Column,
    Integer,
    String,
    Date,
    DateTime,
    Float,
    ForeignKey,
    LargeBinary,
    create_engine,
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship

# Путь к базе можно переопределить переменной окружения: так проще держать
# отдельные базы для работы, тестов и демонстрации.
DB_PATH = pathlib.Path(os.environ.get("SMARTSTUDY_DB", "data/smartstudy.db"))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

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
    topic = Column(String, nullable=True, index=True)
    source_chunk_id = Column(Integer, ForeignKey("document_chunks.id"), nullable=True)
    due_date = Column(DateTime, default=datetime.utcnow)
    reps = Column(Integer, default=0)

    # Состояние памяти FSRS: стабильность (дни), сложность в [1, 10],
    # число срывов, стадия обучения и время последнего ответа.
    stability = Column(Float, nullable=False, default=0.0, server_default="0")
    difficulty = Column(Float, nullable=False, default=0.0, server_default="0")
    lapses = Column(Integer, nullable=False, default=0, server_default="0")
    state = Column(String, nullable=False, default="new", server_default="new")
    last_review = Column(DateTime, nullable=True)
    learning_step = Column(Integer, nullable=False, default=0, server_default="0")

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


class DocumentChunk(Base):
    """Фрагмент источника с векторным представлением для RAG."""

    __tablename__ = "document_chunks"
    id = Column(Integer, primary_key=True, index=True)
    set_id = Column(Integer, ForeignKey("flashcard_sets.id"), index=True)
    chunk_index = Column(Integer, nullable=False, default=0)
    text = Column(String, nullable=False)
    page = Column(Integer, nullable=True)
    heading_path = Column(String, nullable=True)
    source_name = Column(String, nullable=True)
    embedding = Column(LargeBinary, nullable=False)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)


class UserActivity(Base):
    __tablename__ = "user_activity"
    id = Column(Integer, primary_key=True, index=True)
    activity_date = Column(Date, unique=True, nullable=False, default=date.today)


class TopicTest(Base):
    """Результат тематического теста и применённая коррекция расписания."""

    __tablename__ = "topic_tests"
    id = Column(Integer, primary_key=True, index=True)
    set_id = Column(Integer, ForeignKey("flashcard_sets.id"), index=True)
    topic = Column(String, nullable=False, index=True)
    sample_size = Column(Integer, nullable=False, default=0)
    mean_recall = Column(Float, nullable=False, default=0.0)
    coefficient = Column(Float, nullable=False, default=1.0)
    applied = Column(Boolean, nullable=False, default=False)
    cards_changed = Column(Integer, nullable=False, default=0)
    sample_card_ids = Column(String, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)


FSRS_COLUMNS = {
    "stability": "FLOAT NOT NULL DEFAULT 0",
    "difficulty": "FLOAT NOT NULL DEFAULT 0",
    "lapses": "INTEGER NOT NULL DEFAULT 0",
    "state": "VARCHAR NOT NULL DEFAULT 'new'",
    "last_review": "DATETIME",
    "topic": "VARCHAR",
    "source_chunk_id": "INTEGER",
}


def _sqlite_type(column) -> str:
    """DDL-тип для ADD COLUMN по типу столбца SQLAlchemy."""
    from sqlalchemy import types

    if isinstance(column.type, types.Boolean):
        return "BOOLEAN"
    if isinstance(column.type, types.Integer):
        return "INTEGER"
    if isinstance(column.type, types.Float):
        return "FLOAT"
    if isinstance(column.type, types.DateTime):
        return "DATETIME"
    if isinstance(column.type, types.Date):
        return "DATE"
    if isinstance(column.type, types.LargeBinary):
        return "BLOB"
    return "VARCHAR"


def migrate(engine=engine) -> None:
    """Довести существующую SQLite-базу до актуальной схемы без потери данных.

    Столбцы берутся из моделей SQLAlchemy, поэтому новый столбец в модели
    автоматически попадает в миграцию и не расходится с боевой базой.
    """
    with engine.begin() as conn:
        existing_tables = {
            row[0]
            for row in conn.exec_driver_sql("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "flashcards" not in existing_tables:
            return

        for table in Base.metadata.sorted_tables:
            if table.name not in existing_tables:
                continue
            existing_columns = {
                row[1] for row in conn.exec_driver_sql(f"PRAGMA table_info({table.name})")
            }
            for column in table.columns:
                if column.name in existing_columns:
                    continue
                conn.exec_driver_sql(
                    f"ALTER TABLE {table.name} ADD COLUMN {column.name} {_sqlite_type(column)}"
                )

        # Карточки, которые уже повторялись, считаем изученными, иначе они
        # снова попадут в очередь как новые.
        conn.exec_driver_sql(
            "UPDATE flashcards SET state='review' WHERE reps > 0 AND (state IS NULL OR state='new')"
        )
        conn.exec_driver_sql(
            "UPDATE flashcards SET stability=1.0 WHERE reps > 0 "
            "AND (stability IS NULL OR stability = 0)"
        )
        conn.exec_driver_sql(
            "UPDATE flashcards SET difficulty=5.0 WHERE reps > 0 "
            "AND (difficulty IS NULL OR difficulty = 0)"
        )
        conn.exec_driver_sql("UPDATE flashcards SET stability=0 WHERE stability IS NULL")
        conn.exec_driver_sql("UPDATE flashcards SET difficulty=0 WHERE difficulty IS NULL")
        conn.exec_driver_sql("UPDATE flashcards SET lapses=0 WHERE lapses IS NULL")
        conn.exec_driver_sql("UPDATE flashcards SET learning_step=0 WHERE learning_step IS NULL")
        conn.exec_driver_sql(
            "UPDATE flashcards SET learning_step=1 "
            "WHERE learning_step=0 AND state IN ('learning', 'relearning')"
        )

        # Тема карточки: у существующих наборов её роль играет название колоды.
        conn.exec_driver_sql(
            "UPDATE flashcards SET topic = ("
            "SELECT title FROM flashcard_sets WHERE flashcard_sets.id = flashcards.set_id"
            ") WHERE topic IS NULL AND set_id IS NOT NULL"
        )


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    migrate(engine)
