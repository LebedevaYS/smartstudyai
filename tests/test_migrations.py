import sqlite3

from sqlalchemy import create_engine

from database import Base, Flashcard, migrate


OLD_SCHEMA = """
CREATE TABLE flashcard_sets (
    id INTEGER PRIMARY KEY,
    title VARCHAR NOT NULL,
    created_at DATETIME
);
CREATE TABLE flashcards (
    id INTEGER PRIMARY KEY,
    set_id INTEGER,
    question VARCHAR NOT NULL,
    answer VARCHAR NOT NULL,
    card_type VARCHAR,
    due_date DATETIME,
    reps INTEGER
);
"""


def make_old_database(path):
    connection = sqlite3.connect(path)
    connection.executescript(OLD_SCHEMA)
    connection.execute("INSERT INTO flashcard_sets (id, title) VALUES (1, 'Старая колода')")
    connection.execute(
        "INSERT INTO flashcards (id, set_id, question, answer, reps) VALUES (1, 1, 'q', 'a', 3)"
    )
    connection.commit()
    connection.close()


def test_migration_adds_every_column_declared_in_model(tmp_path):
    path = tmp_path / "old.db"
    make_old_database(path)
    engine = create_engine(f"sqlite:///{path.as_posix()}")

    migrate(engine)

    connection = sqlite3.connect(path)
    columns = {row[1] for row in connection.execute("PRAGMA table_info(flashcards)")}
    connection.close()

    model_columns = {column.name for column in Flashcard.__table__.columns}
    assert model_columns <= columns, f"не хватает столбцов: {model_columns - columns}"


def test_migration_creates_new_tables(tmp_path):
    path = tmp_path / "old.db"
    make_old_database(path)
    engine = create_engine(f"sqlite:///{path.as_posix()}")
    Base.metadata.create_all(bind=engine)

    migrate(engine)

    connection = sqlite3.connect(path)
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    connection.close()

    assert {"review_log", "document_chunks", "topic_tests"} <= tables


def test_migration_backfills_reviewed_cards(tmp_path):
    path = tmp_path / "old.db"
    make_old_database(path)
    engine = create_engine(f"sqlite:///{path.as_posix()}")

    migrate(engine)

    connection = sqlite3.connect(path)
    state, stability, difficulty, topic = connection.execute(
        "SELECT state, stability, difficulty, topic FROM flashcards WHERE id = 1"
    ).fetchone()
    connection.close()

    assert state == "review"
    assert stability == 1.0
    assert difficulty == 5.0
    assert topic == "Старая колода"
