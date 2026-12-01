from datetime import datetime, date
from sqlalchemy import Column, Integer, String, Date, DateTime, ForeignKey, create_engine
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
    set = relationship("FlashcardSet", back_populates="cards")

class UserActivity(Base):
    __tablename__ = "user_activity"
    id = Column(Integer, primary_key=True, index=True)
    activity_date = Column(Date, unique=True, nullable=False, default=date.today)

def init_db():
    Base.metadata.create_all(bind=engine)