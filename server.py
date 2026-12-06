import json
import re
import requests
from datetime import datetime, date, timedelta
from fastapi import FastAPI, UploadFile, File, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from pypdf import PdfReader
from database import init_db, SessionLocal, FlashcardSet, Flashcard, UserActivity
from app.scheduling import NEW_CARDS_PER_DAY, apply_review, next_due_at, select_due_cards
from app.generation import CARDS_SCHEMA, build_prompt, normalize_cards
from app.rag import build_query, index_material, retrieve_chunks
from app.timeutil import end_of_local_day, human_interval, to_local, to_local_date
from app.topics import (
    apply_topic_correction,
    cards_in_topic,
    plan_topic_test,
    should_start_test,
    topics_of_deck,
)

app = FastAPI()
init_db()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def extract_text_from_file(file: UploadFile) -> str:
    filename = file.filename.lower()
    if filename.endswith(".pdf"):
        reader = PdfReader(file.file)
        return "\n".join([page.extract_text() or "" for page in reader.pages])
    elif filename.endswith(".txt"):
        return file.file.read().decode("utf-8")
    else:
        try:
            return file.file.read().decode("utf-8", errors="ignore")
        except Exception:
            return ""
#тестовый эндпоинт для импорта json
from pydantic import BaseModel
from typing import List

# Схема для валидации входящих данных импорта
class CardItem(BaseModel):
    question: str
    answer: str

class ImportDeckRequest(BaseModel):
    title: str
    cards: List[CardItem]

@app.post("/api/import-deck")
def import_deck(data: ImportDeckRequest, db: Session = Depends(get_db)):
    """Эндпоинт для импорта готовой колоды карточек (произвольное количество)."""
    if not data.cards:
        return {"success": False, "error": "Список карточек пуст"}

    # 1. Создаем новую колоду
    new_deck = FlashcardSet(
        title=data.title,
        created_at=datetime.utcnow()
    )
    db.add(new_deck)
    db.commit()
    db.refresh(new_deck)

    # 2. Добавляем карточки в цикле
    for item in data.cards:
        card = Flashcard(
            set_id=new_deck.id,
            question=item.question,
            answer=item.answer,
            card_type="qa",
            topic=data.title,
            due_date=datetime.utcnow(),
            reps=0  # Новая карточка, попадет под суточный лимит
        )
        db.add(card)
    
    db.commit()

    return {
        "success": True,
        "message": f"Колода «{data.title}» успешно импортирована!",
        "deck_id": new_deck.id,
        "imported_count": len(data.cards)
    }
# 1. Генерация карточек по фрагментам источника (RAG)
@app.post("/api/generate-cards")
async def generate_cards(
    file: UploadFile = File(None),
    text_input: str = Form(None),
    topic: str = Form(None),
    top_k: int = Form(5),
    db: Session = Depends(get_db)
):
    if not file and not (text_input and text_input.strip()):
        return {"error": "Не удалось извлечь текст из источника"}

    filename = (file.filename or "upload.bin") if file else "text_input.txt"
    payload_bytes = await file.read() if file else text_input.encode("utf-8")

    # Колода создаётся до индексации: чанки привязываются к её id.
    working_title = (topic or "").strip() or "Новая колода"
    new_deck = FlashcardSet(title=working_title)
    db.add(new_deck)
    db.commit()
    db.refresh(new_deck)

    try:
        chunks = index_material(db, new_deck.id, filename, payload_bytes)
        db.commit()
    except ValueError as exc:
        db.delete(new_deck)
        db.commit()
        return {"error": str(exc)}

    query = build_query(topic, payload_bytes.decode("utf-8", errors="replace"))
    retrieved = retrieve_chunks(db, new_deck.id, query, k=max(1, min(top_k, 10)))

    if not retrieved:
        db.delete(new_deck)
        db.commit()
        return {"error": "Не найдено ни одного релевантного фрагмента"}

    context_chunks = [item.chunk for item in retrieved]
    prompt = build_prompt(context_chunks, topic, card_limit=8)

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "format": CARDS_SCHEMA,
        "options": {"temperature": 0.2}
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=180)
        if response.status_code != 200:
            # Старые сборки Ollama не принимают JSON-схему: откат к режиму json.
            payload["format"] = "json"
            response = requests.post(OLLAMA_URL, json=payload, timeout=180)

        raw_text = response.json().get("response", "")
        model_answer = json.loads(raw_text)
        cards_data = normalize_cards(model_answer, len(context_chunks))

        if not cards_data:
            db.delete(new_deck)
            db.commit()
            return {"error": "Модель не вернула ни одной валидной карточки"}

        ai_title = str(model_answer.get("deck_title") or "").strip()
        if not (topic and topic.strip()) and ai_title:
            new_deck.title = ai_title[:120]
        final_deck_title = new_deck.title

        saved_cards = []
        for item in cards_data:
            source_chunk = None
            if item["source_index"] is not None:
                source_chunk = context_chunks[item["source_index"] - 1]
            card = Flashcard(
                set_id=new_deck.id,
                question=item["question"],
                answer=item["answer"],
                card_type=item["card_type"],
                topic=final_deck_title,
                source_chunk_id=source_chunk.id if source_chunk else None,
            )
            db.add(card)
            saved_cards.append(card)

        db.commit()

        created_time_str = to_local(new_deck.created_at) or to_local(datetime.utcnow())

        return {
            "success": True,
            "deck_id": new_deck.id,
            "deck_title": final_deck_title,
            "created_at": created_time_str,
            "chunks_indexed": len(chunks),
            "chunks_used": len(context_chunks),
            "cards_count": len(saved_cards),
            "cards": [
                {
                    "id": c.id,
                    "question": c.question,
                    "answer": c.answer,
                    "source_page": next(
                        (ch.page for ch in context_chunks if ch.id == c.source_chunk_id), None
                    ),
                }
                for c in saved_cards
            ],
        }

    except Exception as e:
        db.rollback()
        return {"error": f"Ошибка сервера: {str(e)}"}

# 2. Получение списка всех колод
@app.get("/api/decks")
def get_decks(db: Session = Depends(get_db)):
    decks = db.query(FlashcardSet).order_by(FlashcardSet.id.desc()).all()
    result = []
    for d in decks:
        created_str = to_local(d.created_at) or "Недавно"
        result.append({
            "id": d.id,
            "title": d.title,
            "cards_count": len(d.cards),
            "created_at": created_str
        })
    return {"decks": result}

# 3. Вспомогательная функция расчёта непрерывной серии дней (Streak)
def calculate_streak(db: Session) -> int:
    activities = db.query(UserActivity.activity_date).order_by(UserActivity.activity_date.desc()).all()
    if not activities:
        return 0

    dates = {a.activity_date for a in activities}
    today = date.today()
    yesterday = today - timedelta(days=1)

    if today not in dates and yesterday not in dates:
        return 0

    current_check = today if today in dates else yesterday
    streak = 0

    while current_check in dates:
        streak += 1
        current_check -= timedelta(days=1)

    return streak

# 4. Фиксация активности при прохождении карточки
@app.post("/api/log-activity")
def log_activity(db: Session = Depends(get_db)):
    today = date.today()
    existing = db.query(UserActivity).filter(UserActivity.activity_date == today).first()
    if not existing:
        new_act = UserActivity(activity_date=today)
        db.add(new_act)
        db.commit()
    
    streak = calculate_streak(db)
    return {"success": True, "streak": streak}

# 5. Данные для главного экрана Обучение (Дашборд) с учетом Streak
@app.get("/api/dashboard-summary")
def get_dashboard_summary(db: Session = Depends(get_db)):
    decks = db.query(FlashcardSet).order_by(FlashcardSet.id.desc()).all()
    
    total_due_all = 0
    completed_today_all = 0
    decks_result = []
    now = datetime.utcnow()
    today_date = now.date()
    NEW_CARDS_DAILY_LIMIT = 20  # Лимит новых карточек в день

    for d in decks:
        total_cards = len(d.cards)
        due_cards = 0      
        new_cards_available = 0      
        learning_cards = 0 
        deck_completed = 0

        new_counter = 0
        for card in d.cards:
            card_reps = card.reps if card.reps is not None else 0
            card_due = card.due_date.date() if card.due_date else today_date

            if card_reps == 0:
                if new_counter < NEW_CARDS_DAILY_LIMIT:
                    new_cards_available += 1
                    new_counter += 1
            elif card_due > today_date:
                learning_cards += 1
                deck_completed += 1
            else:
                due_cards += 1

        deck_planned_total = due_cards + new_cards_available + deck_completed
        total_due_all += deck_planned_total
        completed_today_all += deck_completed

        decks_result.append({
            "id": d.id,
            "title": d.title,
            "total_cards": total_cards,
            "new_cards": new_cards_available,
            "learning_cards": learning_cards,
            "due_cards": due_cards,
            "completed_today": deck_completed,
            "planned_today": deck_planned_total,
            "created_at": to_local_date(d.created_at) or "Недавно"
        })

    streak = calculate_streak(db)

    return {
        "today_due": total_due_all,
        "completed_today": completed_today_all,
        "streak_days": streak,
        "decks": decks_result
    }
# 6. Карточки конкретной колоды
@app.get("/api/decks/{deck_id}/cards")
def get_deck_cards(deck_id: int, db: Session = Depends(get_db)):
    deck = db.query(FlashcardSet).filter(FlashcardSet.id == deck_id).first()
    if not deck:
        return {"error": "Колода не найдена"}
    
    return {
        "deck_id": deck.id,
        "title": deck.title,
        "cards": [{"id": c.id, "question": c.question, "answer": c.answer} for c in deck.cards]
    }

# 7. Обработка оценки карточки (FSRS / SM-2) и фиксация прогресса
@app.post("/api/cards/{card_id}/review")
def review_card(card_id: int, rating: str = Form(...), db: Session = Depends(get_db)):
    card = db.query(Flashcard).filter(Flashcard.id == card_id).first()
    if not card:
        return {"error": "Карточка не найдена"}

    try:
        outcome = apply_review(card, rating, datetime.utcnow())
    except ValueError as exc:
        return {"error": str(exc)}

    db.add(outcome.log)
    db.commit()

    # Фиксируем дневную активность (Streak)
    today = date.today()
    existing_act = db.query(UserActivity).filter(UserActivity.activity_date == today).first()
    if not existing_act:
        db.add(UserActivity(activity_date=today))
        db.commit()

    return {
        "success": True,
        "rating_received": rating,
        "reps": card.reps,
        "lapses": card.lapses,
        "state": card.state,
        "stability": round(card.stability, 4),
        "difficulty": round(card.difficulty, 4),
        "interval_days": round(outcome.interval_days, 4),
        "next_in": human_interval(outcome.interval_days),
        "next_due": to_local(card.due_date),
    }
# 8/
@app.get("/api/decks/{deck_id}/due-cards")
def get_deck_due_cards(deck_id: int, early: bool = False, db: Session = Depends(get_db)):
    deck = db.query(FlashcardSet).filter(FlashcardSet.id == deck_id).first()
    if not deck:
        return {"error": "Колода не найдена"}

    now = datetime.utcnow()
    # early=True добавляет карточки, срок которых наступит до конца сегодняшнего
    # дня: так можно позаниматься досрочно, если вечером пользователь не вернётся.
    horizon = end_of_local_day(now) if early else now
    cards = select_due_cards(deck, now, NEW_CARDS_PER_DAY, until=horizon)
    upcoming = next_due_at(deck, now)

    return {
        "deck_id": deck.id,
        "title": deck.title,
        "next_due": to_local(upcoming),
        "cards": [
            {
                "id": c.id,
                "question": c.question,
                "answer": c.answer,
                "state": c.state,
                "stability": round(c.stability or 0.0, 4),
                "difficulty": round(c.difficulty or 0.0, 4),
            }
            for c in cards
        ],
    }
# 9. Тематические кластеры и коррекция плана по результатам теста (§4.3)
class TopicAnswer(BaseModel):
    card_id: int
    correct: bool

class TopicTestSubmission(BaseModel):
    deck_id: int
    topic: str
    answers: List[TopicAnswer]

@app.get("/api/decks/{deck_id}/topics")
def get_topics(deck_id: int, min_reviewed: int = 10, db: Session = Depends(get_db)):
    deck = db.query(FlashcardSet).filter(FlashcardSet.id == deck_id).first()
    if not deck:
        return {"error": "Колода не найдена"}

    topics = []
    for topic in topics_of_deck(deck):
        cluster = cards_in_topic(deck, topic)
        topics.append({
            "topic": topic,
            "cards": len(cluster),
            "reviewed": len([c for c in cluster if (c.reps or 0) > 0]),
            "test_ready": should_start_test(deck, topic, min_reviewed),
        })
    return {"deck_id": deck.id, "title": deck.title, "topics": topics}

@app.post("/api/decks/{deck_id}/topic-test")
def start_topic_test(
    deck_id: int,
    topic: str = Form(...),
    size: int = Form(5),
    db: Session = Depends(get_db),
):
    deck = db.query(FlashcardSet).filter(FlashcardSet.id == deck_id).first()
    if not deck:
        return {"error": "Колода не найдена"}

    plan = plan_topic_test(deck, topic, size=size, now=datetime.utcnow())
    by_id = {c.id: c for c in deck.cards}
    return {
        "topic": plan.topic,
        "mean_recall_expected": plan.mean_recall,
        "coefficient_if_applied": plan.coefficient,
        "cards": [
            {"id": card_id, "question": by_id[card_id].question, "answer": by_id[card_id].answer}
            for card_id in plan.card_ids
        ],
    }

@app.post("/api/topic-test/submit")
def submit_topic_test(payload: TopicTestSubmission, db: Session = Depends(get_db)):
    deck = db.query(FlashcardSet).filter(FlashcardSet.id == payload.deck_id).first()
    if not deck:
        return {"error": "Колода не найдена"}
    if not payload.answers:
        return {"error": "Нет ответов на тест"}

    correct = sum(1 for answer in payload.answers if answer.correct)
    mean_recall = correct / len(payload.answers)

    result = apply_topic_correction(
        deck,
        payload.topic,
        mean_recall,
        now=datetime.utcnow(),
        sample_size=len(payload.answers),
        sample_card_ids=[answer.card_id for answer in payload.answers],
    )
    db.commit()

    return {
        "success": True,
        "topic": result.topic,
        "correct": correct,
        "total": len(payload.answers),
        "mean_recall": round(result.mean_recall, 4),
        "coefficient": round(result.coefficient, 4),
        "applied": result.applied,
        "cards_changed": result.cards_changed,
    }

# 10. Источник карточки для разбора ошибки (уровень RAG)
@app.get("/api/cards/{card_id}/source")
def get_card_source(card_id: int, db: Session = Depends(get_db)):
    from database import DocumentChunk

    card = db.query(Flashcard).filter(Flashcard.id == card_id).first()
    if not card:
        return {"error": "Карточка не найдена"}
    if not card.source_chunk_id:
        return {"error": "У карточки нет ссылки на источник"}

    chunk = db.query(DocumentChunk).filter(DocumentChunk.id == card.source_chunk_id).first()
    if not chunk:
        return {"error": "Фрагмент источника не найден"}

    return {
        "card_id": card.id,
        "chunk_id": chunk.id,
        "text": chunk.text,
        "page": chunk.page,
        "heading_path": chunk.heading_path,
        "source_name": chunk.source_name,
    }

# Раздача интерфейса: открывается по адресу http://localhost:8000/
app.mount("/", StaticFiles(directory="web", html=True), name="web")

# ЗАПУСК СЕРВЕРА (СТРОГО В САМОМ КОНЦЕ ФАЙЛА)
if __name__ == "__main__":
    import uvicorn
    print("🚀 Сервер SmartStudyAI запущен на http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)