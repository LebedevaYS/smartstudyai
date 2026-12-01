import json
import re
import requests
from datetime import datetime, date, timedelta
from fastapi import FastAPI, UploadFile, File, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from pypdf import PdfReader
from database import init_db, SessionLocal, FlashcardSet, Flashcard, UserActivity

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
# 1. Генерация карточек
@app.post("/api/generate-cards")
async def generate_cards(
    file: UploadFile = File(None),
    text_input: str = Form(None),
    topic: str = Form(None),
    db: Session = Depends(get_db)
):
    content = ""
    if file:
        content = extract_text_from_file(file)
    elif text_input:
        content = text_input

    if not content.strip():
        return {"error": "Не удалось извлечь текст из источника"}

    content_chunk = content[:2000]
    topic_instruction = f"Тема: {topic}" if (topic and topic.strip()) else "Придумай краткое название темы (2-4 слова) на русском языке на основе текста."

    prompt = f"""Ты — ИИ-ассистент. Проанализируй текст и верни СТРОГО JSON-объект.

{topic_instruction}

Текст:
{content_chunk}

Формат ответа JSON:
{{
  "deck_title": "Название темы",
  "cards": [
    {{"question": "Вопрос 1", "answer": "Ответ 1"}},
    {{"question": "Вопрос 2", "answer": "Ответ 2"}}
  ]
}}
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2}
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        raw_text = response.json().get("response", "")
        data = json.loads(raw_text)

        ai_title = data.get("deck_title") or data.get("title") or data.get("topic") or data.get("name")

        if topic and topic.strip():
            final_deck_title = topic.strip()
        elif ai_title and isinstance(ai_title, str) and len(ai_title.strip()) > 0:
            final_deck_title = ai_title.strip()
        else:
            final_deck_title = "Новая колода"

        new_deck = FlashcardSet(title=final_deck_title)
        db.add(new_deck)
        db.commit()
        db.refresh(new_deck)

        cards_data = data.get("cards", [])
        saved_cards = []
        
        for item in cards_data:
            if isinstance(item, dict) and "question" in item and "answer" in item:
                card = Flashcard(
                    set_id=new_deck.id,
                    question=item["question"],
                    answer=item["answer"],
                    card_type="qa"
                )
                db.add(card)
                saved_cards.append(card)

        db.commit()

        created_time_str = new_deck.created_at.strftime("%d.%m.%Y %H:%M") if hasattr(new_deck, 'created_at') and new_deck.created_at else datetime.now().strftime("%d.%m.%Y %H:%M")

        return {
            "success": True, 
            "deck_id": new_deck.id,
            "deck_title": final_deck_title,
            "created_at": created_time_str,
            "cards_count": len(saved_cards),
            "cards": [{"id": c.id, "question": c.question, "answer": c.answer} for c in saved_cards]
        }

    except Exception as e:
        return {"error": f"Ошибка сервера: {str(e)}"}

# 2. Получение списка всех колод
@app.get("/api/decks")
def get_decks(db: Session = Depends(get_db)):
    decks = db.query(FlashcardSet).order_by(FlashcardSet.id.desc()).all()
    result = []
    for d in decks:
        created_str = d.created_at.strftime("%d.%m.%Y %H:%M") if hasattr(d, 'created_at') and d.created_at else "Недавно"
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
            "created_at": d.created_at.strftime("%d.%m.%Y") if hasattr(d, 'created_at') and d.created_at else "Недавно"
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
    
    now = datetime.utcnow()
    
    # Увеличиваем счетчик повторений при каждом ответе
    if card.reps is None:
        card.reps = 0
    card.reps += 1  # 👈 Вот здесь увеличиваем reps на 1!
    
    # Логика интервалов FSRS / SM-2
    if rating in ["Again", "Снова"]:
        card.due_date = now + timedelta(minutes=5)
        # Если нажали "Снова", можно сбросить reps или оставить прогресс — по вашему желанию
    elif rating in ["Hard", "Трудно"]:
        card.due_date = now + timedelta(days=2)
    elif rating in ["Good", "Хорошо"]:
        card.due_date = now + timedelta(days=4)
    elif rating in ["Easy", "Легко"]:
        card.due_date = now + timedelta(days=7)
    else:
        card.due_date = now + timedelta(days=1)
    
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
        "next_due": card.due_date.strftime("%d.%m.%Y %H:%M")
    }
# 8/
@app.get("/api/decks/{deck_id}/due-cards")
def get_deck_due_cards(deck_id: int, db: Session = Depends(get_db)):
    deck = db.query(FlashcardSet).filter(FlashcardSet.id == deck_id).first()
    if not deck:
        return {"error": "Колода не найдена"}
    
    now = datetime.utcnow()
    today_date = now.date()
    NEW_CARDS_DAILY_LIMIT = 20  # 👈 Лимит новых карточек в день

    due_cards = []
    new_cards_count = 0

    for c in deck.cards:
        card_reps = c.reps if c.reps is not None else 0
        card_due = c.due_date.date() if c.due_date else today_date

        if card_reps == 0:
            # Если это новая карточка, выдаем ее только если не превысили дневной лимит
            if new_cards_count < NEW_CARDS_DAILY_LIMIT:
                due_cards.append({
                    "id": c.id,
                    "question": c.question,
                    "answer": c.answer
                })
                new_cards_count += 1
        elif card_due <= today_date:
            # Карточки, у которых подошел срок повторения
            due_cards.append({
                "id": c.id,
                "question": c.question,
                "answer": c.answer
            })
    
    return {
        "deck_id": deck.id,
        "title": deck.title,
        "cards": due_cards
    }
# ЗАПУСК СЕРВЕРА (СТРОГО В САМОМ КОНЦЕ ФАЙЛА)
if __name__ == "__main__":
    import uvicorn
    print("🚀 Сервер SmartStudyAI запущен на http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)