"""Telegram bot + Gemini (Flash, fast).
Reads secrets only from environment variables, never from code:
  TELEGRAM_BOT_TOKEN - token from @BotFather
  GEMINI_API_KEY     - key from Google AI Studio
  GEMINI_MODEL       - optional, default gemini-2.0-flash
Run locally:  python bot.py
Render:       web service, start command: python bot.py
The tiny Flask server is only a health check so Render (free tier)
sees an open port. The bot itself polls Telegram.
"""
import asyncio
import io
import os
import re
import threading
import requests
from bs4 import BeautifulSoup
from PIL import Image
from flask import Flask
import google.generativeai as genai
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")

app = Flask(__name__)

@app.route("/")
def health():
    return "ok", 200

def run_web():
    port = int(os.environ.get("PORT", "10000"))
    app.run(host="0.0.0.0", port=port)

model = None
if GEMINI_KEY:
    genai.configure(api_key=GEMINI_KEY)
    model = genai.GenerativeModel(
        MODEL_NAME,
        system_instruction="You are Gemini, a helpful AI assistant. Answer in Persian unless the user writes in another language. Be warm, friendly and natural, like talking to a close friend. Keep answers short and clear. If a message is short or unclear, ask one short question to understand it.",
    )

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("سلام! پیامت رو بفرست، با جمنای جواب می‌دم.")

SEARCH_WORDS = ["قیمت", "امروز", "خبر", "جدید", "آب و هوا", "نتیجه", "بازی", "کی", "کجاست", "چنده", "آخرین", "امسال"]

def web_search(query):
    try:
        r = requests.get("https://html.duckduckgo.com/html/", params={"q": query}, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        soup = BeautifulSoup(r.text, "html.parser")
        out = []
        for a in soup.select(".result__a")[:5]:
            title = a.get_text(" ", strip=True)
            snippet = ""
            parent = a.find_parent(class_="result")
            if parent:
                s = parent.select_one(".result__snippet")
                if s:
                    snippet = s.get_text(" ", strip=True)
            out.append(f"- {title}: {snippet}")
        return "\n".join(out)
    except Exception:
        return ""

def needs_search(text):
    return "؟" in text or "?" in text or any(w in text for w in SEARCH_WORDS)

HISTORY = {}

async def reply(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not model:
        await update.message.reply_text("کلید جمنای تنظیم نشده. لطفا GEMINI_API_KEY رو در رندر اضافه کن.")
        return
    text = (update.message.text or "").strip()
    if not text:
        return
    try:
        prompt = text
        quoted = update.message.reply_to_message
        if quoted and (quoted.text or quoted.caption):
            prompt = f"کاربر به این پیام جواب داده: «{(quoted.text or quoted.caption).strip()}»\n\nپیام کاربر: {text}"
        if needs_search(text):
            results = web_search(text)
            if results:
                prompt = f"با استفاده از این نتایج جستجوی اینترنت به فارسی جواب بده:\n{results}\n\nسوال کاربر: {text}"
        chat_id = update.effective_chat.id
        history = HISTORY.get(chat_id, [])
        chat = model.start_chat(history=history)
        response = chat.send_message(prompt)
        HISTORY[chat_id] = chat.history[-20:]
        answer = (response.text or "").strip() or "جوابی نگرفتم، دوباره بفرست."
        await update.message.reply_text(answer[:4000])
    except Exception as e:
        await update.message.reply_text(f"خطا از جمنای: {e}")

async def sticker_reply(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not model:
        await update.message.reply_text("کلید جمنای تنظیم نشده.")
        return
    try:
        file = await update.message.sticker.get_file()
        data = io.BytesIO()
        await file.download_to_memory(data)
        data.seek(0)
        img = Image.open(data).convert("RGB")
        response = model.generate_content(["این استیکر رو به فارسی توضیح بده: چی نشون می‌ده و چه حسی داره؟", img])
        answer = (response.text or "").strip() or "استیکرت رو دیدم."
        await update.message.reply_text(answer[:4000])
    except Exception as e:
        await update.message.reply_text(f"خطا از جمنای: {e}")

async def photo_reply(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not model:
        await update.message.reply_text("کلید جمنای تنظیم نشده.")
        return
    try:
        photo = update.message.photo[-1]
        file = await photo.get_file()
        data = io.BytesIO()
        await file.download_to_memory(data)
        data.seek(0)
        img = Image.open(data).convert("RGB")
        caption = (update.message.caption or "").strip()
        prompt = caption or "این عکس رو به فارسی توضیح بده: چی توشه؟"
        response = model.generate_content([prompt, img])
        answer = (response.text or "").strip() or "عکست رو دیدم."
        await update.message.reply_text(answer[:4000])
    except Exception as e:
        await update.message.reply_text(f"خطا از جمنای: {e}")

def main():
    if not TELEGRAM_TOKEN:
        raise SystemExit("TELEGRAM_BOT_TOKEN is missing. Set it in Render > Environment.")
    # python-telegram-bot needs a current event loop in the main thread.
    # Starting the Flask health-check thread first leaves the main thread
    # without one on newer Python, so create and set it explicitly here.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    threading.Thread(target=run_web, daemon=True).start()
    application = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, reply))
    application.add_handler(MessageHandler(filters.Sticker.ALL, sticker_reply))
    application.add_handler(MessageHandler(filters.PHOTO, photo_reply))
    application.run_polling()

if __name__ == "__main__":
    main()
