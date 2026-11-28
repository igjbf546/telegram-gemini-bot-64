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
import os
import threading
from flask import Flask
import google.generativeai as genai
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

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
        system_instruction="You are a helpful assistant. Answer in Persian unless the user writes in another language. Keep answers short and clear.",
    )

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("سلام! پیامت رو بفرست، با جمنای جواب می‌دم.")

async def reply(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not model:
        await update.message.reply_text("کلید جمنای تنظیم نشده. لطفا GEMINI_API_KEY رو در رندر اضافه کن.")
        return
    text = (update.message.text or "").strip()
    if not text:
        return
    try:
        response = model.generate_content(text)
        answer = (response.text or "").strip() or "جوابی نگرفتم، دوباره بفرست."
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
    application.run_polling()

if __name__ == "__main__":
    main()
