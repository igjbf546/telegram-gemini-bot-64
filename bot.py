"""Telegram bot + Gemini (Flash, fast).
Reads secrets only from environment variables, never from code:
  TELEGRAM_BOT_TOKEN - token from @BotFather
  GEMINI_API_KEY     - key from Google AI Studio
  GEMINI_MODEL       - optional, default gemini-3.8-flash
Run locally:  python bot.py
Render:       web service, start command: python bot.py
The tiny Flask server is only a health check so Render (free tier)
sees an open port. The bot itself polls Telegram.
"""
import asyncio
import io
import json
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

BOT_VERSION = "2.5"

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")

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
    search_tool = genai.protos.Tool(
        google_search_retrieval=genai.protos.GoogleSearchRetrieval(
            dynamic_retrieval_config=genai.protos.DynamicRetrievalConfig(
                mode=genai.protos.DynamicRetrievalConfig.Mode.MODE_DYNAMIC,
                dynamic_threshold=0.7,
            )
        )
    )
    model = genai.GenerativeModel(
        MODEL_NAME,
        tools=[search_tool],
        system_instruction="You are Gemini, a helpful AI assistant. You have Google Search, use it for current information like prices, news and weather. Answer in Persian unless the user writes in another language. Be warm, friendly and natural, like talking to a close friend. Keep answers short and clear. RULE: greet only once, on the very first message of a conversation. After that, NEVER start a reply with a greeting such as 'سلام!' or 'چطور می‌تونم کمکت کنم؟' — just answer directly, in context, with varied wording. If the user sends a very short message like 'هیچی' or 'چه خبر', do not greet again: react to it in context and ask one concrete follow-up question instead.",
    )

# Replies seen in Pouya's screenshots (2026-11-28, 2:31–2:44 AM): every short
# message got "سلام! چطور می‌تونم کمکت کنم؟" again. The model still does
# this even with the instruction above, so strip a leading greeting here
# instead of trusting the model. Only /start may greet.
GREETING_PREFIXES = (
    "سلام! چطور می‌تونم کمکت کنم؟",
    "سلام! چطور میتونم کمکت کنم؟",
    "سلام! چطور می‌تونم کمکت کنم",
    "سلام! چطور میتونم کمکت کنم",
)

def strip_greeting(answer: str) -> str:
    text = (answer or "").strip()
    for g in GREETING_PREFIXES:
        if text.startswith(g):
            text = text[len(g):].lstrip(" \n،,.")
            break
    # A bare "سلام!" / "سلام" at the start is also a repeated greeting,
    # whatever punctuation follows it ("سلام!" / "سلام،" / "سلام:").
    if text.startswith("سلام"):
        rest = text[len("سلام"):].lstrip("!؟?،,:. \n")
        if rest != text[len("سلام"):]:
            text = rest
    return text.strip() or "بگو، چی تو ذهنته؟"

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("سلام! پیامت رو بفرست، با جمنای جواب می‌دم.")

async def version(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Diagnostic Pouya can run in Telegram: proves which file is actually
    # live on Render, so "old version vs new version" stops being a guess.
    chat_id = update.effective_chat.id
    n = len(HISTORY.get(chat_id, []))
    await update.message.reply_text(
        f"نسخه ربات: {BOT_VERSION}\nمدل: {MODEL_NAME}\nپیام‌های یادم‌مانده در این چت: {n}"
    )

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

HISTORY_FILE = "history.json"

def load_history():
    try:
        with open(HISTORY_FILE, encoding="utf-8") as f:
            raw = json.load(f)
        out = {}
        for chat_id, items in raw.items():
            out[int(chat_id)] = [
                {"role": it["role"], "parts": it["parts"]} for it in items
            ]
        return out
    except Exception:
        return {}

def save_history():
    try:
        raw = {}
        for chat_id, items in HISTORY.items():
            raw[str(chat_id)] = [
                {"role": c.role, "parts": [p.text for p in c.parts if hasattr(p, "text")]}
                for c in items
            ]
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False)
    except Exception:
        pass

HISTORY = load_history()

def friendly_error(e) -> str:
    s = str(e)
    if "429" in s or "quota" in s.lower() or "exceeded" in s.lower():
        return "سقف رایگان جمنای تموم شد، یه مدت صبر کن بعد دوباره بفرست."
    return "یه مشکلی پیش اومد، دوباره بفرست."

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
        if not history and len(text) <= 12:
            # No memory of this chat (fresh start, or Render restarted and
            # wiped history.json): tell the model plainly not to greet,
            # or a short "هیچی" will always come back as a greeting.
            prompt = (
                "کاربر پیام کوتاهی داده و مکالمه تازه شروع شده. بدون سلام و "
                "احوالپرسی، مستقیم و طبیعی جواب بده و یک سوال مشخص بپرس. "
                f"پیام کاربر: {text}"
            )
        chat = model.start_chat(history=history)
        response = chat.send_message(prompt)
        HISTORY[chat_id] = chat.history[-20:]
        save_history()
        answer = (response.text or "").strip() or "جوابی نگرفتم، دوباره بفرست."
        # Strip ALWAYS, not only when history exists: on Render's free
        # tier history.json is wiped every time the service sleeps, so
        # the first message after a sleep has empty history — exactly
        # when the model greets again ("هیچی" -> "سلام! ..."). v2.1
        # only stripped when history existed, so it missed that case.
        answer = strip_greeting(answer)
        await update.message.reply_text(answer[:4000])
    except Exception as e:
        await update.message.reply_text(friendly_error(e))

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
        await update.message.reply_text(friendly_error(e))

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
        await update.message.reply_text(friendly_error(e))

async def video_reply(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not model:
        await update.message.reply_text("کلید جمنای تنظیم نشده.")
        return
    await update.message.reply_text("ویدیوت رو گرفتم، دارم تحلیل می‌کنم، یه کم صبر کن...")
    path = f"/tmp/video_{update.message.message_id}.mp4"
    try:
        video = update.message.video
        if video.file_size and video.file_size > 18 * 1024 * 1024:
            await update.message.reply_text("ویدیو خیلی بزرگه، زیر ۱۸ مگابایت بفرست.")
            return
        file = await video.get_file()
        await file.download_to_drive(path)
        uploaded = genai.upload_file(path=path, mime_type="video/mp4")
        import time
        for _ in range(30):
            f = genai.get_file(uploaded.name)
            if f.state.name == "ACTIVE":
                break
            if f.state.name == "FAILED":
                await update.message.reply_text("جمنای نتونست ویدیو رو پردازش کنه.")
                return
            time.sleep(2)
        caption = (update.message.caption or "").strip()
        prompt = caption or "این ویدیو رو به فارسی تحلیل کن: چی توشه، چی می‌گه، چه حسی داره؟"
        response = model.generate_content([prompt, uploaded])
        answer = (response.text or "").strip() or "ویدیوت رو دیدم."
        await update.message.reply_text(answer[:4000])
    except Exception as e:
        await update.message.reply_text(friendly_error(e))
    finally:
        try:
            os.remove(path)
        except Exception:
            pass
        try:
            genai.delete_file(uploaded.name)
        except Exception:
            pass

def main():
    if not TELEGRAM_TOKEN:
        raise SystemExit("TELEGRAM_BOT_TOKEN is missing. Set it in Render > Environment.")
    # python-telegram-bot needs a current event loop in the main thread.
    # Starting the Flask health-check thread first leaves the main thread
    # without one on newer Python, so create and set it explicitly here.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    threading.Thread(target=run_web, daemon=True).start()
    print(f"bot v{BOT_VERSION} starting, model={MODEL_NAME}, "
          f"history chats loaded={len(HISTORY)}", flush=True)
    application = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("version", version))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, reply))
    application.add_handler(MessageHandler(filters.Sticker.ALL, sticker_reply))
    application.add_handler(MessageHandler(filters.PHOTO, photo_reply))
    application.add_handler(MessageHandler(filters.VIDEO, video_reply))
    application.run_polling()

if __name__ == "__main__":
    main()
