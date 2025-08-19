import os, io, json, base64, re, asyncio, math
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import requests
from dotenv import load_dotenv
from telegram import Update, InlineKeyboardMarkup, InlineKeyboardButton
from telegram.ext import Application, MessageHandler, filters, ContextTypes, CallbackQueryHandler, CommandHandler
from openai import OpenAI
from PIL import Image

load_dotenv()
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
USDA_API_KEY = os.environ["USDA_API_KEY"]

client = OpenAI(api_key=OPENAI_API_KEY)

FDC_SEARCH_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"
FDC_FOOD_URL   = "https://api.nal.usda.gov/fdc/v1/food/{fdcId}"

# --- Константы и плотности ---
DEFAULT_PLATE_DIAM_CM = 24.0  # можно поменять через /setup
# Плотности (средние), г/мл ~= г/см^3. Нужны для грубой конверсии объём->масса.
DENSITY = {
    "rice": 0.85, "pasta": 0.60, "potatoes": 0.75, "mashed potatoes": 0.70,
    "chicken breast": 1.05, "beef": 1.05, "pork": 1.05, "fish": 1.02,
    "salad": 0.25, "vegetables": 0.40, "broccoli": 0.40, "cucumber": 0.95, "tomato": 0.95,
    "bread": 0.27, "cheese": 1.10, "egg": 1.03, "omelette": 0.45, "soup": 0.98,
    "sauce": 1.05, "oil": 0.92, "avocado": 1.00, "oatmeal": 0.50, "yogurt": 1.03
}

SYSTEM_PROMPT = (
    "You are a nutrition & vision analyst. Detect up to 5 distinct edible items in the image, "
    "and any REFERENCE object (plate, fork, spoon, credit card). "
    "Return STRICT JSON ONLY with schema:\n"
    "{"
    "\"items\":[{\"name\":\"string\",\"bbox\":[x,y,w,h],\"area_px\":number,"
    "\"thickness_cm\":number,\"density_hint\":\"string\",\"confidence\":0..1}],"
    "\"reference\":{\"type\":\"plate|fork|spoon|card|none\",\"real_size_cm\":number,"
    "\"pixel_length\":number,\"plate_diameter_px\":number}, "
    "\"image_size\":[width,height],"
    "\"notes\":\"string\""
    "}\n"
    "Rules:\n"
    "- bbox is [x,y,w,h] in pixels.\n"
    "- area_px is the approximate top-down area of the item in pixels (mask area if possible; else bbox area).\n"
    "- thickness_cm is expected edible thickness (height) if placed on a plate (e.g., rice 2.0, salad 1.5, steak 2.5).\n"
    "- reference: if you see a card, assume 8.56 cm length; spoon 18 cm; fork 19 cm; if plate visible, estimate plate_diameter_px."
)

@dataclass
class Per100:
    kcal: float
    protein: float
    fat: float
    carbs: float

@dataclass
class ItemState:
    name: str
    grams: float
    per100: Per100
    confidence: Optional[float] = None

@dataclass
class ChatState:
    items: List[ItemState]
    message_id: Optional[int] = None
    plate_cm: float = DEFAULT_PLATE_DIAM_CM

STATE: Dict[int, ChatState] = {}

def _img_to_data_url(img_bytes: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(img_bytes).decode("utf-8")

def _ask_vision(img_bytes: bytes) -> dict:
    data_url = _img_to_data_url(img_bytes)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": "Analyze this meal; return JSON only."},
                {"type": "image_url", "image_url": {"url": data_url}}
            ]}
        ]
    )
    text = resp.choices[0].message.content.strip()
    if "```" in text:
        chunk = text.split("```")[-1]
        text = chunk.replace("json", "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    if m: text = m.group(0)
    return json.loads(text)

def _pixels_per_cm(vision: dict, fallback_plate_cm: float) -> float:
    ref = vision.get("reference") or {}
    img_w, img_h = (vision.get("image_size") or [0,0])
    # 1) Пробуем явный reference.pixel_length / real_size_cm
    real = ref.get("real_size_cm") or 0
    pix  = ref.get("pixel_length") or 0
    if real and pix:
        return pix / real  # px per cm
    # 2) Пробуем plate: plate_diameter_px / known plate cm
    plate_px = ref.get("plate_diameter_px") or 0
    if plate_px and fallback_plate_cm:
        return plate_px / float(fallback_plate_cm)
    # 3) Фолбэк по ширине изображения и предположению, что тарелка занимает ~60% кадра
    if img_w:
        approx_plate_px = img_w * 0.60
        return approx_plate_px / float(fallback_plate_cm)
    # Иначе грубая константа
    return 30.0  # px/cm

def _density_for(name: str, hint: Optional[str]) -> float:
    name_l = (name or "").lower()
    if hint and hint.lower() in DENSITY:
        return DENSITY[hint.lower()]
    # простые эвристики
    for key in ["rice","pasta","potato","mashed","salad","steak","chicken","beef","pork","fish","bread","cheese","soup","yogurt","oatmeal","avocado","vegetable","broccoli","cucumber","tomato","egg","omelette","sauce","oil"]:
        if key in name_l:
            # найдём ближайшее совпадение в словаре
            for k,v in DENSITY.items():
                if key in k:
                    return v
    return 1.0

def _estimate_grams(item: dict, px_per_cm: float) -> float:
    # объём ≈ площадь * толщина; площадь (см^2) = area_px / (px_per_cm^2)
    area_px = float(item.get("area_px") or 0)
    bbox = item.get("bbox") or [0,0,0,0]
    if area_px <= 0 and bbox and len(bbox)==4:
        area_px = float(bbox[2] * bbox[3])
    thickness_cm = float(item.get("thickness_cm") or 2.0)
    density = _density_for(item.get("name",""), item.get("density_hint"))
    cm2 = area_px / max(px_per_cm*px_per_cm, 1e-6)
    volume_cm3 = cm2 * thickness_cm
    grams = volume_cm3 * density
    # ограничим разумным диапазоном 10..1500 г
    return max(10.0, min(1500.0, grams))

def _fdc_search_one(name: str) -> Optional[dict]:
    r = requests.get(FDC_SEARCH_URL, params={"api_key": USDA_API_KEY, "query": name, "pageSize": 1}, timeout=20)
    r.raise_for_status()
    foods = r.json().get("foods") or []
    return foods[0] if foods else None

def _fdc_get_food(fid: int) -> dict:
    r = requests.get(FDC_FOOD_URL.format(fdcId=fid), params={"api_key": USDA_API_KEY}, timeout=20)
    r.raise_for_status()
    return r.json()

@dataclass
class Per100:
    kcal: float
    protein: float
    fat: float
    carbs: float

def _extract_per100(food: dict) -> Per100:
    kcal = prot = fat = carbs = 0.0
    for n in food.get("foodNutrients", []):
        nutrient = n.get("nutrient") or {}
        name = (nutrient.get("name") or "").lower()
        unit = (nutrient.get("unitName") or "").upper()
        amt  = n.get("amount") or 0.0
        if "energy" in name and unit == "KCAL": kcal = float(amt)
        elif name == "protein" and unit == "G": prot = float(amt)
        elif "total lipid" in name and unit == "G": fat = float(amt)
        elif "carbohydrate" in name and unit == "G": carbs = float(amt)
    return Per100(kcal=kcal, protein=prot, fat=fat, carbs=carbs)

def _scale(per100: Per100, grams: float) -> Dict[str, float]:
    k = grams / 100.0
    return {
        "kcal": round(per100.kcal * k),
        "protein": round(per100.protein * k, 1),
        "fat": round(per100.fat * k, 1),
        "carbs": round(per100.carbs * k, 1),
    }

def _kb(items: List['ItemState']) -> InlineKeyboardMarkup:
    rows = []
    for idx, it in enumerate(items):
        rows.append([
            InlineKeyboardButton(text=f"−10г {it.name[:12]}", callback_data=f"adj:{idx}:{max(10,int(it.grams)-10)}"),
            InlineKeyboardButton(text=f"+10г {it.name[:12]}", callback_data=f"adj:{idx}:{int(it.grams)+10}")
        ])
    return InlineKeyboardMarkup(rows)

def _render_message(items: List['ItemState'], notes: Optional[str] = None) -> str:
    lines = ["🍽 *Оценка по фото* (авто-масса)"]
    total = {"kcal":0, "protein":0.0, "fat":0.0, "carbs":0.0}
    for it in items:
        scaled = _scale(it.per100, it.grams)
        total["kcal"]   += scaled["kcal"]
        total["protein"]+= scaled["protein"]
        total["fat"]    += scaled["fat"]
        total["carbs"]  += scaled["carbs"]
        conf = f" ({int(it.confidence*100)}%)" if isinstance(it.confidence,(int,float)) else ""
        lines.append(
            f"• *{it.name}*{conf} — ~{int(it.grams)} г\n"
            f"  {scaled['kcal']} ккал | Б {scaled['protein']} г • Ж {scaled['fat']} г • У {scaled['carbs']} г"
        )
    lines.append("\n*ИТОГО по тарелке*:")
    lines.append(f"≈ *{total['kcal']} ккал* | Б *{round(total['protein'],1)}* • Ж *{round(total['fat'],1)}* • У *{round(total['carbs'],1)}*")
    if notes:
        lines.append(f"\n_Примечание модели:_ {notes}")
    lines.append("\nМожно подправить граммовку кнопками ниже.")
    return "\n".join(lines)

# --- Состояние ---
@dataclass
class ItemState:
    name: str
    grams: float
    per100: Per100
    confidence: Optional[float] = None

@dataclass
class ChatState:
    items: List[ItemState]
    message_id: Optional[int] = None
    plate_cm: float = DEFAULT_PLATE_DIAM_CM

STATE: Dict[int, ChatState] = {}

# --- Хэндлеры ---
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Привет! Пришли фото блюда — я распознаю состав и *сам* оценю массу и ккал/Б/Ж/У.\n"
        "Советы: снимай сверху, положи рядом вилку/карту — точность массы станет лучше.\n"
        "Команда: /setup plate 24 — диаметр тарелки по умолчанию (см).",
        parse_mode="Markdown"
    )

async def cmd_setup(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    if len(context.args) >= 2 and context.args[0].lower() == "plate":
        try:
            cm = float(context.args[1])
            st = STATE.get(chat_id) or ChatState(items=[], plate_cm=cm)
            st.plate_cm = cm
            STATE[chat_id] = st
            await update.message.reply_text(f"Ок, диаметр тарелки по умолчанию: {cm} см.")
            return
        except Exception:
            pass
    await update.message.reply_text("Использование: /setup plate 24")

async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    st = STATE.get(chat_id) or ChatState(items=[])
    STATE[chat_id] = st

    await update.message.reply_chat_action("typing")
    photo = update.message.photo[-1]
    file = await context.bot.get_file(photo.file_id)
    bio = io.BytesIO()
    await file.download_to_memory(out=bio)
    img_bytes = bio.getvalue()

    vision = _ask_vision(img_bytes)
    px_per_cm = _pixels_per_cm(vision, st.plate_cm or DEFAULT_PLATE_DIAM_CM)
    items_raw = vision.get("items") or []
    notes = vision.get("notes") or ""

    items_state: List[ItemState] = []
    for it in items_raw[:5]:
        name = (it.get("name") or "").strip()
        if not name: continue
        grams_est = _estimate_grams(it, px_per_cm)
        conf = it.get("confidence")
        hit = _fdc_search_one(name)
        if not hit: 
            continue
        food = _fdc_get_food(hit["fdcId"])
        per100 = _extract_per100(food)
        if per100.kcal==0 and per100.protein==0 and per100.fat==0 and per100.carbs==0:
            continue
        items_state.append(ItemState(name=name, grams=grams_est, per100=per100, confidence=conf))

    if not items_state:
        await update.message.reply_text("Не смог оценить массу/нутриенты. Попробуй другое фото при хорошем свете или укажи /setup plate 24.")
        return

    STATE[chat_id].items = items_state
    text = _render_message(items_state, notes)
    sent = await update.message.reply_text(text, reply_markup=_kb(items_state), parse_mode="Markdown")
    STATE[chat_id].message_id = sent.message_id

async def on_adjust(q: Update, context: ContextTypes.DEFAULT_TYPE):
    query = q.callback_query
    await query.answer()
    chat_id = query.message.chat.id
    st = STATE.get(chat_id)
    if not st or not st.items:
        await query.message.edit_text("Сессия устарела. Пришли новое фото.")
        return
    try:
        _, idx, grams = query.data.split(":")
        idx = int(idx); grams = int(grams)
    except Exception:
        return
    if 0 <= idx < len(st.items):
        st.items[idx].grams = max(10, min(3000, grams))
    text = _render_message(st.items)
    await query.message.edit_text(text, reply_markup=_kb(st.items), parse_mode="Markdown")

async def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("setup", cmd_setup))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(CallbackQueryHandler(on_adjust, pattern=r"^adj:\d+:\d+$"))
    await app.initialize(); await app.start()
    print("Bot started")
    await app.updater.start_polling()
    await asyncio.Event().wait()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
