import os
import io
import glob
import time
import json
import sqlite3
from typing import Optional
from datetime import datetime, timedelta

import cv2
import numpy as np
import razorpay
from PIL import Image
import pillow_heif
from pypdf import PdfReader
from pydantic import BaseModel
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from google import genai
from google.genai import types

# Register HEIC/HEIF support globally in Pillow
pillow_heif.register_heif_opener()

app = FastAPI(title="Master AI Hastrekha & Samudrik Shastra Scanner")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=GEMINI_API_KEY)

RAZORPAY_KEY_ID = os.environ.get("RAZORPAY_KEY_ID", "").strip()
RAZORPAY_KEY_SECRET = os.environ.get("RAZORPAY_KEY_SECRET", "").strip()
rzp_client = razorpay.Client(auth=(RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET)) if RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET else None


def load_all_pdfs_from_folder():
    pdf_files = sorted(glob.glob("*.pdf"))
    if not pdf_files:
        return ""
    combined_text = ""
    for pdf_file in pdf_files:
        try:
            reader = PdfReader(pdf_file)
            combined_text += f"\n--- SOURCE: {pdf_file} ---\n"
            for page in reader.pages[:8]:
                text = page.extract_text()
                if text:
                    combined_text += text + "\n"
        except Exception:
            pass
    return combined_text[:8000]


ALL_PDF_KNOWLEDGE = load_all_pdfs_from_folder()


def init_db():
    conn = sqlite3.connect("users.db")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS memberships (
            phone TEXT PRIMARY KEY,
            plan_name TEXT,
            expires_at TEXT,
            single_credits INTEGER DEFAULT 0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS scan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            phone TEXT,
            user_name TEXT,
            topic TEXT,
            report_json TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


init_db()


def prepare_image_for_gemini(contents: bytes, filename: str):
    img = None
    # 1. Try OpenCV decode first
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    # 2. Fallback to Pillow + pillow-heif for HEIC/HEIF or exotic formats
    if img is None:
        try:
            pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            return None, None

    orig_h, orig_w = img.shape[:2]
    target_w = 1280
    scale = target_w / orig_w
    resized = cv2.resize(img, (target_w, int(orig_h * scale)))

    # High-precision CLAHE enhancement to reveal micro-lines, forks, and islands
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.3, tileGridSize=(8, 8))
    cl = clahe.apply(l_channel)
    enhanced_lab = cv2.merge((cl, a_channel, b_channel))
    enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    _, buffer = cv2.imencode(".jpg", enhanced_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buffer.tobytes(), "image/jpeg"


@app.post("/bhavishyafal")
async def get_master_bhavishyafal(
    phone: str = Form(default=""),
    user_name: str = Form(default="User"),
    question_topic: str = Form(default="Sampurna Bhavishyafal"),
    gender: str = Form(default="Not Specified"),
    right_hand: UploadFile = File(...),
    left_hand: Optional[UploadFile] = File(None),
):
    content_parts = []
    hands_uploaded_count = 0

    c_right = await right_hand.read()
    b_right, m_right = prepare_image_for_gemini(c_right, right_hand.filename or "")
    if b_right is None:
        return {"error": "Right Hand image format unsupported. Please upload a clear photo."}

    content_parts.append("UPLOADED AS RIGHT HAND (Primary Active Hand):")
    content_parts.append(types.Part.from_bytes(data=b_right, mime_type=m_right))
    hands_uploaded_count += 1

    if left_hand and left_hand.filename:
        c_left = await left_hand.read()
        if len(c_left) > 0:
            b_left, m_left = prepare_image_for_gemini(c_left, left_hand.filename or "")
            if b_left is not None:
                content_parts.append("UPLOADED AS LEFT HAND (Secondary Inherited Hand):")
                content_parts.append(types.Part.from_bytes(data=b_left, mime_type=m_left))
                hands_uploaded_count += 1

    prompt = f"""
    You are a Supreme Grandmaster of Indian Samudrik Shastra (Hastrekha Vigyan).
    CRITICAL: Do NOT give a template or generic horoscope! Every person's palm is unique.
    First visually inspect the EXACT lines, mounts, finger lengths, skin texture, crosses, islands, and forks visible in THIS SPECIFIC PHOTO, and cite those exact visual observations in every section so the reading is 100% unique to this image.

    USER DETAILS:
    - Name: {user_name}
    - Focus Question: {question_topic}
    - Gender: {gender}
    - Hands Uploaded: {hands_uploaded_count}

    SHASTRA REFERENCE NOTES:
    {ALL_PDF_KNOWLEDGE}

    STRICT RULES:
    1. **ANATOMICAL CHECK:** Verify thumb side (Thumb on Left = Right Hand; Thumb on Right = Left Hand). Mention if swapped.
    2. **VISUAL EVIDENCE MANDATE:** In every section, explicitly describe what you physically see on THIS palm (e.g., "Your Head line slopes deeply toward the Moon mount and has a fork at the end...", "Your Jupiter mount is elevated with a vertical line...", "Multiple horizontal Rahu lines cut the Life line between age 25-30...").
    3. **NO REPEATED TEMPLATES:** Never use generic filler sentences. Base every conclusion strictly on the visible geometry of this hand.
    4. **AGE MILESTONES:** Give exact age brackets calculated from line intersections and answer '{question_topic}' directly.

    Return strictly valid JSON in both Hindi (Devanagari) and English:
    {{
        "swabhav_vyavahar_aur_antarmann": {{
            "hindi": "Specific psychology, emotional habits, and strengths based on visible Head/Heart lines and mounts in Hindi",
            "english": "Specific psychology and strengths based on visible lines in English"
        }},
        "haath_ki_pehchan_aur_tulna": {{
            "hindi": "Anatomical verification of Right/Left hand and specific comparison of visible differences in Hindi",
            "english": "Anatomical verification and comparison in English"
        }},
        "sabse_badi_samasya_aur_bar_bar_hone_wali_rukawat": {{
            "hindi": "Exact #1 recurring obstacle visible on this palm (cuts, islands, weak mounts) and its root cause in Hindi",
            "english": "Exact #1 recurring obstacle visible on this palm in English"
        }},
        "rekhaon_ka_sukshma_nirikshan_achha_aur_bura": {{
            "hindi": "Detailed visual trace of Life, Head, Heart, Fate, and Sun lines separating strong yogas from doshas in Hindi",
            "english": "Detailed visual trace of major lines separating yogas from doshas in English"
        }},
        "sanyukt_bhavishyafal_aur_umra_ganana": {{
            "hindi": "Direct answer for {question_topic} with concrete age milestones calculated from this palm in Hindi",
            "english": "Direct answer with concrete age milestones in English"
        }},
        "upay_aur_karm_sudhar": {{
            "hindi": "Targeted Vedic remedies for the exact weak mounts/doshas seen on this hand in Hindi",
            "english": "Targeted Vedic remedies in English"
        }}
    }}
    """

    content_parts.append(prompt)

    prediction_result = None
    last_error = ""
    preferred_models = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.5-pro"]

    for model_name in preferred_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=content_parts,
                config=types.GenerateContentConfig(temperature=0.75),
            )
            clean_json = response.text.replace("```json", "").replace("```", "").strip()
            prediction_result = json.loads(clean_json)
            break
        except Exception as e:
            last_error = str(e)
            time.sleep(2)

    if not prediction_result:
        return {
            "error": "Gemini Vision prediction failed.",
            "details": last_error,
        }

       # Save report in SQLite history
    if phone.strip():
        # Database mein history save karne ka block
        try:
            conn = sqlite3.connect("users.db")
            conn.execute(
                "INSERT INTO scan_history (phone, user_name, topic, report_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    phone.strip(),
                    user_name,
                    question_topic,
                    json.dumps(prediction_result, ensure_ascii=False),
                    datetime.now().strftime("%d %b %Y, %I:%M %p"),
                ),
            )
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"Database Error: {e}")  # Error dekhne ke liye

    return {
        "status": "success",
        "hands_analyzed": hands_uploaded_count,
        "hastrekha_report": prediction_result,
    }


@app.get("/")
def serve_website():
    return FileResponse("index.html")


PLANS = {
    "single_49": {"amount": 4900, "days": 0, "credits": 1, "name": "1-Time Full Report (₹49)"},
    "vip_1m": {"amount": 24900, "days": 30, "credits": 0, "name": "1 Month VIP Unlimited (₹249)"},
    "vip_2m": {"amount": 39900, "days": 60, "credits": 0, "name": "2 Months VIP Unlimited (₹399)"},
    "vip_6m": {"amount": 49900, "days": 180, "credits": 0, "name": "6 Months Maha-VIP (₹499)"},
}

class OrderReq(BaseModel):
    plan_id: str
    phone: str

class VerifyReq(BaseModel):
    phone: str
    plan_id: str
    razorpay_order_id: str
    razorpay_payment_id: str
    razorpay_signature: str

class CouponReq(BaseModel):
    phone: str
    code: str

@app.get("/check-access/{phone}")
def check_access(phone: str):
    phone = phone.strip()
    if not phone:
        return {"unlocked": False, "plan": None}
    conn = sqlite3.connect("users.db")
    cur = conn.cursor()
    cur.execute("SELECT plan_name, expires_at, single_credits FROM memberships WHERE phone = ?", (phone,))
    row = cur.fetchone()
    if row:
        plan_name, expires_at, credits = row
        if expires_at and datetime.fromisoformat(expires_at) > datetime.now():
            conn.close()
            return {"unlocked": True, "plan": plan_name, "type": "vip"}
        if credits and credits > 0:
            conn.close()
            return {"unlocked": True, "plan": f"Credits: {credits}", "type": "credit"}
    cur.execute("SELECT COUNT(*) FROM scan_history WHERE phone = ?", (phone,))
    count = cur.fetchone()[0]
    conn.close()
    if count <= 1:
        return {"unlocked": True, "plan": "1st Free Scan", "type": "free"}
    return {"unlocked": False, "plan": None}

@app.get("/history/{phone}")
def get_history(phone: str):
    conn = sqlite3.connect("users.db")
    cur = conn.cursor()
    cur.execute(
        "SELECT id, user_name, topic, report_json, created_at FROM scan_history WHERE phone = ? ORDER BY id DESC LIMIT 15",
        (phone.strip(),)
    )
    rows = cur.fetchall()
    conn.close()
    items = []
    for r in rows:
        items.append({
            "id": r[0],
            "user_name": r[1],
            "topic": r[2],
            "report": json.loads(r[3]),
            "created_at": r[4]
        })
    return {"status": "success", "history": items}

@app.post("/create-order")
def create_order(req: OrderReq):
    if not rzp_client:
        raise HTTPException(status_code=500, detail="Razorpay keys missing on server")
    plan = PLANS.get(req.plan_id)
    if not plan:
        raise HTTPException(status_code=400, detail="Invalid plan")
    order = rzp_client.order.create({
        "amount": plan["amount"],
        "currency": "INR",
        "payment_capture": 1
    })
    return {"order_id": order["id"], "amount": plan["amount"], "key_id": RAZORPAY_KEY_ID, "plan_name": plan["name"]}

@app.post("/verify-payment")
def verify_payment(req: VerifyReq):
    if not rzp_client:
        raise HTTPException(status_code=500, detail="Razorpay not configured")
    rzp_client.utility.verify_payment_signature({
        "razorpay_order_id": req.razorpay_order_id,
        "razorpay_payment_id": req.razorpay_payment_id,
        "razorpay_signature": req.razorpay_signature
    })
    plan = PLANS[req.plan_id]
    conn = sqlite3.connect("users.db")
    if plan["days"] > 0:
        exp = (datetime.now() + timedelta(days=plan["days"])).isoformat()
        conn.execute(
            "INSERT INTO memberships (phone, plan_name, expires_at, single_credits) VALUES (?, ?, ?, 0) "
            "ON CONFLICT(phone) DO UPDATE SET plan_name=excluded.plan_name, expires_at=excluded.expires_at",
            (req.phone.strip(), plan["name"], exp)
        )
    else:
        conn.execute(
            "INSERT INTO memberships (phone, plan_name, expires_at, single_credits) VALUES (?, ?, NULL, 1) "
            "ON CONFLICT(phone) DO UPDATE SET single_credits = single_credits + 1, plan_name=excluded.plan_name",
            (req.phone.strip(), plan["name"])
        )
    conn.commit()
    conn.close()
    return {"status": "success", "plan": plan["name"]}

@app.post("/apply-coupon")
def apply_coupon(req: CouponReq):
    if req.code.strip().upper() in ["VEDICFREE", "ADMIN100", "VIP2026"]:
        exp = (datetime.now() + timedelta(days=30)).isoformat()
        conn = sqlite3.connect("users.db")
        conn.execute(
            "INSERT INTO memberships (phone, plan_name, expires_at, single_credits) VALUES (?, 'Admin VIP (30 Days)', ?, 0) "
            "ON CONFLICT(phone) DO UPDATE SET plan_name='Admin VIP (30 Days)', expires_at=excluded.expires_at",
            (req.phone.strip(), exp)
        )
        conn.commit()
        conn.close()
        return {"status": "success"}
    raise HTTPException(status_code=400, detail="Invalid coupon code")
