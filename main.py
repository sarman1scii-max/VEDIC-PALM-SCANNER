import os
import io
import glob
import time
import json
import random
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

pillow_heif.register_heif_opener()

app = FastAPI(title="Master AI Hastrekha & Samudrik Shastra Scanner")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
client = genai.Client(api_key=GEMINI_API_KEY)

RAZORPAY_KEY_ID = os.environ.get("RAZORPAY_KEY_ID", "").strip()
RAZORPAY_KEY_SECRET = os.environ.get("RAZORPAY_KEY_SECRET", "").strip()
rzp_client = razorpay.Client(auth=(RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET)) if RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET else None

ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin123").strip()
OTP_STORE = {}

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
    conn.execute("CREATE TABLE IF NOT EXISTS memberships (phone TEXT PRIMARY KEY, plan_name TEXT, expires_at TEXT, single_credits INTEGER DEFAULT 0)")
    conn.execute("CREATE TABLE IF NOT EXISTS scan_history (id INTEGER PRIMARY KEY AUTOINCREMENT, phone TEXT, user_name TEXT, topic TEXT, report_json TEXT, created_at TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS plans_config (plan_id TEXT PRIMARY KEY, name TEXT, amount_inr INTEGER, days INTEGER, credits INTEGER, description TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS system_settings (key TEXT PRIMARY KEY, value TEXT)")

    default_plans = [
        ("single_49", "1-Time Full Report", 49, 0, 1, "1 बार पूरी रिपोर्ट + PDF डाउनलोड"),
        ("vip_1m", "1 Month VIP Unlimited", 249, 30, 0, "30 दिन अनलिमिटेड स्कैन + PDF"),
        ("vip_2m", "2 Months VIP Unlimited", 399, 60, 0, "60 दिन अनलिमिटेड परिवार स्कैन"),
        ("vip_6m", "6 Months Maha-VIP", 499, 180, 0, "180 दिन सबसे किफायती VIP"),
    ]
    for p in default_plans:
        conn.execute("INSERT OR IGNORE INTO plans_config (plan_id, name, amount_inr, days, credits, description) VALUES (?, ?, ?, ?, ?, ?)", p)

        default_settings = [
        ("free_scans_limit", "1"),
        ("coupons", "VEDICFREE,ADMIN100,VIP2026"),
        ("whatsapp_support", "917999396575"),
        ("maintenance_mode", "off"),
        ("banner_text", "🎁 नए उपयोगकर्ताओं के लिए पहला स्कैन बिल्कुल निःशुल्क (1st Scan Free)"),
        ("acharya_badge", "ॐ वैदिक ज्योतिष एवं विशेष अनुष्ठान केंद्र"),
        ("acharya_name", "आचार्य श्रवण व्यास (Banti Vyas)"),
        ("acharya_subtitle", "संस्थापक एवं निर्माता — Vedic Palm Scanner"),
        ("acharya_service_1", "नवग्रह शांति एवं दोष निवारण: राहु-केतु शांति, कालसर्प दोष, मंगल दोष, शनि साढ़ेसाती एवं पितृ दोष निवारण।"),
        ("acharya_service_2", "विशेष वैदिक अनुष्ठान व मंत्र जप: महामृत्युंजय जप, बगलामुखी अनुष्ठान, रुद्राभिषेक, चंडी पाठ एवं लक्ष्मी कुबेर यज्ञ।"),
        ("acharya_service_3", "व्यक्तिगत परामर्श एवं उपाय: हस्तरेखा व जन्मकुंडली विश्लेषण, विवाह बाधा, व्यापार वृद्धि एवं संतान सुख हेतु अचूक शास्त्रीय उपाय।"),
        ("acharya_phone", "7999396575"),
    ]

    for s in default_settings:
        conn.execute("INSERT OR IGNORE INTO system_settings (key, value) VALUES (?, ?)", s)

    conn.commit()
    conn.close()

init_db()
def get_setting(key: str, default: str = "") -> str:
    conn = sqlite3.connect("users.db")
    cur = conn.cursor()
    cur.execute("SELECT value FROM system_settings WHERE key = ?", (key,))
    row = cur.fetchone()
    conn.close()
    return row[0] if row else default

def get_all_plans():
    conn = sqlite3.connect("users.db")
    cur = conn.cursor()
    cur.execute("SELECT plan_id, name, amount_inr, days, credits, description FROM plans_config")
    rows = cur.fetchall()
    conn.close()
    return {r[0]: {"plan_id": r[0], "name": r[1], "amount_inr": r[2], "amount": r[2] * 100, "days": r[3], "credits": r[4], "description": r[5]} for r in rows}

def prepare_image_for_gemini(contents: bytes, filename: str):
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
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
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=2.3, tileGridSize=(8, 8)).apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    _, buffer = cv2.imencode(".jpg", enhanced, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buffer.tobytes(), "image/jpeg"

class OtpReq(BaseModel):
    phone: str
    otp: Optional[str] = None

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

class AdminLoginReq(BaseModel):
    password: str

class AdminUpdateReq(BaseModel):
    password: str
    plans: list
    settings: dict

class AdminGrantReq(BaseModel):
    password: str
    phone: str
    days: int
    credits: int

@app.get("/")
def serve_website():
    return FileResponse("index.html")

@app.get("/public-config")
def public_config():
    conn = sqlite3.connect("users.db")
    cur = conn.cursor()
    cur.execute("SELECT key, value FROM system_settings")
    all_settings = dict(cur.fetchall())
    conn.close()
    return {
        "plans": list(get_all_plans().values()),
        "banner_text": all_settings.get("banner_text", ""),
        "whatsapp_support": all_settings.get("whatsapp_support", ""),
        "maintenance_mode": all_settings.get("maintenance_mode", "off"),
        "free_scans_limit": int(all_settings.get("free_scans_limit", "1")),
        "settings": all_settings,
    }

@app.post("/send-otp")
def send_otp(req: OtpReq):
    phone = req.phone.strip()
    if len(phone) != 10 or not phone.isdigit():
        raise HTTPException(status_code=400, detail="कृपया 10 अंकों का सही मोबाइल नंबर दर्ज करें।")
    code = str(random.randint(100000, 999999))
    OTP_STORE[phone] = {"code": code, "expires": time.time() + 300}
    wa_msg = f"Vedic Palm Scanner OTP: {code} (5 मिनट तक मान्य)"
    wa_url = "https://" + "wa.me" + f"/91{phone}?text={wa_msg}"
    return {"status": "success", "message": "OTP जनरेट हो गया है।", "demo_otp": code, "whatsapp_url": wa_url}

@app.post("/verify-otp")
def verify_otp(req: OtpReq):
    phone = req.phone.strip()
    record = OTP_STORE.get(phone)
    if not record or time.time() > record["expires"]:
        raise HTTPException(status_code=400, detail="OTP समाप्त हो गया है, कृपया दोबारा भेजें।")
    if req.otp and req.otp.strip() == record["code"]:
        del OTP_STORE[phone]
        return {"status": "verified", "phone": phone}
    raise HTTPException(status_code=400, detail="गलत OTP दर्ज किया गया है।")
@app.post("/bhavishyafal")
async def get_master_bhavishyafal(
    phone: str = Form(default=""),
    user_name: str = Form(default="User"),
    question_topic: str = Form(default="Sampurna Bhavishyafal"),
    gender: str = Form(default="Not Specified"),
    right_hand: UploadFile = File(...),
    left_hand: Optional[UploadFile] = File(None),
):
    if get_setting("maintenance_mode") == "on":
        return {"error": "सिस्टम में अभी अपडेट चल रहा है। कृपया कुछ देर बाद प्रयास करें।"}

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
    You are an expert Vedic Palmist (Samudrik Shastra Acharya).
    CRITICAL: Analyze ONLY the ACTUAL visual lines in the uploaded image(s) for {user_name} ({gender}).
    Every person's reading must be completely different and strictly based on what is actually visible here.

    ANATOMICAL PALM RULE (PALM FACING CAMERA, FINGERS UP):
    - Thumb on the RIGHT side of the image = RIGHT HAND.
    - Thumb on the LEFT side of the image = LEFT HAND.
    Trust the user's upload slot labels unless the thumb clearly proves otherwise using the rule above.

    USER QUERY:
    - Name: {user_name}
    - Gender: {gender}
    - Specific Question: {question_topic}

    REFERENCE SHASTRA NOTES:
    {ALL_PDF_KNOWLEDGE}

    Return strictly valid JSON in natural Hindi (Devanagari) and English:
    {{
        "swabhav_vyavahar_aur_antarmann": {{
            "hindi": "Describe {user_name}'s exact personality, thinking style, and emotional nature based on actual palm geometry in Hindi",
            "english": "Personality and emotional analysis in English"
        }},
        "haath_ki_pehchan_aur_tulna": {{
            "hindi": "Confirm Right Hand (thumb on right) and Left Hand (thumb on left) properly, and compare both hands in Hindi",
            "english": "Accurate anatomical verification and comparison in English"
        }},
        "sabse_badi_samasya_aur_bar_bar_hone_wali_rukawat": {{
            "hindi": "Identify the true specific weak point or recurring challenge visible on THIS palm in Hindi",
            "english": "True specific recurring obstacle visible on this palm in English"
        }},
        "rekhaon_ka_sukshma_nirikshan_achha_aur_bura": {{
            "hindi": "Trace the actual Life, Head, Heart, Fate, and Sun lines visible in this photo in Hindi",
            "english": "Detailed visual trace of major lines and mounts in English"
        }},
        "sanyukt_bhavishyafal_aur_umra_ganana": {{
            "hindi": "Directly answer '{question_topic}' for {user_name} with realistic age milestones in Hindi",
            "english": "Direct answer for {question_topic} with age milestones in English"
        }},
        "upay_aur_karm_sudhar": {{
            "hindi": "Give practical Vedic remedies tailored ONLY to the weak mounts/lines found in this reading in Hindi",
            "english": "Practical Vedic remedies tailored to this reading in English"
        }}
    }}
    """

    content_parts.append(prompt)

    prediction_result = None
    last_error = ""
    preferred_models = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-4-neon"]

    for model_name in preferred_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=content_parts,
                config=types.GenerateContentConfig(temperature=0.95),
            )
            clean_json = response.text.replace("```json", "").replace("```", "").strip()
            prediction_result = json.loads(clean_json)
            break
        except Exception as e:
            last_error = str(e)
            time.sleep(2)

    if not prediction_result:
        return {"error": "Gemini Vision prediction failed.", "details": last_error}

    clean_phone = phone.strip()
    if clean_phone:
        try:
            conn = sqlite3.connect("users.db")
            conn.execute(
                "INSERT INTO scan_history (phone, user_name, topic, report_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (clean_phone, user_name, question_topic, json.dumps(prediction_result, ensure_ascii=False), datetime.now().strftime("%d %b %Y, %I:%M %p")),
            )
            cur = conn.cursor()
            cur.execute("SELECT expires_at, single_credits FROM memberships WHERE phone = ?", (clean_phone,))
            m_row = cur.fetchone()
            if m_row:
                exp_at, creds = m_row
                is_vip = exp_at and datetime.fromisoformat(exp_at) > datetime.now()
                if not is_vip and creds and creds > 0:
                    conn.execute("UPDATE memberships SET single_credits = single_credits - 1 WHERE phone = ?", (clean_phone,))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"Database Error: {e}")

    return {"status": "success", "hands_analyzed": hands_uploaded_count, "hastrekha_report": prediction_result}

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
    free_limit = int(get_setting("free_scans_limit", "1"))
    if count <= free_limit:
        return {"unlocked": True, "plan": f"Free Scan ({count}/{free_limit})", "type": "free"}
    return {"unlocked": False, "plan": None}

@app.get("/history/{phone}")
def get_history(phone: str):
    conn = sqlite3.connect("users.db")
    cur = conn.cursor()
    cur.execute(
        "SELECT id, user_name, topic, report_json, created_at FROM scan_history WHERE phone = ? ORDER BY id DESC LIMIT 20",
        (phone.strip(),),
    )
    rows = cur.fetchall()
    conn.close()
    return {"status": "success", "history": [{"id": r[0], "user_name": r[1], "topic": r[2], "report": json.loads(r[3]), "created_at": r[4]} for r in rows]}

@app.post("/create-order")
def create_order(req: OrderReq):
    if not rzp_client:
        raise HTTPException(status_code=500, detail="Razorpay keys missing on server")
    plan = get_all_plans().get(req.plan_id)
    if not plan:
        raise HTTPException(status_code=400, detail="Invalid plan")
    order = rzp_client.order.create({"amount": plan["amount"], "currency": "INR", "payment_capture": 1})
    return {"order_id": order["id"], "amount": plan["amount"], "key_id": RAZORPAY_KEY_ID, "plan_name": f"{plan['name']} (₹{plan['amount_inr']})"}

@app.post("/verify-payment")
def verify_payment(req: VerifyReq):
    if not rzp_client:
        raise HTTPException(status_code=500, detail="Razorpay not configured")
    rzp_client.utility.verify_payment_signature({
        "razorpay_order_id": req.razorpay_order_id,
        "razorpay_payment_id": req.razorpay_payment_id,
        "razorpay_signature": req.razorpay_signature,
    })
    plan = get_all_plans()[req.plan_id]
    conn = sqlite3.connect("users.db")
    if plan["days"] > 0:
        exp = (datetime.now() + timedelta(days=plan["days"])).isoformat()
        conn.execute(
            "INSERT INTO memberships (phone, plan_name, expires_at, single_credits) VALUES (?, ?, ?, 0) "
            "ON CONFLICT(phone) DO UPDATE SET plan_name=excluded.plan_name, expires_at=excluded.expires_at",
            (req.phone.strip(), plan["name"], exp),
        )
    else:
        add_credits = plan["credits"] if plan["credits"] > 0 else 1
        conn.execute(
            "INSERT INTO memberships (phone, plan_name, expires_at, single_credits) VALUES (?, ?, NULL, ?) "
            "ON CONFLICT(phone) DO UPDATE SET single_credits = single_credits + ?, plan_name=excluded.plan_name",
            (req.phone.strip(), plan["name"], add_credits, add_credits),
        )
    conn.commit()
    conn.close()
    return {"status": "success", "plan": plan["name"]}

@app.post("/apply-coupon")
def apply_coupon(req: CouponReq):
    valid_coupons = [c.strip().upper() for c in get_setting("coupons", "VEDICFREE,ADMIN100,VIP2026").split(",") if c.strip()]
    if req.code.strip().upper() in valid_coupons:
        exp = (datetime.now() + timedelta(days=30)).isoformat()
        conn = sqlite3.connect("users.db")
        conn.execute(
            "INSERT INTO memberships (phone, plan_name, expires_at, single_credits) VALUES (?, 'Admin VIP (30 Days)', ?, 0) "
            "ON CONFLICT(phone) DO UPDATE SET plan_name='Admin VIP (30 Days)', expires_at=excluded.expires_at",
            (req.phone.strip(), exp),
        )
        conn.commit()
        conn.close()
        return {"status": "success"}
    raise HTTPException(status_code=400, detail="Invalid coupon code")

@app.post("/admin/dashboard")
def admin_dashboard(req: AdminLoginReq):
    if req.password.strip() != ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail="गलत Admin पासवर्ड!")
    conn = sqlite3.connect("users.db")
    cur = conn.cursor()
    cur.execute("SELECT key, value FROM system_settings")
    settings = dict(cur.fetchall())
    cur.execute("SELECT COUNT(*) FROM scan_history")
    total_scans = cur.fetchone()[0]
    cur.execute("SELECT COUNT(DISTINCT phone) FROM scan_history")
    total_users = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM memberships")
    total_members = cur.fetchone()[0]
    cur.execute("SELECT id, phone, user_name, topic, created_at FROM scan_history ORDER BY id DESC LIMIT 20")
    recent_scans = [{"id": r[0], "phone": r[1], "user_name": r[2], "topic": r[3], "created_at": r[4]} for r in cur.fetchall()]
    cur.execute("SELECT phone, plan_name, expires_at, single_credits FROM memberships ORDER BY rowid DESC LIMIT 20")
    members = [{"phone": r[0], "plan_name": r[1], "expires_at": r[2], "credits": r[3]} for r in cur.fetchall()]
    conn.close()
    return {
        "status": "success",
        "plans": list(get_all_plans().values()),
        "settings": settings,
        "stats": {"total_scans": total_scans, "total_users": total_users, "total_members": total_members},
        "recent_scans": recent_scans,
        "members": members,
    }

@app.post("/admin/update-system")
def admin_update_system(req: AdminUpdateReq):
    if req.password.strip() != ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail="गलत Admin पासवर्ड!")
    conn = sqlite3.connect("users.db")
    for p in req.plans:
        conn.execute(
            "UPDATE plans_config SET name=?, amount_inr=?, days=?, credits=?, description=? WHERE plan_id=?",
            (p["name"], int(p["amount_inr"]), int(p["days"]), int(p["credits"]), p["description"], p["plan_id"]),
        )
    for k, v in req.settings.items():
        conn.execute(
            "INSERT INTO system_settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (k, str(v)),
        )
    conn.commit()
    conn.close()
    return {"status": "success", "message": "सभी प्लान और सिस्टम सेटिंग्स तुरंत अपडेट हो गई हैं!"}

@app.post("/admin/grant-vip")
def admin_grant_vip(req: AdminGrantReq):
    if req.password.strip() != ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail="गलत Admin पासवर्ड!")
    phone = req.phone.strip()
    if not phone:
        raise HTTPException(status_code=400, detail="मोबाइल नंबर दर्ज करें।")
    conn = sqlite3.connect("users.db")
    if req.days > 0:
        exp = (datetime.now() + timedelta(days=req.days)).isoformat()
        conn.execute(
            "INSERT INTO memberships (phone, plan_name, expires_at, single_credits) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(phone) DO UPDATE SET plan_name=excluded.plan_name, expires_at=excluded.expires_at, single_credits=excluded.single_credits",
            (phone, f"Admin VIP ({req.days} Days)", exp, req.credits),
        )
    else:
        conn.execute(
            "INSERT INTO memberships (phone, plan_name, expires_at, single_credits) VALUES (?, ?, NULL, ?) "
            "ON CONFLICT(phone) DO UPDATE SET plan_name=excluded.plan_name, single_credits=single_credits + ?",
            (phone, f"Admin Credits ({req.credits})", req.credits, req.credits),
        )
    conn.commit()
    conn.close()
    return {"status": "success", "message": f"{phone} को प्लान/क्रेडिट दे दिया गया है।"}
