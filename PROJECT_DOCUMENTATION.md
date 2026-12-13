# 🔮 VEDIC PALM SCANNER — COMPLETE TECHNICAL KNOWLEDGE BASE & MASTER AI PROMPT

> **Permanent Reference Document for Developers & AI Assistants**  
> **Repository:** `sarman1scii-max/VEDIC-PALM-SCANNER`  
> **Live Hosting:** Render Web Service (`https://onrender.com`)  
> **Founder & Acharya:** आचार्य श्रवण व्यास (Banti Vyas) | Contact: `+91 79993 96575`

---

## ⚠️ CRITICAL AI CODING RULES (MUST FOLLOW IN EVERY CHAT)
1. **Chunked Code Delivery (80–120 Lines Max):** Never output full `main.py` or `index.html` in a single message. Always divide code into small, numbered parts (Part 1, Part 2, Part 3...) with exact paste instructions so copy-paste never truncates.
2. **External URL Truncation Shield:** Chat platforms auto-truncate raw URLs. Always construct external URLs dynamically or in reverse in code:
   - **Razorpay Checkout JS:** `"sj.tuokcehc/1v/moc.yaprozar.tuokcehc//:sptth".split("").reverse().join("")`
   - **HEIC Converter JS:** `"sj.nim.yna2cieh/tsid/4.0.0@yna2cieh/mpn/ten.rviledsj.ndc//:sptth".split("").reverse().join("")`
   - **WhatsApp Share Base:** `"=txet?/em.aw//:sptth".split("").reverse().join("")`
   - **WhatsApp OTP URL (Python):** `"https://" + "wa.me" + f"/91{phone}?text={wa_msg}"`
3. **Active Gemini Vision Models (2026+):** Verify active models before editing. Use fallback list `["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-4-neon"]` with `temperature=0.95`.
4. **Anatomical Palm Rule (Palm Facing Camera, Fingers Up):**
   - **Thumb on RIGHT side of image = RIGHT HAND (दाहिना हाथ)**
   - **Thumb on LEFT side of photo = LEFT HAND (बायां हाथ)**

---

## CHAPTER 1 – Project Overview
* **Introduction:** AI-powered Vedic Palmistry (हस्तरेखा एवं सामुद्रिक शास्त्र) web platform combining traditional Indian Shastra texts with computer vision.
* **Purpose & Vision:** Provide instant, personalized palm readings in Hindi & English alongside direct consultation and Vedic rituals by **आचार्य श्रवण व्यास (Banti Vyas)**.
* **Core User Journey:**
  1. Enter Name & 10-digit Mobile Number -> Verify via 6-digit OTP (Screen / WhatsApp).
  2. Select Gender & Focus Question (or type a custom question).
  3. Upload Right Hand (mandatory) & Left Hand (optional) photos (JPG, PNG, HEIC supported).
  4. Receive 6-part bilingual AI reading -> Download/Print PDF or Share on WhatsApp.
  5. 1st Scan is Free; subsequent scans unlock via Razorpay (Single Scan / VIP Plans) or Admin Coupon.

---

## CHAPTER 2 – Complete Technical Architecture
* **Frontend:** Single-file `index.html` (Vanilla HTML5, CSS3 Grid/Flexbox, JavaScript Fetch API, Print CSS for PDF export).
* **Backend:** `main.py` built on Python **FastAPI** with `uvicorn`.
* **Image Pipeline:** Client-side `heic2any` preview -> Server-side `pillow-heif` + OpenCV resize (`1280px` width) + **CLAHE** (`clipLimit=2.3`) contrast enhancement to highlight micro-lines.
* **Database:** SQLite (`users.db`) with 4 tables: `memberships`, `scan_history`, `plans_config`, `system_settings`.
* **Environment Variables (Render):**
  * `GEMINI_API_KEY`
  * `RAZORPAY_KEY_ID`
  * `RAZORPAY_KEY_SECRET`
  * `ADMIN_PASSWORD`

---

## CHAPTER 3 – Frontend Documentation (`index.html`)
* **Header & Admin Trigger:** Top offer banner (`#topBanner`), Title, Active Plan badge (`#planStatus`), and top-right `⚙️ Admin` button.
* **Scanner Form:** Name, Mobile + OTP verification box (`#otpBox`), Gender, Question Topic + Custom input (`#cBox`), Right/Left hand uploaders with live previews.
* **Report & Paywall UI:** Language toggle (`हिंदी` / `English`), PDF Print button (`window.print()`), WhatsApp Share button, 6 analysis cards (`#cards`), dynamic Razorpay plan cards (`#plansContainer`), and Coupon box.
* **Founder / Acharya Profile Card (Footer Section):**
  * Badge: `ॐ वैदिक ज्योतिष एवं विशेष अनुष्ठान केंद्र`
  * Name: `आचार्य श्रवण व्यास (Banti Vyas)` — `संस्थापक एवं निर्माता — Vedic Palm Scanner`
  * Services: नवग्रह शांति व दोष निवारण (राहु-केतु, कालसर्प, मंगल, शनि साढ़ेसाती, पितृ दोष), विशेष वैदिक अनुष्ठान (महामृत्युंजय, बगलामुखी, रुद्राभिषेक, चंडी पाठ, लक्ष्मी कुबेर यज्ञ), व्यक्तिगत परामर्श।
  * Direct Contact & Call CTA: `+91 79993 96575` (`tel:+917999396575`).
  * **Admin Control Requirement:** All Acharya profile fields (Title, Name, Subtitle, 3 Service Lines, Contact Phone) must be editable live from the Admin Control Panel and stored in `system_settings`.

---

## CHAPTER 4 – Backend API Reference (`main.py`)

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Serves `index.html` |
| `GET` | `/public-config` | Returns active plans, banner text, Acharya profile settings, maintenance status |
| `POST` | `/send-otp` | Generates 6-digit OTP (5-min TTL) & WhatsApp redirect URL |
| `POST` | `/verify-otp` | Validates OTP for phone verification |
| `POST` | `/bhavishyafal` | Processes palm images, queries Gemini Vision + PDF context, stores report in DB |
| `GET` | `/check-access/{phone}` | Checks VIP expiry, single credits, or free scan quota |
| `GET` | `/history/{phone}` | Fetches up to 20 past reports for the user |
| `POST` | `/create-order` | Creates Razorpay payment order in INR |
| `POST` | `/verify-payment` | Verifies HMAC signature & activates VIP/Credits |
| `POST` | `/apply-coupon` | Validates admin coupons for 30-day VIP access |
| `POST` | `/admin/dashboard` | Returns stats, plans, settings, recent scans, and members |
| `POST` | `/admin/update-system` | Updates plans, coupons, banner, maintenance mode, and Acharya profile live |
| `POST` | `/admin/grant-vip` | Manually grants VIP days or credits to any user phone |

---

## CHAPTER 5 – Gemini AI Intelligence System
* **Shastra Knowledge Base:** On startup, `load_all_pdfs_from_folder()` extracts up to 8 pages per `.pdf` file (capped at 8,000 characters) and injects it into the prompt.
* **Structured JSON Output:** Enforces strict JSON keys (`swabhav_vyavahar_aur_antarmann`, `haath_ki_pehchan_aur_tulna`, `sabse_badi_samasya_aur_bar_bar_hone_wali_rukawat`, `rekhaon_ka_sukshma_nirikshan_achha_aur_bura`, `sanyukt_bhavishyafal_aur_umra_ganana`, `upay_aur_karm_sudhar`) with both `hindi` and `english` fields.

---

## CHAPTER 6 – Hastrekha & Samudrik Shastra Analysis Categories
1. **जीवन रेखा (Life Line):** Vitality, physical health, major life transitions, and age milestones.
2. **मस्तिष्क रेखा (Head Line):** Intellect, decision-making style, mental clarity, and career aptitude.
3. **हृदय रेखा (Heart Line):** Emotional nature, relationships, marriage harmony, and trust.
4. **भाग्य एवं सूर्य रेखा (Fate & Sun Lines):** Career stability, wealth flow, fame, and administrative success.
5. **पर्वत एवं विशेष चिह्न (Mounts & Special Signs):** Guru (Jupiter), Shani (Saturn), Surya (Sun), Budh (Mercury), Chandra (Moon), Shukra (Venus), Mangal (Mars), plus islands, forks, crosses, and Rahu cuts.
6. **वैदिक उपाय (Vedic Remedies):** Targeted mantra, daan, and anushthan recommendations.

---

## CHAPTER 7 – Database Schema (`users.db`)
* `memberships (phone PK, plan_name, expires_at, single_credits)`
* `scan_history (id PK, phone, user_name, topic, report_json, created_at)`
* `plans_config (plan_id PK, name, amount_inr, days, credits, description)`
* `system_settings (key PK, value)` — stores `free_scans_limit`, `coupons`, `whatsapp_support`, `maintenance_mode`, `banner_text`, and Acharya profile keys (`acharya_badge`, `acharya_name`, `acharya_subtitle`, `acharya_services`, `acharya_phone`).

---

## CHAPTER 8 – Security, Payments & Deployment Workflow
* **Admin Authentication:** Password checked via `req.password.strip() != ADMIN_PASSWORD` on all `/admin/*` routes.
* **Razorpay Security:** Server-side signature verification (`rzp_client.utility.verify_payment_signature`) before crediting plans.
* **Deployment Steps:**
  1. Commit updates to GitHub (`sarman1scii-max/VEDIC-PALM-SCANNER`).
  2. Trigger **Manual Deploy -> Deploy latest commit** on Render.
  3. Note: Free tier Render instances reset ephemeral `users.db` on redeploy; reconfigure live settings via Admin Panel after deployment.
