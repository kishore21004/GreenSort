"""
WasteLink v2.0 — Intelligent Separation AI
Streamlit Frontend | Dark Teal Theme | Camera + Upload | Animated Bins | Groq Chatbot
FIXED: Fast loading, no re-training triggers, optimised rendering
"""

import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image as keras_image
from PIL import Image
import numpy as np
import os, time, base64, io
import streamlit.components.v1 as components

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="WasteLink — Intelligent Separation AI",
    page_icon="♻️",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# GROQ — lazy import, only when needed
# ─────────────────────────────────────────────
GROQ_API_KEY = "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"
GROQ_MODEL   = "llama-3.3-70b-versatile"

@st.cache_resource(show_spinner=False)
def get_groq_client():
    try:
        from groq import Groq
        return Groq(api_key=GROQ_API_KEY)
    except Exception:
        return None

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Mono:wght@300;400;500&family=DM+Sans:wght@300;400;600&display=swap');

html,body,[class*="css"]{background-color:#060e0d;color:#d4f5ef;font-family:'DM Sans',sans-serif}
.stApp{
    background-color:#060e0d;
    background-image:
        radial-gradient(circle at 15% 15%,rgba(0,230,180,.06) 0%,transparent 55%),
        radial-gradient(circle at 85% 85%,rgba(0,180,140,.04) 0%,transparent 55%);
}
::-webkit-scrollbar{width:4px}
::-webkit-scrollbar-track{background:#0a1612}
::-webkit-scrollbar-thumb{background:#1a4a3a;border-radius:4px}

/* Header */
.main-header{text-align:center;padding:2rem 0 1rem;border-bottom:1px solid #0d2e24;margin-bottom:1.5rem;position:relative}
.main-header::after{content:'';position:absolute;bottom:-1px;left:50%;transform:translateX(-50%);width:120px;height:2px;background:linear-gradient(90deg,#00e6b4,#00a878)}
.main-title{font-family:'Bebas Neue',sans-serif;font-size:4.5rem;letter-spacing:.18em;background:linear-gradient(135deg,#00e6b4 0%,#00c896 50%,#00a878 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;line-height:1;margin:0}
.main-subtitle{font-family:'DM Mono',monospace;font-size:.72rem;color:#2a6a54;letter-spacing:.3em;margin-top:.4rem;text-transform:uppercase}

/* Camera */
[data-testid="stCameraInput"]{background:#091510!important;border:1px dashed #1a4a3a!important;border-radius:4px!important}
[data-testid="stCameraInput"]:hover{border-color:#00c896!important}
[data-testid="stCameraInput"] label{color:#2a6a54!important;font-family:'DM Mono',monospace!important;font-size:.75rem!important;letter-spacing:.1em}
[data-testid="stCameraInput"] button{background:linear-gradient(135deg,#00c896,#00a878)!important;color:#000!important;border:none!important;border-radius:3px!important;font-family:'Bebas Neue',sans-serif!important;font-size:1rem!important;letter-spacing:.15em!important}

/* Tabs */
[data-testid="stTabs"] [role="tablist"]{background:#091510;border-bottom:1px solid #0d2e24;gap:0}
[data-testid="stTabs"] [role="tab"]{font-family:'DM Mono',monospace!important;font-size:.7rem!important;letter-spacing:.2em!important;color:#1a4a3a!important;padding:.55rem 1.2rem!important;border-radius:0!important;border:none!important;background:transparent!important}
[data-testid="stTabs"] [role="tab"][aria-selected="true"]{color:#00e6b4!important;border-bottom:2px solid #00e6b4!important}

/* Button */
.stButton>button{background:linear-gradient(135deg,#00c896 0%,#00a878 100%)!important;color:#000!important;border:none!important;border-radius:3px!important;font-family:'Bebas Neue',sans-serif!important;font-size:1.1rem!important;letter-spacing:.2em!important;padding:.6rem 2rem!important;transition:all .2s ease!important;width:100%;box-shadow:0 4px 20px rgba(0,200,150,.2)!important}
.stButton>button:hover{background:linear-gradient(135deg,#00e6b4 0%,#00c896 100%)!important;transform:translateY(-1px);box-shadow:0 6px 24px rgba(0,230,180,.3)!important}

/* Result cards */
.result-card{background:#091510;border:1px solid #0d2e24;border-radius:4px;padding:1.8rem;margin:1.2rem 0;position:relative;overflow:hidden}
.result-card::before{content:'';position:absolute;top:0;left:0;height:3px;width:100%}
.bio-card::before{background:linear-gradient(90deg,#00e6b4,#00c896)}
.nonbio-card::before{background:linear-gradient(90deg,#ff4444,#cc2222)}
.result-label{font-family:'Bebas Neue',sans-serif;font-size:2.6rem;letter-spacing:.12em;margin:0;line-height:1}
.bio-label{color:#00e6b4}.nonbio-label{color:#ff6666}
.result-desc{font-family:'DM Mono',monospace;font-size:.7rem;color:#1a4a3a;letter-spacing:.18em;margin-top:.4rem;text-transform:uppercase}
.accuracy-wrapper{margin-top:1.2rem}
.accuracy-label{font-family:'DM Mono',monospace;font-size:.68rem;color:#1a4a3a;letter-spacing:.22em;text-transform:uppercase;margin-bottom:.4rem;display:flex;justify-content:space-between}
.accuracy-track{background:#0d2218;height:6px;border-radius:3px;width:100%;overflow:hidden}
.accuracy-fill{height:6px;border-radius:3px}
.bio-fill{background:linear-gradient(90deg,#00e6b4,#00c896)}
.nonbio-fill{background:linear-gradient(90deg,#ff4444,#cc2222)}
.accuracy-pct{font-family:'Bebas Neue',sans-serif;font-size:2rem;letter-spacing:.12em;margin-top:.5rem}
.bio-pct{color:#00e6b4}.nonbio-pct{color:#ff6666}

/* Chips */
.info-row{display:flex;gap:.5rem;margin-top:.8rem;flex-wrap:wrap}
.chip{background:#091510;border:1px solid #0d2e24;padding:.25rem .65rem;font-family:'DM Mono',monospace;font-size:.64rem;color:#2a6a54;letter-spacing:.1em;border-radius:2px}
.chip-active{background:rgba(0,200,150,.08);border:1px solid #00c896;padding:.25rem .65rem;font-family:'DM Mono',monospace;font-size:.64rem;color:#00c896;letter-spacing:.1em;border-radius:2px}

/* Instruction */
.cam-instruction{background:#091510;border:1px solid #0d2e24;border-left:3px solid #00c896;padding:.8rem 1.2rem;margin-bottom:.8rem;font-family:'DM Mono',monospace;font-size:.7rem;color:#2a6a54;letter-spacing:.08em;line-height:1.8;border-radius:0 4px 4px 0}

/* Reference */
.example-title{font-family:'DM Mono',monospace;font-size:.66rem;color:#2a6a54;letter-spacing:.22em;text-transform:uppercase;margin-bottom:.5rem}
.example-item{font-family:'DM Sans',sans-serif;font-size:.82rem;color:#1a4a3a;padding:.18rem 0}

/* Status */
.status-dot{display:inline-block;width:7px;height:7px;background:#00c896;border-radius:50%;box-shadow:0 0 8px rgba(0,200,150,.6);animation:pulse 2s infinite}
@keyframes pulse{0%,100%{box-shadow:0 0 8px rgba(0,200,150,.6)}50%{box-shadow:0 0 14px rgba(0,200,150,.9)}}

/* Sidebar */
section[data-testid="stSidebar"]{background:#060e0d!important;border-right:1px solid #0d2e24}
.chat-user-msg{background:rgba(0,200,150,.1);border:1px solid #0d3828;border-radius:8px 0 8px 8px;padding:.55rem .85rem;font-family:'DM Sans',sans-serif;font-size:.8rem;color:#d4f5ef;margin:.3rem 0 .3rem 12%;text-align:right}
.chat-ai-msg{background:#091510;border:1px solid #0d2e24;border-radius:0 8px 8px 8px;padding:.55rem .85rem;font-family:'DM Sans',sans-serif;font-size:.8rem;color:#a0d8cc;margin:.3rem 12% .3rem 0}
.chat-badge-user{font-family:'DM Mono',monospace;font-size:.56rem;color:#00c896;letter-spacing:.1em;text-align:right;margin-bottom:2px}
.chat-badge-ai{font-family:'DM Mono',monospace;font-size:.56rem;color:#2a6a54;letter-spacing:.1em;margin-bottom:2px}
section[data-testid="stSidebar"] .stTextInput input{background:#091510!important;border:1px solid #0d2e24!important;border-radius:3px!important;color:#d4f5ef!important;font-family:'DM Mono',monospace!important;font-size:.78rem!important}
section[data-testid="stSidebar"] .stTextInput input:focus{border-color:#00c896!important}
section[data-testid="stSidebar"] .stButton>button{font-size:.8rem!important;padding:.4rem .8rem!important}

hr{border:none;border-top:1px solid #0d2e24;margin:1.2rem 0}
[data-testid="stImage"] img{border:1px solid #0d2e24;border-radius:4px}
.footer{text-align:center;padding:1.5rem 0 .8rem;font-family:'DM Mono',monospace;font-size:.62rem;color:#0d2e24;letter-spacing:.18em;text-transform:uppercase;border-top:1px solid #0a1e18;margin-top:2rem}
#MainMenu,footer,header{visibility:hidden}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MODEL — cached, loads ONCE
# ─────────────────────────────────────────────
MODEL_PATH  = "biodeg_model.h5"
IMG_SIZE    = (224, 224)
CLASS_NAMES = ["bio_deg", "non_bio"]

@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    # Suppress TF logs during load
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    return tf.keras.models.load_model(MODEL_PATH)

# FIX: cache predictions so same image isn't re-predicted on every rerun
@st.cache_data(show_spinner=False)
def cached_predict(img_bytes: bytes):
    """Predict from raw image bytes — cached so reruns don't re-predict."""
    model = load_model()
    img   = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize(IMG_SIZE)
    arr   = keras_image.img_to_array(img) / 255.0
    arr   = np.expand_dims(arr, 0)
    preds = model.predict(arr, verbose=0)
    if preds.shape[-1] == 1:
        c = float(preds[0][0])
        if c >= 0.5:
            return CLASS_NAMES[1], c
        return CLASS_NAMES[0], 1.0 - c
    idx = int(np.argmax(preds[0]))
    return CLASS_NAMES[idx], float(preds[0][idx])

# ─────────────────────────────────────────────
# ANIMATED BIN COMPONENT
# ─────────────────────────────────────────────
def show_bin_animation(is_bio: bool, img: Image.Image):
    thumb = img.convert("RGB").resize((80, 80))
    buf   = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=80)
    uri    = f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"
    target = "green" if is_bio else "red"
    badge_cls  = "badge-green" if is_bio else "badge-red"
    badge_text = "🌿 BIODEGRADABLE → GREEN BIN" if is_bio else "⚠️ NON-BIODEGRADABLE → RED BIN"
    glow       = "rgba(0,230,180,1)" if is_bio else "rgba(255,80,80,1)"

    components.html(f"""<!DOCTYPE html>
<html><head><style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{background:#091510;overflow:hidden}}
.arena{{position:relative;width:100%;height:310px;background:#091510;border:1px solid #0d2e24;border-radius:10px;overflow:hidden}}
.arena-title{{position:absolute;top:10px;left:50%;transform:translateX(-50%);font-family:monospace;font-size:10px;color:#2a6a54;letter-spacing:.2em;text-transform:uppercase;white-space:nowrap}}
.result-badge{{position:absolute;top:30px;left:50%;transform:translateX(-50%);font-family:monospace;font-size:15px;letter-spacing:.12em;padding:4px 14px;border-radius:4px;white-space:nowrap}}
.badge-green{{color:#00e6b4;border:1px solid #00e6b4;background:rgba(0,230,180,.08)}}
.badge-red{{color:#ff6666;border:1px solid #ff4444;background:rgba(255,68,68,.08)}}
.bin-zone{{position:absolute;bottom:0;display:flex;flex-direction:column;align-items:center;gap:3px;padding-bottom:8px}}
.bin-zone.left{{left:20px}}.bin-zone.right{{right:20px}}
.bin-lbl{{font-family:monospace;font-size:13px;letter-spacing:.1em}}
.bin-sub{{font-family:monospace;font-size:7px;letter-spacing:.08em;opacity:.6}}
.bin-zone.left .bin-lbl{{color:#00e6b4}}.bin-zone.left .bin-sub{{color:#00a878}}
.bin-zone.right .bin-lbl{{color:#ff6666}}.bin-zone.right .bin-sub{{color:#cc3333}}
svg.active{{filter:drop-shadow(0 0 18px {glow})}}
@keyframes binShake{{0%,100%{{transform:translateX(0) rotate(0)}}20%{{transform:translateX(-5px) rotate(-3deg)}}40%{{transform:translateX(5px) rotate(3deg)}}60%{{transform:translateX(-3px) rotate(-2deg)}}80%{{transform:translateX(3px) rotate(2deg)}}}}
svg.shake{{animation:binShake .5s ease}}
#wimg{{position:absolute;width:78px;height:78px;object-fit:cover;border-radius:10px;border:2.5px solid rgba(255,255,255,.35);box-shadow:0 4px 20px rgba(0,0,0,.5);top:62px;left:calc(50% - 39px);z-index:20}}
@keyframes flyGreen{{0%{{top:62px;left:calc(50% - 39px);opacity:1;transform:scale(1) rotate(0)}}35%{{top:100px;left:calc(50% - 90px);opacity:1;transform:scale(.92) rotate(-10deg)}}65%{{top:170px;left:90px;opacity:.88;transform:scale(.75) rotate(-22deg)}}85%{{top:220px;left:42px;opacity:.6;transform:scale(.55) rotate(-32deg)}}100%{{top:255px;left:30px;opacity:0;transform:scale(.25) rotate(-40deg)}}}}
@keyframes flyRed{{0%{{top:62px;left:calc(50% - 39px);opacity:1;transform:scale(1) rotate(0)}}35%{{top:100px;left:calc(50% + 30px);opacity:1;transform:scale(.92) rotate(10deg)}}65%{{top:170px;left:calc(100% - 155px);opacity:.88;transform:scale(.75) rotate(22deg)}}85%{{top:220px;left:calc(100% - 118px);opacity:.6;transform:scale(.55) rotate(32deg)}}100%{{top:255px;left:calc(100% - 108px);opacity:0;transform:scale(.25) rotate(40deg)}}}}
#wimg.fly-green{{animation:flyGreen 1.5s cubic-bezier(.4,0,.8,1) forwards}}
#wimg.fly-red{{animation:flyRed 1.5s cubic-bezier(.4,0,.8,1) forwards}}
.particle{{position:absolute;width:8px;height:8px;border-radius:50%;opacity:0;pointer-events:none}}
@keyframes burst{{0%{{opacity:1;transform:scale(1) translate(0,0)}}100%{{opacity:0;transform:scale(0) translate(var(--tx),var(--ty))}}}}
</style></head><body>
<div class="arena" id="arena">
  <div class="arena-title">&#9851; DISPOSAL TARGET</div>
  <div class="result-badge {badge_cls}">{badge_text}</div>
  <img id="wimg" src="{uri}" alt="waste"/>
  <div class="bin-zone left">
    <svg id="svg-green" width="88" height="118" viewBox="0 0 88 118" xmlns="http://www.w3.org/2000/svg" style="transition:filter .3s">
      <rect x="33" y="2" width="22" height="9" rx="3" fill="#009966"/>
      <rect x="7" y="10" width="74" height="11" rx="5" fill="#00c896" opacity=".95"/>
      <path d="M13 21 L9 110 Q9 118 17 118 L71 118 Q79 118 79 110 L75 21Z" fill="#00a060" opacity=".88"/>
      <path d="M19 27 L16 106" stroke="rgba(255,255,255,.18)" stroke-width="5" stroke-linecap="round"/>
      <text x="44" y="78" text-anchor="middle" font-size="26" fill="rgba(255,255,255,.55)">&#9851;</text>
    </svg>
    <span class="bin-lbl">BIO</span><span class="bin-sub">BIODEGRADABLE</span>
  </div>
  <div class="bin-zone right">
    <svg id="svg-red" width="88" height="118" viewBox="0 0 88 118" xmlns="http://www.w3.org/2000/svg" style="transition:filter .3s">
      <rect x="33" y="2" width="22" height="9" rx="3" fill="#aa1111"/>
      <rect x="7" y="10" width="74" height="11" rx="5" fill="#ff4444" opacity=".95"/>
      <path d="M13 21 L9 110 Q9 118 17 118 L71 118 Q79 118 79 110 L75 21Z" fill="#cc2222" opacity=".88"/>
      <path d="M19 27 L16 106" stroke="rgba(255,255,255,.18)" stroke-width="5" stroke-linecap="round"/>
      <text x="44" y="78" text-anchor="middle" font-size="26" fill="rgba(255,255,255,.55)">&#9888;</text>
    </svg>
    <span class="bin-lbl">NON-BIO</span><span class="bin-sub">NON-BIODEGRADABLE</span>
  </div>
</div>
<script>
const target="{target}",wimg=document.getElementById('wimg'),
      svgG=document.getElementById('svg-green'),svgR=document.getElementById('svg-red'),
      arena=document.getElementById('arena');
(target==='green'?svgG:svgR).classList.add('active');
setTimeout(()=>wimg.classList.add(target==='green'?'fly-green':'fly-red'),500);
setTimeout(()=>{{
  const sv=target==='green'?svgG:svgR;
  sv.classList.add('shake');
  sv.addEventListener('animationend',()=>sv.classList.remove('shake'),{{once:true}});
  const zone=document.querySelector('.bin-zone.'+(target==='green'?'left':'right'));
  const color=target==='green'?'#00e6b4':'#ff4444';
  const zr=zone.getBoundingClientRect(),ar=arena.getBoundingClientRect();
  const cx=zr.left-ar.left+zr.width/2,cy=zr.top-ar.top+40;
  for(let i=0;i<14;i++){{
    const p=document.createElement('div');p.className='particle';p.style.background=color;
    p.style.left=cx+'px';p.style.top=cy+'px';
    const ang=(i/14)*360,dist=30+Math.random()*35;
    p.style.setProperty('--tx',Math.cos(ang*Math.PI/180)*dist+'px');
    p.style.setProperty('--ty',Math.sin(ang*Math.PI/180)*dist+'px');
    p.style.animation=`burst 0.65s ease ${{i*0.035}}s forwards`;
    arena.appendChild(p);
  }}
}},2000);
</script></body></html>""", height=320, scrolling=False)

# ─────────────────────────────────────────────
# RESULT CARD
# ─────────────────────────────────────────────
def show_result(label, confidence, img: Image.Image):
    is_bio    = label == "bio_deg"
    pct       = round(confidence * 100, 1)
    display   = "BIODEGRADABLE" if is_bio else "NON-BIODEGRADABLE"
    desc      = "Organic · Breaks down naturally" if is_bio else "Synthetic · Persists in environment"
    icon      = "🌿" if is_bio else "⚠️"
    card_cls  = "bio-card"   if is_bio else "nonbio-card"
    label_cls = "bio-label"  if is_bio else "nonbio-label"
    fill_cls  = "bio-fill"   if is_bio else "nonbio-fill"
    pct_cls   = "bio-pct"    if is_bio else "nonbio-pct"

    st.markdown(f"""
    <div class="result-card {card_cls}">
      <p class="result-label {label_cls}">{icon} {display}</p>
      <p class="result-desc">{desc}</p>
      <div class="accuracy-wrapper">
        <div class="accuracy-label"><span>CONFIDENCE</span><span>{pct}%</span></div>
        <div class="accuracy-track">
          <div class="accuracy-fill {fill_cls}" style="width:{pct}%"></div>
        </div>
        <p class="accuracy-pct {pct_cls}">{pct}<span style="font-size:.9rem;color:#1a4a3a">%</span></p>
      </div>
    </div>""", unsafe_allow_html=True)

    with st.expander("▸  DETAILED SCORES"):
        bio_s    = round(confidence*100, 2) if is_bio else round((1-confidence)*100, 2)
        nonbio_s = round((1-confidence)*100, 2) if is_bio else round(confidence*100, 2)
        st.markdown(f"""
        <table style="width:100%;font-family:'DM Mono',monospace;font-size:.7rem;color:#2a6a54;border-collapse:collapse">
          <tr style="border-bottom:1px solid #0d2e24"><td style="padding:.45rem 0">CLASS</td><td style="padding:.45rem 0;text-align:right">SCORE</td></tr>
          <tr style="border-bottom:1px solid #091510"><td style="padding:.45rem 0;color:#00e6b4">♻ Biodegradable</td><td style="text-align:right;color:#00e6b4">{bio_s}%</td></tr>
          <tr><td style="padding:.45rem 0;color:#ff6666">⚠ Non-Biodegradable</td><td style="text-align:right;color:#ff6666">{nonbio_s}%</td></tr>
        </table>""", unsafe_allow_html=True)

    show_bin_animation(is_bio, img)

# ─────────────────────────────────────────────
# GROQ CHATBOT
# ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are Disposer, a concise AI expert in waste management and recycling.
Help users understand waste types, disposal, recycling, composting, and sustainability.
Keep answers under 150 words. Be friendly, practical, and eco-focused."""

def ask_waste_ai(question: str, history: list) -> str:
    client = get_groq_client()
    if client is None:
        return "⚠️ Groq not available. Install: pip install groq"
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    msgs += history[-6:]
    msgs.append({"role": "user", "content": question})
    try:
        resp = client.chat.completions.create(
            model=GROQ_MODEL, messages=msgs, max_tokens=300, temperature=0.7
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"⚠️ Error: {e}"

# ─────────────────────────────────────────────
# SESSION STATE INIT
# ─────────────────────────────────────────────
for k, v in [("chat_history", []), ("display_history", []),
             ("cam_result", None), ("upload_result", None)]:
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────
# SIDEBAR — DISPOSER CHATBOT
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1rem 0 .5rem">
      <div style="font-size:2rem">🗑️</div>
      <div style="font-family:'Bebas Neue',sans-serif;font-size:1.6rem;letter-spacing:.15em;color:#00c896">DISPOSER</div>
      <div style="font-family:'DM Mono',monospace;font-size:.54rem;color:#2a6a54;letter-spacing:.1em">WASTE AI ASSISTANT · WASTELINK</div>
    </div>
    <hr style="border:none;border-top:1px solid #0d2e24;margin:.4rem 0">
    """, unsafe_allow_html=True)

    # Quick question buttons
    st.markdown('<div style="font-family:DM Mono,monospace;font-size:.58rem;color:#2a6a54;letter-spacing:.1em;margin-bottom:.3rem">QUICK QUESTIONS</div>', unsafe_allow_html=True)
    qcols = st.columns(2)
    for i, q in enumerate(["Waste types?", "Recycle plastic?", "What is e-waste?", "Composting tips?"]):
        with qcols[i % 2]:
            if st.button(q, key=f"qbtn_{i}"):
                st.session_state["_pending_q"] = q

    st.markdown('<hr style="border:none;border-top:1px solid #0d2e24;margin:.4rem 0">', unsafe_allow_html=True)

    # Chat display
    if not st.session_state.display_history:
        st.markdown("""
        <div style="text-align:center;padding:.8rem .5rem;opacity:.5">
          <div style="font-family:DM Mono,monospace;font-size:.62rem;color:#2a6a54;letter-spacing:.08em;line-height:2">
            Hi! Ask me anything<br>about waste management!
          </div>
        </div>""", unsafe_allow_html=True)
    else:
        for role, msg in st.session_state.display_history[-16:]:
            if role == "user":
                st.markdown(f'<div class="chat-badge-user">YOU</div><div class="chat-user-msg">{msg}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-badge-ai">🗑️ DISPOSER</div><div class="chat-ai-msg">{msg}</div>', unsafe_allow_html=True)

    st.markdown('<hr style="border:none;border-top:1px solid #0d2e24;margin:.4rem 0">', unsafe_allow_html=True)

    user_input = st.text_input("ASK DISPOSER", placeholder="Ask about waste, recycling…", key="chat_input")
    send_btn   = st.button("➤  SEND", key="send_btn")
    pending_q  = st.session_state.pop("_pending_q", None)

    question = None
    if send_btn and user_input.strip():
        question = user_input.strip()
    elif pending_q:
        question = pending_q

    if question:
        with st.spinner("Thinking…"):
            answer = ask_waste_ai(question, st.session_state.chat_history)
        st.session_state.display_history.append(("user", question))
        st.session_state.display_history.append(("ai", answer))
        st.session_state.chat_history.append({"role": "user", "content": question})
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()

    if st.session_state.display_history:
        if st.button("🗑 Clear Chat", key="clear_btn"):
            st.session_state.display_history.clear()
            st.session_state.chat_history.clear()
            st.rerun()

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <p class="main-title">WASTELINK</p>
  <p class="main-subtitle">Intelligent Separation AI · Biodegradability Classification</p>
</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MODEL STATUS
# ─────────────────────────────────────────────
model = load_model()
if model is None:
    st.markdown("""
    <div class="result-card nonbio-card">
      <p class="result-label nonbio-label" style="font-size:1.4rem">⚠ MODEL NOT FOUND</p>
      <p class="result-desc">biodeg_model.h5 not found — run train_model.py first</p>
    </div>""", unsafe_allow_html=True)
    st.stop()
else:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:.6rem;margin-bottom:1.2rem">
      <div class="status-dot"></div>
      <span style="font-family:'DM Mono',monospace;font-size:.66rem;color:#2a6a54;letter-spacing:.18em">
        MODEL LOADED · READY TO SCAN
      </span>
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab_cam, tab_upload = st.tabs(["📷  CAMERA SCAN", "🗂  UPLOAD IMAGE"])

# ══════════════════════════════════════════════
# CAMERA TAB
# ══════════════════════════════════════════════
with tab_cam:
    st.markdown("""
    <div class="cam-instruction">
      01 · Allow camera access when prompted<br>
      02 · Point camera at the object<br>
      03 · Press capture button to take photo<br>
      04 · Click RUN SCAN to classify
    </div>
    <div class="info-row">
      <span class="chip-active">LIVE CAMERA</span>
      <span class="chip">224×224 INPUT</span>
      <span class="chip">MOBILENETV2</span>
      <span class="chip">WASTELINK v2.0</span>
    </div><br>""", unsafe_allow_html=True)

    cam_photo = st.camera_input("POINT CAMERA AT OBJECT & CAPTURE")

    if cam_photo:
        img_bytes = cam_photo.getvalue()
        img       = Image.open(io.BytesIO(img_bytes))
        c1, c2    = st.columns(2)
        with c1:
            st.image(img, caption="Captured", use_container_width=True)
        with c2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("⚡ RUN SCAN", key="cam_scan"):
                with st.spinner("Analysing …"):
                    lbl, conf = cached_predict(img_bytes)
                st.session_state.cam_result = (lbl, conf, img_bytes)

        # Show result below (persists without rerun)
        if st.session_state.cam_result:
            lbl, conf, ib = st.session_state.cam_result
            show_result(lbl, conf, Image.open(io.BytesIO(ib)))

# ══════════════════════════════════════════════
# UPLOAD TAB
# ══════════════════════════════════════════════
with tab_upload:
    st.markdown("""
    <div class="cam-instruction">
      Upload an image from your device as an alternative to camera scanning.
    </div>
    <div class="info-row">
      <span class="chip">JPG · PNG · WEBP · BMP</span>
      <span class="chip">224×224 INPUT</span>
      <span class="chip">MOBILENETV2</span>
    </div>""", unsafe_allow_html=True)

    uploaded = st.file_uploader("DROP AN IMAGE TO SCAN", type=["jpg","jpeg","png","webp","bmp"])

    if uploaded:
        img_bytes = uploaded.getvalue()
        img       = Image.open(io.BytesIO(img_bytes))
        c1, c2    = st.columns(2)
        with c1:
            st.image(img, use_container_width=True)
            st.markdown(f'<p style="font-family:DM Mono,monospace;font-size:.62rem;color:#1a4a3a;letter-spacing:.12em;margin-top:.3rem">{uploaded.name} · {img.size[0]}×{img.size[1]}px</p>', unsafe_allow_html=True)
        with c2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("⚡ RUN SCAN", key="upload_scan"):
                with st.spinner("Analysing …"):
                    lbl, conf = cached_predict(img_bytes)
                st.session_state.upload_result = (lbl, conf, img_bytes)

        if st.session_state.upload_result:
            lbl, conf, ib = st.session_state.upload_result
            show_result(lbl, conf, Image.open(io.BytesIO(ib)))

# ─────────────────────────────────────────────
# REFERENCE
# ─────────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
ca, cb = st.columns(2)
with ca:
    st.markdown("""
    <p class="example-title">✦ Biodegradable → 🟢 Green Bin</p>
    <p class="example-item">🍌 Banana / Fruit Scraps</p>
    <p class="example-item">🍃 Leaves & Garden Waste</p>
    <p class="example-item">🍎 Organic Food Waste</p>
    <p class="example-item">📦 Cardboard & Paper</p>
    <p class="example-item">🪵 Wood & Natural Fibre</p>""", unsafe_allow_html=True)
with cb:
    st.markdown("""
    <p class="example-title">✦ Non-Biodegradable → 🔴 Red Bin</p>
    <p class="example-item">🧴 Plastic Bottles & Bags</p>
    <p class="example-item">🥤 Styrofoam / Thermocol</p>
    <p class="example-item">🔋 Batteries & E-Waste</p>
    <p class="example-item">🥫 Tin Cans & Aluminium</p>
    <p class="example-item">💻 Electronic Devices</p>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div class="footer">
  WASTELINK v2.0 · MOBILENETV2 · GROQ llama-3.3-70b · 🟢 GREEN BIN · 🔴 RED BIN
</div>""", unsafe_allow_html=True)
