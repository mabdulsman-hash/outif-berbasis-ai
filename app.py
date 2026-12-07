"""Ruang Pas AI - rekomendasi outfit + virtual try-on lewat kamera (Streamlit)."""
import functools
import os
import re
import threading

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import av
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

BASE = os.path.dirname(os.path.abspath(__file__))
RTC = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
KATEGORI = [("atasan", "Atasan"), ("bawahan", "Bawahan"), ("outer", "Outer")]

# Warna yang cocok dipadukan (urutan = prioritas)
HARMONY = {
    "hitam": ["putih", "abu", "krem", "merah", "biru"],
    "putih": ["hitam", "biru", "krem", "coklat", "hijau", "abu"],
    "abu": ["hitam", "putih", "biru", "merah"],
    "merah": ["hitam", "putih", "biru", "abu", "krem"],
    "biru": ["putih", "krem", "abu", "coklat", "hitam"],
    "hijau": ["krem", "putih", "coklat", "hitam"],
    "kuning": ["biru", "hitam", "putih", "abu"],
    "coklat": ["krem", "putih", "biru", "hijau"],
    "krem": ["coklat", "putih", "biru", "hijau", "hitam"],
    "ungu": ["putih", "abu", "hitam", "krem"],
    "pink": ["putih", "abu", "biru", "hitam"],
    "oranye": ["biru", "putih", "hitam", "krem"],
}
DARK_COLORS = {"hitam", "biru", "hijau", "coklat", "abu"}


# ----------------------------------------------------------------- katalog
@st.cache_data
def load_catalog():
    return pd.read_csv(os.path.join(BASE, "catalog.csv"))


def filter_gender(df, gender):
    if gender == "Semua":
        return df
    return df[df.untuk.isin([gender.lower(), "unisex"])]


def body_category(tinggi, berat):
    bmi = berat / ((tinggi / 100) ** 2)
    if bmi < 18.5:
        return "kurus", bmi
    if bmi < 25:
        return "normal", bmi
    return "berisi", bmi


def recommend(df, detected, kategori, acara, gender, bodycat, n=2):
    pool = filter_gender(df, gender)
    pool = pool[pool.kategori == kategori].copy()

    def score(r):
        s = 0.0
        if detected and r.warna in HARMONY.get(detected, []):
            s += 2 - 0.1 * HARMONY[detected].index(r.warna)
        if acara != "Semua" and acara in r.acara.split("|"):
            s += 1.5
        if bodycat == "kurus" and r.potongan in ("regular", "loose"):
            s += 0.6
        elif bodycat == "normal" and r.potongan in ("slim", "regular"):
            s += 0.4
        elif bodycat == "berisi":
            if r.potongan in ("regular", "loose"):
                s += 0.6
            if r.warna in DARK_COLORS:
                s += 0.4
        return s

    pool["skor"] = pool.apply(score, axis=1)
    return pool.sort_values("skor", ascending=False).head(n)


# ----------------------------------------------------------------- gambar pakaian
def _bgr(hexc):
    return (int(hexc[5:7], 16), int(hexc[3:5], 16), int(hexc[1:3], 16))


def _placeholder(kategori, hexc):
    """Dipakai kalau foto pakaian asli belum ditaruh di assets/clothes/."""
    img = np.zeros((400, 400, 4), np.uint8)
    if kategori == "bawahan":
        pts = [[90, 10], [310, 10], [335, 390], [215, 390], [200, 130], [185, 390], [65, 390]]
    else:
        pts = [[120, 20], [170, 20], [200, 50], [230, 20], [280, 20], [390, 110], [340, 170],
               [300, 140], [300, 390], [100, 390], [100, 140], [60, 170], [10, 110]]
    pts = np.array(pts, np.int32)
    col = _bgr(hexc)
    cv2.fillPoly(img, [pts], (*col, 255))
    dark = tuple(int(c * 0.65) for c in col)
    cv2.polylines(img, [pts], True, (*dark, 255), 4)
    if kategori == "outer":
        cv2.line(img, (200, 50), (200, 390), (*dark, 255), 4)
    return img


def _crop_alpha(img):
    ys, xs = np.where(img[:, :, 3] > 10)
    if len(xs) == 0:
        return img
    return img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]


@functools.lru_cache(maxsize=64)
def get_garment(file, kategori, hexc):
    path = os.path.join(BASE, file)
    if os.path.exists(path):
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is not None:
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
            elif img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
                img[(img[:, :, :3] > 238).all(axis=2), 3] = 0  # buang latar putih
            m = max(img.shape[:2])
            if m > 700:
                s = 700 / m
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            return _crop_alpha(img)
    return _placeholder(kategori, hexc)


def thumb(row):
    g = get_garment(row["file"], row["kategori"], row["hex"])
    return cv2.cvtColor(g, cv2.COLOR_BGRA2RGBA)


# ----------------------------------------------------------------- visi komputer
def color_name(bgr):
    h, s, v = [int(x) for x in cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0]]
    if v < 55:
        return "hitam"
    if s < 35:
        return "putih" if v > 195 else "abu"
    if s < 80 and 10 <= h <= 30 and v > 150:
        return "krem"
    if h < 8 or h >= 165:
        return "pink" if (v > 170 and s < 130) else "merah"
    if h < 20:
        return "coklat" if v < 150 else "oranye"
    if h < 35:
        return "kuning" if v >= 150 else "coklat"
    if h < 85:
        return "hijau"
    if h < 130:
        return "biru"
    return "ungu"


def overlay(frame, g, x, y, w, h):
    x, y, w, h = int(x), int(y), int(w), int(h)
    if w < 8 or h < 8:
        return
    g = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    gs = g[y0 - y: y1 - y, x0 - x: x1 - x]
    a = gs[:, :, 3:4].astype(np.float32) / 255
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (gs[:, :, :3] * a + roi * (1 - a)).astype(np.uint8)


def render(img, pose, sel):
    """Deteksi pose, ambil warna baju asli, lalu tempel pakaian terpilih. Return (gambar, warna)."""
    H, W = img.shape[:2]
    res = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.pose_landmarks:
        return img, None
    lm = res.pose_landmarks.landmark

    def P(i):
        return lm[i].x * W, lm[i].y * H, lm[i].visibility

    ls, rs, lh, rh = P(11), P(12), P(23), P(24)
    if min(ls[2], rs[2], lh[2], rh[2]) < 0.5:
        return img, None

    sh_y = (ls[1] + rs[1]) / 2
    hip_y = (lh[1] + rh[1]) / 2
    cx = (ls[0] + rs[0]) / 2
    sh_w = abs(ls[0] - rs[0])
    hip_w = abs(lh[0] - rh[0])
    torso_h = hip_y - sh_y
    if torso_h < 20 or sh_w < 20:
        return img, None

    # warna baju yang sedang dipakai (sebelum ditimpa)
    x0, x1 = int(cx - sh_w * 0.25), int(cx + sh_w * 0.25)
    y0, y1 = int(sh_y + torso_h * 0.25), int(hip_y - torso_h * 0.15)
    color = None
    patch = img[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
    if patch.size:
        color = color_name(np.median(patch.reshape(-1, 3), axis=0).astype(np.uint8))

    out = img.copy()
    row = sel.get("bawahan") if sel else None
    if row:
        la, ra = P(27), P(28)
        ank_y = (la[1] + ra[1]) / 2 if min(la[2], ra[2]) > 0.4 else hip_y + torso_h * 1.7
        by = hip_y - torso_h * 0.06
        overlay(out, get_garment(row["file"], row["kategori"], row["hex"]),
                cx - hip_w * 1.05, by, hip_w * 2.1, ank_y - by)
    row = sel.get("atasan") if sel else None
    if row:
        overlay(out, get_garment(row["file"], row["kategori"], row["hex"]),
                cx - sh_w * 0.95, sh_y - torso_h * 0.15, sh_w * 1.9, torso_h * 1.4)
    row = sel.get("outer") if sel else None
    if row:
        overlay(out, get_garment(row["file"], row["kategori"], row["hex"]),
                cx - sh_w * 1.08, sh_y - torso_h * 0.2, sh_w * 2.16, torso_h * 1.55)
    return out, color


_POSE = None
_POSE_LOCK = threading.Lock()
_RUN_LOCK = threading.Lock()


def shared_pose():
    """Satu model pose dipakai ulang agar tidak membuat graph MediaPipe berulang-ulang."""
    global _POSE
    with _POSE_LOCK:
        if _POSE is None:
            _POSE = mp.solutions.pose.Pose(
                model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        return _POSE


class Processor(VideoProcessorBase):
    def __init__(self):
        self.sel = {}
        self.detected = None

    def recv(self, frame):
        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)  # cermin
        out = img
        try:
            with _RUN_LOCK:
                out, color = render(img, shared_pose(), self.sel)
            if color:
                self.detected = color
        except Exception:
            out = img
        return av.VideoFrame.from_ndarray(out, format="bgr24")


@st.cache_resource
def static_pose():
    return mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1)


# ----------------------------------------------------------------- state
def init_state():
    st.session_state.setdefault("sel", {"atasan": None, "bawahan": None, "outer": None})
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_detected", None)


def set_sel(kat, item_id):
    st.session_state.sel[kat] = item_id


def sel_rows(df):
    out = {}
    for k, v in st.session_state.sel.items():
        out[k] = df[df.id == v].iloc[0].to_dict() if v else None
    return out


# ----------------------------------------------------------------- panel rekomendasi
def show_recs(df, detected, acara, gender, bodycat, prefix):
    if detected:
        st.markdown(f"Warna yang sedang kamu pakai: **{detected}**")
    else:
        st.caption("Berdiri agar bahu sampai pinggul terlihat jelas di kamera.")
    titles = {"bawahan": "Bawahan yang cocok", "outer": "Outer yang cocok", "atasan": "Atasan alternatif"}
    for kat in ("bawahan", "outer", "atasan"):
        st.markdown(f"**{titles[kat]}**")
        for _, r in recommend(df, detected, kat, acara, gender, bodycat).iterrows():
            a, b, c = st.columns([1, 3, 2])
            a.image(thumb(r), width=56)
            b.write(r.nama)
            b.caption(f"Gaya {r.gaya.replace('|', ', ')}. Acara {r.acara.replace('|', ', ')}.")
            c.button("Coba pakai", key=f"{prefix}_{kat}_{r.id}", on_click=set_sel, args=(kat, r.id))


@st.fragment(run_every=2)
def live_panel(ctx, df, acara, gender, bodycat):
    if not ctx.state.playing:
        st.info("Klik Start di kamera, lalu izinkan akses kamera. Rekomendasi muncul di sini secara langsung.")
        return
    proc = ctx.video_processor
    detected = None
    if proc:
        proc.sel = sel_rows(df)
        detected = proc.detected
        st.session_state.last_detected = detected
    show_recs(df, detected, acara, gender, bodycat, "live")


# ----------------------------------------------------------------- AI chat
def get_key():
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        return os.getenv("ANTHROPIC_API_KEY")


def catalog_text(df, gender):
    d = filter_gender(df, gender)
    return "\n".join(
        f"{r.id} | {r.nama} | {r.kategori} | warna {r.warna} | gaya {r.gaya} | acara {r.acara} | potongan {r.potongan}"
        for r in d.itertuples())


def apply_pilih(text, df):
    m = re.search(r"PILIH:\s*([\w\-]+)\s*,\s*([\w\-]+)\s*,\s*([\w\-]+)", text)
    clean = re.sub(r"\n?PILIH:.*", "", text).strip()
    if m:
        for kat, val in zip(("atasan", "bawahan", "outer"), m.groups()):
            ok = val != "-" and not df[(df.id == val) & (df.kategori == kat)].empty
            st.session_state.sel[kat] = val if ok else None
    return clean


def ai_reply(df, history, detected, acara, gender, tinggi, berat, bodycat):
    key = get_key()
    if key:
        try:
            import anthropic

            system = (
                "Kamu stylist fashion AI yang ramah. Jawab dalam bahasa Indonesia, singkat (maksimal 5 kalimat), "
                "konkret, dan sebutkan alasannya (warna, potongan, acara, bentuk tubuh). Hanya rekomendasikan item dari katalog.\n"
                f"Profil: gender {gender}, tinggi {tinggi} cm, berat {berat} kg (kategori {bodycat}). Acara: {acara}.\n"
                f"Warna baju yang sedang dipakai di kamera: {detected or 'belum terdeteksi'}.\n"
                f"Katalog:\n{catalog_text(df, gender)}\n"
                "Di baris TERAKHIR tulis persis: PILIH: id_atasan, id_bawahan, id_outer "
                "(pakai '-' bila tidak dipakai; hanya id dari katalog) supaya outfit langsung dipasang di kamera."
            )
            client = anthropic.Anthropic(api_key=key)
            resp = client.messages.create(
                model="claude-sonnet-5-5", max_tokens=600, system=system,
                messages=[{"role": m["role"], "content": m["content"]} for m in history])
            return apply_pilih(resp.content[0].text, df)
        except Exception as e:  # jatuh ke mode aturan bila API gagal
            st.warning(f"AI online gagal ({type(e).__name__}); memakai rekomendasi berbasis aturan.")
    # mode aturan (tanpa API key)
    picks = {}
    for kat in ("atasan", "bawahan", "outer"):
        r = recommend(df, detected if kat != "atasan" else None, kat, acara, gender, bodycat, n=1)
        picks[kat] = r.iloc[0] if len(r) else None
    for kat, r in picks.items():
        st.session_state.sel[kat] = r.id if r is not None else None
    names = ", ".join(r.nama for r in picks.values() if r is not None)
    base = f"Untuk acara {acara} dan tubuh {bodycat}, aku pilihkan: {names}."
    if detected:
        base += f" Warna kamu sekarang {detected}, jadi pilihan ini dibuat serasi dengan itu."
    return base + " Outfit sudah dipasang di kamera. Tambahkan ANTHROPIC_API_KEY untuk percakapan AI penuh."


# ----------------------------------------------------------------- UI
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;700&family=Karla:wght@400;600&display=swap');
html, body, [class*="css"] { font-family: 'Karla', sans-serif; }
h1, h2, h3 { font-family: 'Sora', sans-serif; letter-spacing: -0.02em; }
.block-container { padding-top: 2rem; max-width: 1200px; }
.hero { padding: 1.4rem 1.6rem; border-radius: 22px; margin-bottom: 1.2rem;
  background: radial-gradient(120% 140% at 0% 0%, #2a2f55 0%, #1c1f28 55%, #15171d 100%);
  border: 1px solid rgba(139,157,255,.25); }
.hero h1 { margin: 0 0 .3rem 0; font-size: 2.2rem; }
.hero p { margin: 0; color: #b9bfd6; font-size: 1.05rem; }
button[kind="secondary"], .stButton > button { border-radius: 12px; }
[data-testid="stSidebar"] { border-right: 1px solid rgba(255,255,255,.06); }
video { border-radius: 18px; }
</style>
"""


def main():
    st.set_page_config(page_title="Ruang Pas AI", page_icon="🧥", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    df = load_catalog()

    st.markdown(
        '<div class="hero"><h1>Ruang Pas AI</h1>'
        "<p>Buka kamera, lihat pakaian langsung menempel di badanmu, dan tanya stylist AI kapan saja.</p></div>",
        unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### Profil kamu")
        gender = st.radio("Untuk", ["Semua", "Pria", "Wanita"], horizontal=True)
        tinggi = st.number_input("Tinggi (cm)", 120, 220, 165)
        berat = st.number_input("Berat (kg)", 30, 200, 60)
        acara = st.selectbox("Acara", ["Semua", "kampus", "kerja", "formal", "nongkrong", "santai"])
        bodycat, bmi = body_category(tinggi, berat)
        st.caption(f"Perkiraan kategori tubuh: {bodycat} (BMI {bmi:.1f}). Dipakai untuk memilih potongan pakaian.")
        st.markdown("### Pakaian yang dicoba")
        pool = filter_gender(df, gender)
        names = dict(zip(df.id, df.nama))
        for kat, label in KATEGORI:
            opts = ["-"] + list(pool[pool.kategori == kat].id)
            cur = st.session_state.sel[kat]
            idx = opts.index(cur) if cur in opts else 0
            val = st.selectbox(label, opts, index=idx, format_func=lambda x: "Tanpa" if x == "-" else names[x])
            st.session_state.sel[kat] = None if val == "-" else val
        if st.button("Lepas semua"):
            st.session_state.sel = {"atasan": None, "bawahan": None, "outer": None}
            st.rerun()

    tab_live, tab_foto, tab_chat, tab_katalog = st.tabs(["Kamera live", "Foto", "Chat stylist", "Katalog"])

    ctx = None
    with tab_live:
        st.caption("Eksperimental: di Streamlit Cloud gratis kamera live sering gagal. Kalau macet, pakai tab Foto.")
        if st.toggle("Aktifkan kamera live"):
            c1, c2 = st.columns([3, 2], gap="large")
            with c1:
                ctx = webrtc_streamer(
                    key="outfit-live", video_processor_factory=Processor, rtc_configuration=RTC,
                    media_stream_constraints={"video": {"width": {"ideal": 480}, "height": {"ideal": 360}}, "audio": False},
                    async_processing=True)
                if ctx.video_processor:
                    ctx.video_processor.sel = sel_rows(df)
            with c2:
                live_panel(ctx, df, acara, gender, bodycat)

    with tab_foto:
        st.caption("Kamera bermasalah? Unggah saja foto dirimu berdiri tegak, bahu sampai kaki terlihat.")
        mode = st.radio("Sumber foto", ["Unggah foto", "Kamera"], horizontal=True)
        if mode == "Kamera":
            shot = st.camera_input("Ambil foto", label_visibility="collapsed")
        else:
            shot = st.file_uploader("Pilih foto", type=["jpg", "jpeg", "png"])
        if shot:
            img = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                st.error("Foto tidak bisa dibaca. Coba file JPG atau PNG lain.")
                st.stop()
            m = max(img.shape[:2])
            if m > 960:
                img = cv2.resize(img, None, fx=960 / m, fy=960 / m, interpolation=cv2.INTER_AREA)
            out, color = render(img, static_pose(), sel_rows(df))
            if color:
                st.session_state.last_detected = color
            a, b = st.columns([3, 2], gap="large")
            a.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)
            with b:
                show_recs(df, color, acara, gender, bodycat, "foto")

    with tab_chat:
        detected = st.session_state.last_detected
        if ctx is not None and ctx.video_processor and ctx.video_processor.detected:
            detected = ctx.video_processor.detected
        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.write(m["content"])
        chosen = [r for r in sel_rows(df).values() if r]
        if chosen:
            st.caption("Outfit yang sedang dipasang")
            cols = st.columns(max(len(chosen), 3))
            for col, r in zip(cols, chosen):
                col.image(thumb(r), width=90, caption=r["nama"])
        q = st.chat_input("Contoh: aku mau ke kondangan siang, tinggi 170, suka warna gelap")
        if q:
            st.session_state.messages.append({"role": "user", "content": q})
            reply = ai_reply(df, st.session_state.messages, detected, acara, gender, tinggi, berat, bodycat)
            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.rerun()

    with tab_katalog:
        st.caption("Ganti foto di folder assets/clothes/ dengan foto pakaian asli (PNG tanpa latar) agar tampil realistis.")
        cols = st.columns(4)
        for i, r in enumerate(filter_gender(df, gender).to_dict("records")):
            with cols[i % 4]:
                st.image(thumb(r), width=140)
                st.write(r["nama"])
                st.button("Coba pakai", key=f"kat_{r['id']}", on_click=set_sel, args=(r["kategori"], r["id"]))


main()
