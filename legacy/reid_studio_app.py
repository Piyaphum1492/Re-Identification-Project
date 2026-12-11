"""Person detection and appearance based re-identification for video files."""
from __future__ import annotations

import csv
import io
import sqlite3
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from scipy.optimize import linear_sum_assignment
from torchreid.utils import FeatureExtractor
from ultralytics import YOLO

st.set_page_config(page_title="Re-ID Studio | Computer Vision", page_icon="◉", layout="wide", initial_sidebar_state="expanded")

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "reid_gallery.sqlite3"


def database():
    db = sqlite3.connect(DB_PATH)
    db.execute("CREATE TABLE IF NOT EXISTS identities (id INTEGER PRIMARY KEY AUTOINCREMENT, embedding BLOB NOT NULL, seen INTEGER NOT NULL DEFAULT 0)")
    db.commit()
    return db


def load_gallery(db):
    rows = db.execute("SELECT id, embedding FROM identities ORDER BY id").fetchall()
    return {int(person_id): [np.frombuffer(blob, dtype=np.float32).copy()] for person_id, blob in rows}


def save_feature(db, person_id, feature, gallery):
    feature = feature.astype(np.float32)
    if person_id not in gallery:
        db.execute("INSERT INTO identities(id,embedding,seen) VALUES(?,?,1)", (person_id, feature.tobytes()))
        gallery[person_id] = [feature]
    else:
        gallery[person_id].append(feature)
        # Keep a compact rolling set of representative views.
        gallery[person_id] = gallery[person_id][-20:]
        mean = np.mean(gallery[person_id], axis=0)
        mean /= max(np.linalg.norm(mean), 1e-12)
        db.execute("UPDATE identities SET embedding=?, seen=seen+1 WHERE id=?", (mean.astype(np.float32).tobytes(), person_id))
    db.commit()


def sim_to_gallery(feature, features):
    return max(float(np.dot(feature, item) / max(np.linalg.norm(item), 1e-12)) for item in features)


@st.cache_resource(show_spinner=False)
def load_models(device):
    return YOLO("yolo11n.pt"), FeatureExtractor(model_name="osnet_x1_0", device=device)


def process(video_path, output_path, threshold, min_conf, frame_step, progress):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector, extractor = load_models(device)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("เปิดไฟล์วิดีโอไม่สำเร็จ")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    db = database()
    gallery = load_gallery(db)
    next_id = max(gallery, default=0) + 1
    tracks = {}  # ID -> last bbox and frame
    records = []
    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % frame_step:
                writer.write(frame)
                frame_index += 1
                continue
            pred = detector.predict(frame, classes=[0], conf=min_conf, verbose=False)[0]
            boxes = pred.boxes.xyxy.cpu().numpy() if pred.boxes is not None else np.empty((0, 4))
            confs = pred.boxes.conf.cpu().numpy() if pred.boxes is not None else np.empty((0,))
            crops = []
            valid_boxes, valid_confs = [], []
            for box, conf in zip(boxes, confs):
                x1, y1, x2, y2 = np.clip(box.astype(int), [0, 0, 0, 0], [width-1, height-1, width-1, height-1])
                if x2 - x1 < 12 or y2 - y1 < 24:
                    continue
                crops.append(frame[y1:y2, x1:x2])
                valid_boxes.append([x1, y1, x2, y2])
                valid_confs.append(float(conf))
            features = []
            if crops:
                feats = extractor(crops).cpu().numpy().astype(np.float32)
                for feature in feats:
                    feature /= max(np.linalg.norm(feature), 1e-12)
                    features.append(feature)

            # Match visible tracks first, using appearance and spatial continuity.
            active = [pid for pid, (_, seen_at) in tracks.items() if frame_index - seen_at <= max(30, int(fps * 3))]
            assigned = {}
            if active and features:
                cost = np.ones((len(active), len(features)), dtype=np.float32)
                for i, pid in enumerate(active):
                    old_box, _ = tracks[pid]
                    for j, (box, feature) in enumerate(zip(valid_boxes, features)):
                        appearance = sim_to_gallery(feature, gallery.get(pid, [])) if gallery.get(pid) else 0.0
                        ax1, ay1, ax2, ay2 = old_box
                        bx1, by1, bx2, by2 = box
                        inter = max(0, min(ax2,bx2)-max(ax1,bx1)) * max(0, min(ay2,by2)-max(ay1,by1))
                        union = max(1, (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter)
                        iou = inter / union
                        cost[i, j] = 0.78 * (1 - appearance) + 0.22 * (1 - iou)
                rr, cc = linear_sum_assignment(cost)
                for i, j in zip(rr, cc):
                    if cost[i, j] <= 0.58:
                        assigned[j] = active[i]

            # Unmatched detections search the persistent gallery. Similarity threshold is configurable.
            for j, (box, feature, confidence) in enumerate(zip(valid_boxes, features, valid_confs)):
                person_id = assigned.get(j)
                if person_id is None:
                    candidates = [(sim_to_gallery(feature, samples), pid) for pid, samples in gallery.items() if pid not in assigned.values()]
                    best = max(candidates, default=(0.0, None))
                    if best[1] is not None and best[0] >= threshold:
                        person_id = best[1]
                    else:
                        person_id = next_id
                        next_id += 1
                assigned[j] = person_id
                tracks[person_id] = (box, frame_index)
                save_feature(db, person_id, feature, gallery)
                x1, y1, x2, y2 = box
                cv2.rectangle(frame, (x1,y1), (x2,y2), (35, 210, 100), 2)
                cv2.putText(frame, f"ID {person_id}  {confidence:.2f}", (x1, max(20,y1-8)), cv2.FONT_HERSHEY_SIMPLEX, .65, (35,210,100), 2)
                records.append((frame_index, round(frame_index / fps, 3), person_id, *box, round(confidence, 3)))
            writer.write(frame)
            frame_index += 1
            if total:
                progress(min(frame_index / total, 1.0))
    finally:
        cap.release()
        writer.release()
        db.close()
    csv_buffer = io.StringIO()
    out = csv.writer(csv_buffer)
    out.writerow(["frame", "time_seconds", "person_id", "x1", "y1", "x2", "y2", "confidence"])
    out.writerows(records)
    return csv_buffer.getvalue(), len(set(row[2] for row in records)), frame_index


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Sans+Thai:wght@400;500;600;700&display=swap');
:root{--ink:#17211f;--muted:#687773;--mint:#b8f36b;--line:#e4eae6;--paper:#f7f9f6}
html,body,[class*="css"]{font-family:'DM Sans','IBM Plex Sans Thai',sans-serif;color:var(--ink)}
.stApp{background:var(--paper)} .block-container{max-width:1180px;padding-top:2rem;padding-bottom:4rem}
[data-testid="stSidebar"]{background:#eef3ee;border-right:1px solid var(--line)}
.eyebrow{font-size:.76rem;font-weight:700;letter-spacing:.16em;text-transform:uppercase;color:#53705e}
.hero{background:#17211f;border-radius:24px;padding:42px 46px;color:white;position:relative;overflow:hidden;margin:12px 0 24px}
.hero:after{content:'';position:absolute;width:300px;height:300px;border:1px solid #ffffff24;border-radius:50%;right:-75px;top:-115px;box-shadow:0 0 0 35px #ffffff08,0 0 0 70px #ffffff06}
.hero h1{font-size:clamp(2.3rem,5vw,4.2rem);line-height:1.02;letter-spacing:-.055em;margin:.7rem 0 1rem;color:white}
.hero p{color:#c3ceca;font-size:1.06rem;max-width:650px;line-height:1.7;margin-bottom:0}
.tag{display:inline-block;background:#b8f36b;color:#17211f;border-radius:999px;padding:6px 12px;font-size:.75rem;font-weight:700;letter-spacing:.04em}
.section{font-size:1.25rem;font-weight:700;letter-spacing:-.025em;margin:1.8rem 0 .75rem}
.subtle{color:var(--muted);line-height:1.65}
.metric{background:white;border:1px solid var(--line);border-radius:16px;padding:18px 20px;height:100%}
.metric b{display:block;font-size:1.45rem;letter-spacing:-.04em}.metric span{font-size:.85rem;color:var(--muted)}
.step{background:white;border:1px solid var(--line);border-radius:16px;padding:18px;height:100%}.step small{color:#54725e;font-weight:700;letter-spacing:.08em}.step b{display:block;margin:.4rem 0}.step p{color:var(--muted);font-size:.9rem;line-height:1.55;margin:0}
div.stButton>button[kind="primary"]{background:#b8f36b;color:#17211f;border:0;border-radius:12px;font-weight:700;padding:.65rem 1.2rem}
div.stButton>button[kind="primary"]:hover{background:#a8e45c;color:#17211f}
[data-testid="stFileUploader"]{background:white;border:1px dashed #a7b8ad;border-radius:16px;padding:10px}
.foot{border-top:1px solid var(--line);margin-top:3rem;padding-top:1rem;color:#84918c;font-size:.8rem}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ◉ RE-ID STUDIO")
    st.caption("PERSON RE-IDENTIFICATION · CV PROJECT")
    st.divider()
    st.markdown("#### การตั้งค่าการวิเคราะห์")
    threshold = st.slider("เกณฑ์จับคู่ ID เดิม", 0.50, 0.95, 0.72, 0.01, help="ปรับสูงขึ้นเพื่อลดการรวมคนผิด แต่อาจทำให้คนเดิมได้ ID ใหม่")
    min_conf = st.slider("ความมั่นใจขั้นต่ำ", 0.10, 0.90, 0.35, 0.05)
    frame_step = st.select_slider("ความละเอียดการประมวลผล", options=[1, 2, 3, 5], value=2, format_func=lambda x: {1:"ทุกเฟรม · ช้าที่สุด",2:"ทุก 2 เฟรม · สมดุล",3:"ทุก 3 เฟรม · เร็ว",5:"ทุก 5 เฟรม · เร็วที่สุด"}[x])
    st.divider()
    st.caption("MODEL STACK")
    st.markdown("YOLO · Person detection  \nOSNet · Appearance embedding  \nHungarian · Track assignment")

st.markdown('<div class="eyebrow">Computer vision · Applied AI</div>', unsafe_allow_html=True)
st.markdown('''<div class="hero"><span class="tag">PORTFOLIO PROJECT</span><h1>People in motion.<br>One identity.</h1><p>ตรวจจับและติดตามบุคคลในวิดีโอ พร้อมค้นหา ID เดิมจากลักษณะภายนอกเมื่อบุคคลกลับเข้ามาในภาพอีกครั้ง</p></div>''', unsafe_allow_html=True)

c1,c2,c3=st.columns(3)
for col, value, label in [(c1,"01","Detect people"),(c2,"02","Extract appearance"),(c3,"03","Match persistent IDs")]:
    col.markdown(f'<div class="metric"><span>{label}</span><b>{value}</b></div>',unsafe_allow_html=True)

st.markdown('<div class="section">วิเคราะห์วิดีโอ</div>', unsafe_allow_html=True)
st.markdown('<div class="subtle">อัปโหลดวิดีโอเพื่อสร้างผลลัพธ์พร้อมกรอบตรวจจับ, ID และข้อมูลตำแหน่งตามเวลา</div>', unsafe_allow_html=True)
upload = st.file_uploader("เลือกไฟล์วิดีโอ", type=["mp4", "mov", "avi", "mkv"], label_visibility="collapsed")
upload_key = f"{upload.name}:{upload.size}" if upload else None
if st.session_state.get("upload_key") != upload_key:
    st.session_state.pop("reid_result", None)
    st.session_state["upload_key"] = upload_key
if upload:
    st.caption(f"ไฟล์ที่เลือก · {upload.name} · {upload.size / (1024*1024):.1f} MB")
if st.button("เริ่มวิเคราะห์วิดีโอ", type="primary", disabled=upload is None, use_container_width=False):
    st.session_state.pop("reid_result", None)
    with tempfile.TemporaryDirectory() as temp_dir:
        source = Path(temp_dir) / Path(upload.name).name
        source.write_bytes(upload.getbuffer())
        rendered = Path(temp_dir) / "reid_output.mp4"
        bar = st.progress(0, text="กำลังเตรียมโมเดล...")
        try:
            with st.spinner("กำลังตรวจจับบุคคลและเปรียบเทียบ appearance..."):
                csv_text, people_count, frame_count = process(source, rendered, threshold, min_conf, frame_step, bar.progress)
            st.session_state["reid_result"] = {"video": rendered.read_bytes(), "csv": csv_text, "people": people_count, "frames": frame_count, "filename": upload.name}
            bar.progress(1.0, text="วิเคราะห์เสร็จแล้ว")
        except Exception as exc:
            st.error(f"วิเคราะห์ไม่สำเร็จ: {exc}")

result = st.session_state.get("reid_result")
if result:
    st.markdown('<div class="section">ผลการวิเคราะห์</div>', unsafe_allow_html=True)
    a,b=st.columns(2)
    a.markdown(f'<div class="metric"><span>เฟรมที่ประมวลผล</span><b>{result["frames"]:,}</b></div>',unsafe_allow_html=True)
    b.markdown(f'<div class="metric"><span>จำนวน ID ที่พบในผลลัพธ์</span><b>{result["people"]}</b></div>',unsafe_allow_html=True)
    st.video(result["video"])
    d1,d2=st.columns(2)
    d1.download_button("ดาวน์โหลดวิดีโอพร้อม ID",result["video"],"reid_output.mp4","video/mp4",use_container_width=True)
    d2.download_button("ดาวน์โหลด detection log (CSV)",result["csv"],"reid_detections.csv","text/csv",use_container_width=True)

st.markdown('<div class="section">วิธีการทำงาน</div>', unsafe_allow_html=True)
steps=st.columns(4)
for col,num,title,desc in zip(steps,["01","02","03","04"],["Detect","Describe","Associate","Persist"],["ตรวจจับกรอบบุคคลในแต่ละเฟรม","แปลงภาพบุคคลเป็น appearance embedding","จับคู่คนด้วย appearance และตำแหน่ง","บันทึกตัวแทน embedding และ ID ลง SQLite"]):
    col.markdown(f'<div class="step"><small>{num}</small><b>{title}</b><p>{desc}</p></div>',unsafe_allow_html=True)

st.markdown('<div class="section">ขอบเขตและข้อควรทราบ</div>', unsafe_allow_html=True)
st.warning("ระบบนี้เป็นต้นแบบ Re-ID จาก appearance ไม่สามารถรับประกันการจำแนกตัวบุคคลได้เสมอ ผลอาจคลาดเคลื่อนเมื่อภาพเบลอ ถูกบัง มุมมองเปลี่ยน หรือเสื้อผ้า/รูปลักษณ์คล้ายกัน ค่า ID จะถูกเก็บใน reid_gallery.sqlite3 และแชร์ระหว่างวิดีโอที่ประมวลผลในเครื่องนี้")
st.markdown('<div class="foot">RE-ID STUDIO · Built with Python, Streamlit, YOLO, OSNet and SQLite</div>', unsafe_allow_html=True)
