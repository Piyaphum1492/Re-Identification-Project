"""Build a local review page for assigning ground-truth identities to video tracks."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2

LOGGER = logging.getLogger("reid.annotate_tracks")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a track-level ground-truth annotation page.")
    parser.add_argument("--video", type=Path, required=True, help="Original source video.")
    parser.add_argument("--detections", type=Path, required=True, help="Phase 3 per-detection CSV.")
    parser.add_argument("--summary", type=Path, required=True, help="Phase 3 summary JSON.")
    parser.add_argument("--pair-annotations", type=Path, help="Optional reviewed candidate-pair JSON for same-person suggestions.")
    parser.add_argument("--output-dir", type=Path, default=Path("processed/reid_track_review"))
    return parser.parse_args()


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, item: int) -> int:
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[b] = a


def load_tracks(args: argparse.Namespace) -> tuple[list[dict[str, Any]], Path]:
    video_path = args.video.expanduser().resolve()
    detections_path = args.detections.expanduser().resolve()
    summary_path = args.summary.expanduser().resolve()
    for path in (video_path, detections_path, summary_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file does not exist: {path}")

    with detections_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"frame", "local_track_id", "person_id", "x1", "y1", "x2", "y2", "confidence"}
    missing = required.difference(rows[0].keys() if rows else ())
    if missing:
        raise ValueError(f"Detection CSV is missing columns: {', '.join(sorted(missing))}")

    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["local_track_id"])].append(row)

    suggestion_groups: dict[int, str] = {}
    suggestion_source = ""
    if args.pair_annotations:
        pair_path = args.pair_annotations.expanduser().resolve()
        pair_data = json.loads(pair_path.read_text(encoding="utf-8"))
        union_find = UnionFind()
        valid_ids = set(grouped)
        for item in pair_data.get("annotations", []):
            if item.get("label") != "same":
                continue
            query = int(item["local_track_id"])
            for gallery_id in item.get("gallery_local_track_ids", []):
                gallery = int(gallery_id)
                if query in valid_ids and gallery in valid_ids:
                    union_find.union(query, gallery)
        components: dict[int, list[int]] = defaultdict(list)
        for track_id in union_find.parent:
            components[union_find.find(track_id)].append(track_id)
        ordered_components = sorted(
            (sorted(ids) for ids in components.values() if len(ids) > 1),
            key=lambda ids: ids[0],
        )
        for index, component in enumerate(ordered_components, start=1):
            group_name = f"SUG-{index:02d}"
            for track_id in component:
                suggestion_groups[track_id] = group_name
        suggestion_source = str(pair_path.name)

    tracks: list[dict[str, Any]] = []
    for local_id, track_rows in grouped.items():
        track_rows.sort(key=lambda row: int(row["frame"]))
        # Show samples from the start, middle, and end of the local track.
        bins = [track_rows[: max(1, len(track_rows) // 3)]]
        mid_start = len(track_rows) // 3
        mid_end = max(mid_start + 1, (2 * len(track_rows)) // 3)
        bins.append(track_rows[mid_start:mid_end])
        bins.append(track_rows[mid_end:])
        chosen: list[dict[str, str]] = []
        for chunk in bins:
            if chunk:
                chosen.append(max(chunk, key=lambda row: float(row["confidence"])))
        unique_samples: list[dict[str, str]] = []
        seen_frames: set[int] = set()
        for row in chosen:
            frame = int(row["frame"])
            if frame not in seen_frames:
                seen_frames.add(frame)
                unique_samples.append(row)

        pred_ids = sorted({int(row["person_id"]) for row in track_rows})
        tracks.append(
            {
                "local_track_id": local_id,
                "predicted_person_ids": pred_ids,
                "start_frame": int(track_rows[0]["frame"]),
                "end_frame": int(track_rows[-1]["frame"]),
                "detections": len(track_rows),
                "max_confidence": max(float(row["confidence"]) for row in track_rows),
                "samples": [
                    {
                        "frame": int(row["frame"]),
                        "box": [int(row[key]) for key in ("x1", "y1", "x2", "y2")],
                        "confidence": float(row["confidence"]),
                    }
                    for row in unique_samples
                ],
                "suggested_ground_truth_person_id": suggestion_groups.get(local_id, ""),
                "suggestion_source": suggestion_source if local_id in suggestion_groups else "",
            }
        )
    tracks.sort(key=lambda item: (item["start_frame"], item["local_track_id"]))
    return tracks, video_path


def save_crop(capture: cv2.VideoCapture, sample: dict[str, Any], path: Path) -> bool:
    ok, frame = False, None
    # OpenCV seeking can fail for a few frames at the end of some MP4 files.
    for offset in range(9):
        capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, sample["frame"] - offset))
        ok, frame = capture.read()
        if ok:
            break
    if not ok:
        return False
    x1, y1, x2, y2 = sample["box"]
    height, width = frame.shape[:2]
    dx, dy = max(2, int((x2 - x1) * 0.04)), max(2, int((y2 - y1) * 0.025))
    crop = frame[max(0, y1 - dy) : min(height, y2 + dy), max(0, x1 - dx) : min(width, x2 + dx)]
    return crop.size > 0 and cv2.imwrite(str(path), crop)


def page_html(tracks: list[dict[str, Any]], sample_names: dict[int, list[str]], seconds_per_frame: float) -> str:
    items = []
    for track in tracks:
        items.append(
            {
                **track,
                "samples": [
                    {**sample, "image": name}
                    for sample, name in zip(track["samples"], sample_names[track["local_track_id"]])
                ],
            }
        )
    payload = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="th"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Track ground truth review</title>
<style>
:root{{--bg:#10151e;--panel:#192230;--line:#2a394c;--text:#edf3fa;--muted:#9eafc1;--blue:#55b6ff;--green:#43c58a;--amber:#f2bd54}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 Segoe UI,sans-serif}}
header{{position:sticky;top:0;z-index:2;background:#10151eed;border-bottom:1px solid var(--line);padding:17px max(20px,calc((100vw - 1180px)/2));backdrop-filter:blur(12px)}}
h1{{font-size:21px;margin:0}}.muted{{color:var(--muted);font-size:13px}}.toolbar{{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin-top:10px}}
button{{background:#202c3b;color:var(--text);border:1px solid var(--line);border-radius:9px;padding:9px 13px;font-weight:600;cursor:pointer}}button:hover{{border-color:var(--blue)}}.primary{{background:#0879bd;border-color:#1689ce}}
main{{max-width:1180px;margin:20px auto;padding:0 20px 50px}}.card{{background:var(--panel);border:1px solid var(--line);border-radius:13px;padding:15px;margin:12px 0}}
.head{{display:flex;justify-content:space-between;gap:12px}}.title{{font-size:16px;font-weight:700}}.samples{{display:flex;gap:10px;overflow-x:auto;margin:10px 0}}figure{{margin:0;min-width:150px;flex:1}}figcaption{{font-size:12px;color:var(--muted);margin-bottom:4px}}img{{width:100%;height:250px;object-fit:contain;background:#0b0f15;border-radius:8px}}
.fields{{display:grid;grid-template-columns:minmax(180px,1fr) minmax(180px,1fr);gap:10px;align-items:end}}label{{display:block;color:var(--muted);font-size:12px}}input,select{{width:100%;margin-top:4px;background:#101720;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:9px}}
.suggestion{{color:var(--amber)}}.progress{{margin-left:auto;color:var(--muted)}}.filter{{display:flex;gap:6px;align-items:center;color:var(--muted)}}.filter input{{width:auto;margin:0}}
@media(max-width:650px){{.fields{{grid-template-columns:1fr}}img{{height:210px}}}}
</style></head><body>
<header><h1>Ground truth Â· track identities</h1><div class="muted">à¹€à¸—à¸µà¸¢à¸šà¸ à¸²à¸žà¹à¸•à¹ˆà¸¥à¸° local track à¸•à¸¥à¸­à¸”à¸Šà¹ˆà¸§à¸‡à¸—à¸µà¹ˆà¹€à¸«à¹‡à¸™ à¹à¸¥à¹‰à¸§à¹ƒà¸Šà¹‰ GT ID à¹€à¸”à¸µà¸¢à¸§à¸à¸±à¸™à¹€à¸¡à¸·à¹ˆà¸­à¸¡à¸±à¹ˆà¸™à¹ƒà¸ˆà¸§à¹ˆà¸²à¹€à¸›à¹‡à¸™à¸„à¸™à¹€à¸”à¸µà¸¢à¸§à¸à¸±à¸™</div>
<div class="muted">à¹€à¸§à¸¥à¸²à¸›à¸£à¸°à¸¡à¸²à¸“ = frame Ã— {seconds_per_frame:.5f} à¸§à¸´à¸™à¸²à¸—à¸µ Â· Track à¸—à¸±à¹‰à¸‡à¸«à¸¡à¸” {len(tracks)}</div>
<div class="toolbar"><button id="export" class="primary">à¸”à¸²à¸§à¸™à¹Œà¹‚à¸«à¸¥à¸” track annotations JSON</button><button id="clear">à¸¥à¹‰à¸²à¸‡à¸„à¸³à¸•à¸­à¸šà¹ƒà¸™ browser</button><label class="filter"><input id="pending" type="checkbox"> à¹à¸ªà¸”à¸‡à¹€à¸‰à¸žà¸²à¸° pending</label><span id="progress" class="progress"></span></div>
<div class="muted">à¹ƒà¸Šà¹‰à¸Šà¸·à¹ˆà¸­à¸ªà¸¡à¹ˆà¸³à¹€à¸ªà¸¡à¸­ à¹€à¸Šà¹ˆà¸™ P01, P02 à¸ªà¸³à¸«à¸£à¸±à¸šà¸„à¸™à¸ˆà¸£à¸´à¸‡à¸„à¸™à¸¥à¸°à¸„à¸™ Â· à¸ªà¸–à¸²à¸™à¸° unsure à¹ƒà¸Šà¹‰à¹€à¸¡à¸·à¹ˆà¸­à¸£à¸°à¸šà¸¸à¹„à¸¡à¹ˆà¹„à¸”à¹‰ Â· Suggestions à¸ˆà¸²à¸ pair review à¹€à¸›à¹‡à¸™à¹€à¸žà¸µà¸¢à¸‡à¸„à¸³à¹à¸™à¸°à¸™à¸³ à¸•à¹‰à¸­à¸‡à¸•à¸£à¸§à¸ˆà¸ à¸²à¸žà¹à¸¥à¸°à¸¢à¸·à¸™à¸¢à¸±à¸™</div></header>
<main id="cards"></main><script type="application/json" id="track-data">{payload}</script><script>
const tracks=JSON.parse(document.getElementById('track-data').textContent), key=t=>String(t.local_track_id), storeKey='reid-track-review-v1:'+location.pathname;
let saved={{}};try{{saved=JSON.parse(localStorage.getItem(storeKey)||'{{}}')}}catch{{saved={{}}}}
const root=document.getElementById('cards'), progress=document.getElementById('progress');
function persist(){{try{{localStorage.setItem(storeKey,JSON.stringify(saved))}}catch{{}} render()}}
function el(tag,cls,text){{const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n}}
function current(t){{return saved[key(t)]||{{ground_truth_person_id:t.suggested_ground_truth_person_id||'',status:'pending',note:''}}}}
function render(){{root.replaceChildren();let done=0;const onlyPending=document.getElementById('pending').checked;
for(const t of tracks){{const a=current(t);if(a.status!=='pending')done++;if(onlyPending&&a.status!=='pending')continue;
 const card=el('section','card'),head=el('div','head'),left=el('div');left.append(el('div','title',`Local track ${{t.local_track_id}} Â· predicted person ID(s): ${{t.predicted_person_ids.join(', ')||'â€”'}}`));
 left.append(el('div','muted',`frames ${{t.start_frame}}â€“${{t.end_frame}} Â· ${{t.start_seconds.toFixed(2)}}â€“${{t.end_seconds.toFixed(2)}} s Â· ${{t.detections}} detections Â· max confidence ${{t.max_confidence.toFixed(2)}}`));head.append(left);
 if(t.suggested_ground_truth_person_id)head.append(el('span','suggestion',`suggestion ${{t.suggested_ground_truth_person_id}}`));card.append(head);
 const samples=el('div','samples');for(const s of t.samples){{const fig=el('figure'),cap=el('figcaption', '',`frame ${{s.frame}} Â· ${{s.seconds.toFixed(2)}} s Â· conf ${{s.confidence.toFixed(2)}}`),img=document.createElement('img');img.loading='lazy';img.src=s.image;img.alt=`track ${{t.local_track_id}} frame ${{s.frame}}`;fig.append(cap,img);samples.append(fig)}}card.append(samples);
 const fields=el('div','fields'),idWrap=el('div'),statusWrap=el('div');idWrap.append(el('label','', 'Ground-truth person ID (same person = same label)'));const idInput=document.createElement('input');idInput.placeholder='à¹€à¸Šà¹ˆà¸™ P01';idInput.value=a.ground_truth_person_id||'';idInput.autocomplete='off';idInput.onchange=()=>{{saved[key(t)]={{...current(t),ground_truth_person_id:idInput.value.trim()}};persist()}};idWrap.append(idInput);
statusWrap.append(el('label','','Review status'));const select=document.createElement('select');for(const [v,label] of [['pending','à¸¢à¸±à¸‡à¹„à¸¡à¹ˆà¸•à¸£à¸§à¸ˆ'],['labeled','à¸£à¸°à¸šà¸¸ GT ID à¹à¸¥à¹‰à¸§'],['uncertain','à¹„à¸¡à¹ˆà¹à¸™à¹ˆà¹ƒà¸ˆ / à¸£à¸°à¸šà¸¸à¹„à¸¡à¹ˆà¹„à¸”à¹‰']]){{const option=document.createElement('option');option.value=v;option.textContent=label;select.append(option)}}select.value=a.status;select.onchange=()=>{{const id=idInput.value.trim();if(select.value==='labeled'&&!id){{alert('à¹ƒà¸ªà¹ˆ Ground-truth person ID à¸à¹ˆà¸­à¸™à¹€à¸¥à¸·à¸­à¸à¸ªà¸–à¸²à¸™à¸°à¸£à¸°à¸šà¸¸à¹à¸¥à¹‰à¸§');select.value=current(t).status;return}}saved[key(t)]={{...current(t),ground_truth_person_id:id,status:select.value}};persist()}};statusWrap.append(select);fields.append(idWrap,statusWrap);card.append(fields);
 if(t.suggestion_source)card.append(el('div','muted',`suggestion based on reviewed pair labels from ${{t.suggestion_source}}; confirm or replace it`));
 const note=document.createElement('input');note.placeholder='à¸«à¸¡à¸²à¸¢à¹€à¸«à¸•à¸¸ (optional)';note.value=a.note||'';note.onchange=()=>{{saved[key(t)]={{...current(t),note:note.value}};try{{localStorage.setItem(storeKey,JSON.stringify(saved))}}catch{{}}}};card.append(note);root.append(card)
}}progress.textContent=`à¸•à¸£à¸§à¸ˆà¹à¸¥à¹‰à¸§ ${{done}} / ${{tracks.length}}`;if(!root.children.length)root.append(el('div','muted','à¹„à¸¡à¹ˆà¸¡à¸µà¸£à¸²à¸¢à¸à¸²à¸£'))}}
document.getElementById('pending').onchange=render;document.getElementById('clear').onclick=()=>{{if(confirm('à¸¥à¹‰à¸²à¸‡à¸„à¸³à¸•à¸­à¸šà¹ƒà¸™ browser à¸‚à¸­à¸‡à¸«à¸™à¹‰à¸²à¸™à¸µà¹‰?')){{saved={{}};persist()}}}};
document.getElementById('export').onclick=()=>{{const annotations=tracks.map(t=>({{local_track_id:t.local_track_id,predicted_person_ids:t.predicted_person_ids,start_frame:t.start_frame,end_frame:t.end_frame,detections:t.detections,
 ground_truth_person_id:(current(t).ground_truth_person_id||'').trim()||null,review_status:current(t).status,note:current(t).note||'',suggestion:t.suggested_ground_truth_person_id||null}}));
 const blob=new Blob([JSON.stringify({{schema_version:1,annotations}},null,2)],{{type:'application/json'}}),link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='reid_track_annotations.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000)}};
render();</script></body></html>"""


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    try:
        tracks, video_path = load_tracks(args)
        if not tracks:
            raise RuntimeError("No tracks found in detections CSV")
        summary = json.loads(args.summary.expanduser().resolve().read_text(encoding="utf-8"))
        fps = float(summary["fps"])
        if fps <= 0:
            raise ValueError("Video summary has an invalid fps")
        for track in tracks:
            track["start_seconds"] = track["start_frame"] / fps
            track["end_seconds"] = track["end_frame"] / fps
            for sample in track["samples"]:
                sample["seconds"] = sample["frame"] / fps
        output_dir = args.output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV could not open {video_path}")

        sample_names: dict[int, list[str]] = {}
        try:
            for track in tracks:
                names = []
                for index, sample in enumerate(track["samples"], start=1):
                    name = f"track_{track['local_track_id']:04d}_{index}.jpg"
                    crop_path = output_dir / name
                    if not save_crop(capture, sample, crop_path):
                        raise RuntimeError(f"Could not create crop for local track {track['local_track_id']}")
                    names.append(name)
                sample_names[track["local_track_id"]] = names
        finally:
            capture.release()

        (output_dir / "index.html").write_text(page_html(tracks, sample_names, 1.0 / fps), encoding="utf-8")
        template = {
            "schema_version": 1,
            "annotations": [
                {
                    "local_track_id": track["local_track_id"],
                    "predicted_person_ids": track["predicted_person_ids"],
                    "start_frame": track["start_frame"],
                    "end_frame": track["end_frame"],
                    "detections": track["detections"],
                    "ground_truth_person_id": None,
                    "review_status": "pending",
                    "note": "",
                    "suggestion": track["suggested_ground_truth_person_id"] or None,
                }
                for track in tracks
            ],
        }
        (output_dir / "annotations_template.json").write_text(json.dumps(template, indent=2), encoding="utf-8")
        LOGGER.info("Prepared %d local tracks in %s", len(tracks), output_dir)
        LOGGER.info("Open %s in a browser, review every track, then download reid_track_annotations.json", output_dir / "index.html")
        return 0
    except Exception as exc:
        LOGGER.error("Could not build track annotation page: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

