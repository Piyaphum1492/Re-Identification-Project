"""Create a local browser-based review set for Re-ID candidate pairs."""

from __future__ import annotations

import argparse
import csv
import html
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2

LOGGER = logging.getLogger("reid.review_candidates")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a local image-pair review page for rejected/accepted Re-ID candidates."
    )
    parser.add_argument("--video", type=Path, required=True, help="Original input video.")
    parser.add_argument("--detections", type=Path, required=True, help="Re-ID detections CSV.")
    parser.add_argument("--summary", type=Path, required=True, help="Re-ID summary JSON.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("processed/reid_review"),
        help="Local folder for crops, the review page, and annotation template.",
    )
    parser.add_argument("--max-candidates", type=int, default=0, help="Optional limit; 0 includes every candidate.")
    parser.add_argument("--event-filter", choices=("all", "reidentified", "new_identity"), default="all",
                        help="Show only accepted re-identifications or only new-identity candidate comparisons.")
    return parser.parse_args()


def crop_quality(row: dict[str, str]) -> float:
    width = max(0, int(row["x2"]) - int(row["x1"]))
    height = max(0, int(row["y2"]) - int(row["y1"]))
    confidence = float(row["confidence"])
    # Favor confident, legible crops but cap the size factor so a huge box does
    # not automatically beat a clean, well-framed person crop.
    area_factor = min((width * height) / (160 * 400), 1.0)
    return confidence * area_factor


def read_inputs(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    video_path = args.video.expanduser().resolve()
    csv_path = args.detections.expanduser().resolve()
    summary_path = args.summary.expanduser().resolve()
    for path in (video_path, csv_path, summary_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file does not exist: {path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "frame", "local_track_id", "person_id", "candidate_person_id", "reid_similarity",
        "x1", "y1", "x2", "y2", "confidence",
    }
    missing = required.difference(rows[0].keys() if rows else ())
    if missing:
        raise ValueError(f"Detection CSV is missing Phase 3 columns: {', '.join(sorted(missing))}")

    candidates: dict[tuple[str, str], dict[str, Any]] = {}
    detections_by_local: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        detections_by_local[row["local_track_id"]].append(row)
        candidate_id = row["candidate_person_id"].strip()
        if not candidate_id:
            continue
        key = (row["local_track_id"], candidate_id)
        record = candidates.setdefault(
            key,
            {
                "local_track_id": int(row["local_track_id"]),
                "candidate_person_id": int(candidate_id),
                "similarity": float(row["reid_similarity"]),
                "identity_event": row["identity_event"],
                "query_rows": [],
            },
        )
        record["query_rows"].append(row)
        if row["reid_similarity"].strip():
            if float(row["reid_similarity"]) >= float(record["similarity"]):
                record["similarity"] = float(row["reid_similarity"])
                record["identity_event"] = row["identity_event"]

    track_to_person = summary.get("local_track_to_person_id", {})
    result: list[dict[str, Any]] = []
    for record in candidates.values():
        local_id = str(record["local_track_id"])
        candidate_id = str(record["candidate_person_id"])
        query_rows = detections_by_local[local_id]
        query_start = min(int(row["frame"]) for row in query_rows)
        gallery_local_ids = [
            track_id for track_id, person_id in track_to_person.items()
            if str(person_id) == candidate_id and str(track_id) != local_id
        ]
        rows_before_query = {
            gallery_local_id: [row for row in detections_by_local.get(str(gallery_local_id), [])
                               if int(row["frame"]) < query_start]
            for gallery_local_id in gallery_local_ids
        }
        rows_before_query = {tid: items for tid, items in rows_before_query.items() if items}
        gallery_local_ids = list(rows_before_query)
        gallery_rows = [row for items in rows_before_query.values() for row in items]
        if not gallery_rows:
            LOGGER.warning("No gallery crops found for candidate person ID %s; skipping track %s", candidate_id, local_id)
            continue

        query_best = max(query_rows, key=crop_quality)
        gallery_best = max(gallery_rows, key=crop_quality)
        record.update(
            {
                "query_frame": int(query_best["frame"]),
                "gallery_frame": int(gallery_best["frame"]),
                "gallery_local_track_ids": sorted({int(value) for value in gallery_local_ids}),
                "query_box": [int(query_best[k]) for k in ("x1", "y1", "x2", "y2")],
                "gallery_box": [int(gallery_best[k]) for k in ("x1", "y1", "x2", "y2")],
                "query_confidence": float(query_best["confidence"]),
                "gallery_confidence": float(gallery_best["confidence"]),
            }
        )
        result.append(record)

    result.sort(key=lambda item: (item["query_frame"], item["local_track_id"]))
    if args.event_filter != "all":
        result = [item for item in result if item["identity_event"] == args.event_filter]
    if args.max_candidates > 0:
        result = result[: args.max_candidates]
    return result, {"video_path": video_path, "detections_path": csv_path, "summary_path": summary_path}


def save_person_crop(
    capture: cv2.VideoCapture,
    frame_index: int,
    box: list[int],
    output_path: Path,
) -> bool:
    ok, frame = False, None
    # Some MP4s cannot seek to the final few frames even though sequential
    # decoding succeeds. Fall back a few frames so the review page still builds.
    for offset in range(9):
        capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_index - offset))
        ok, frame = capture.read()
        if ok:
            break
    if not ok:
        return False
    x1, y1, x2, y2 = box
    height, width = frame.shape[:2]
    pad_x = max(2, int((x2 - x1) * 0.04))
    pad_y = max(2, int((y2 - y1) * 0.025))
    x1, x2 = max(0, x1 - pad_x), min(width, x2 + pad_x)
    y1, y2 = max(0, y1 - pad_y), min(height, y2 + pad_y)
    crop = frame[y1:y2, x1:x2]
    return crop.size > 0 and cv2.imwrite(str(output_path), crop)


def build_review_html(candidates: list[dict[str, Any]], threshold: float) -> str:
    payload = json.dumps(candidates, ensure_ascii=False).replace("</", "<\\/")
    safe_threshold = html.escape(f"{threshold:.3f}")
    return f"""<!doctype html>
<html lang="th">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Re-ID candidate review</title>
<style>
:root {{ color-scheme: dark; --bg:#10151e; --panel:#192230; --line:#2a394c; --text:#edf3fa; --muted:#9eafc1; --blue:#55b6ff; --green:#43c58a; --red:#ff7777; --amber:#f2bd54; }}
* {{ box-sizing:border-box }} body {{ margin:0;background:var(--bg);color:var(--text);font:15px/1.5 Segoe UI, sans-serif }}
header {{ position:sticky;top:0;z-index:2;background:#10151eed;border-bottom:1px solid var(--line);padding:18px max(20px,calc((100vw - 1160px)/2));backdrop-filter:blur(12px) }}
h1 {{ margin:0;font-size:22px }} .sub {{ color:var(--muted);margin:4px 0 12px }} .toolbar {{ display:flex;gap:10px;align-items:center;flex-wrap:wrap }}
button {{ border:1px solid var(--line);border-radius:9px;padding:9px 13px;background:#202c3b;color:var(--text);cursor:pointer;font-weight:600 }} button:hover {{ border-color:var(--blue) }}
.primary {{ background:#0879bd;border-color:#1689ce }} .filter {{ display:flex;gap:8px;align-items:center;color:var(--muted) }} .progress {{ margin-left:auto;color:var(--muted) }}
main {{ max-width:1160px;margin:22px auto;padding:0 20px 50px }} .card {{ background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px;margin:14px 0 }}
.card-head {{ display:flex;align-items:flex-start;gap:12px;justify-content:space-between;margin-bottom:12px }} .title {{ font-size:16px;font-weight:700 }} .meta {{ color:var(--muted);font-size:13px }}
.score {{ border-radius:99px;padding:4px 9px;background:#26364a;font-variant-numeric:tabular-nums }} .images {{ display:grid;grid-template-columns:1fr 1fr;gap:12px }} figure {{ margin:0;min-width:0 }} figcaption {{ color:var(--muted);font-size:12px;margin-bottom:5px }}
figure img {{ display:block;width:100%;height:340px;object-fit:contain;background:#0b0f15;border-radius:9px }} .labels {{ display:flex;gap:8px;margin-top:13px;flex-wrap:wrap }}
.label-same.selected {{ background:#176b4b;border-color:var(--green) }} .label-different.selected {{ background:#7a3439;border-color:var(--red) }} .label-uncertain.selected {{ background:#775d25;border-color:var(--amber) }}
.notes {{ margin-top:10px;width:100%;padding:9px 11px;border:1px solid var(--line);border-radius:8px;background:#101720;color:var(--text) }} .empty {{ color:var(--muted);padding:50px;text-align:center }}
@media(max-width:700px) {{ .images {{ grid-template-columns:1fr }} figure img {{ height:300px }} .progress {{ margin-left:0;width:100% }} }}
</style></head><body>
<header><h1>Person Re-ID Â· Candidate Review</h1>
<div class="sub">à¸ à¸²à¸žà¸—à¸±à¹‰à¸‡à¸«à¸¡à¸”à¸›à¸£à¸°à¸¡à¸§à¸¥à¸œà¸¥à¹ƒà¸™à¹€à¸„à¸£à¸·à¹ˆà¸­à¸‡ Â· à¹€à¸›à¸£à¸µà¸¢à¸šà¹€à¸—à¸µà¸¢à¸šà¸ à¸²à¸žà¸­à¹‰à¸²à¸‡à¸­à¸´à¸‡à¸à¸±à¸š track à¸—à¸µà¹ˆà¸à¸¥à¸±à¸šà¸¡à¸² à¹à¸¥à¹‰à¸§à¸•à¸´à¸”à¸›à¹‰à¸²à¸¢à¸à¸³à¸à¸±à¸šà¸•à¸²à¸¡à¸«à¸¥à¸±à¸à¸à¸²à¸™</div>
<div class="toolbar"><button id="export" class="primary">à¸”à¸²à¸§à¸™à¹Œà¹‚à¸«à¸¥à¸” annotations JSON</button><button id="clear">à¸¥à¹‰à¸²à¸‡à¸„à¸³à¸•à¸­à¸šà¹ƒà¸™ browser</button><label class="filter"><input id="pending-only" type="checkbox"> à¹à¸ªà¸”à¸‡à¹€à¸‰à¸žà¸²à¸°à¸£à¸²à¸¢à¸à¸²à¸£à¸—à¸µà¹ˆà¸¢à¸±à¸‡à¹„à¸¡à¹ˆà¸•à¸­à¸š</label><span class="progress" id="progress"></span></div>
<div class="meta">Threshold à¸›à¸±à¸ˆà¸ˆà¸¸à¸šà¸±à¸™: {safe_threshold} Â· à¸›à¹‰à¸²à¸¢ â€œà¸„à¸™à¹€à¸”à¸µà¸¢à¸§à¸à¸±à¸™â€ à¸«à¸¡à¸²à¸¢à¸–à¸¶à¸‡à¹€à¸›à¹‡à¸™à¸šà¸¸à¸„à¸„à¸¥à¹€à¸”à¸µà¸¢à¸§à¸à¸±à¸™à¸ˆà¸£à¸´à¸‡ à¹„à¸¡à¹ˆà¹ƒà¸Šà¹ˆà¹à¸„à¹ˆà¸Šà¸¸à¸”/à¸ªà¸µà¸„à¸¥à¹‰à¸²à¸¢</div></header>
<main id="cards"></main>
<script type="application/json" id="candidate-data">{payload}</script>
<script>
const candidates = JSON.parse(document.getElementById('candidate-data').textContent);
const storageKey = 'reid-review-v1:' + location.pathname;
let saved = {{}};
try {{ saved = JSON.parse(localStorage.getItem(storageKey) || '{{}}'); }} catch {{ saved = {{}}; }}
const keyOf = x => `${{x.local_track_id}}:${{x.candidate_person_id}}`;
const root = document.getElementById('cards');
const progress = document.getElementById('progress');
function persist() {{ try {{ localStorage.setItem(storageKey, JSON.stringify(saved)); }} catch {{}} render(); }}
function make(tag, cls, value) {{ const e=document.createElement(tag); if(cls)e.className=cls; if(value!==undefined)e.textContent=value; return e; }}
function setLabel(item,label) {{ const key=keyOf(item); saved[key]={{...(saved[key]||{{}}),label}}; persist(); }}
function render() {{
  root.replaceChildren();
  const pendingOnly=document.getElementById('pending-only').checked;
  let complete=0;
  for (const item of candidates) {{
    const key=keyOf(item), answer=saved[key]||{{}};
    if (answer.label) complete++;
    if (pendingOnly && answer.label) continue;
    const card=make('section','card');
    const head=make('div','card-head'), left=make('div');
    left.append(make('div','title',`Track ${{item.local_track_id}} â†’ Candidate person ${{item.candidate_person_id}}`));
    left.append(make('div','meta',`query frame ${{item.query_frame}} Â· gallery frame ${{item.gallery_frame}} Â· gallery tracks ${{item.gallery_local_track_ids.join(', ')}}`));
    head.append(left,make('span','score',`cosine ${{item.similarity.toFixed(4)}}`)); card.append(head);
    const images=make('div','images');
    for (const [caption,src] of [['Gallery candidate','gallery'],['Returning track','query']]) {{
      const figure=make('figure'), cap=make('figcaption', '', caption), img=document.createElement('img');
      img.loading='lazy'; img.src=item[src+'_image']; img.alt=caption;
      figure.append(cap,img); images.append(figure);
    }}
    card.append(images);
    const labels=make('div','labels');
    for (const [value,text,cls] of [['same','à¸„à¸™à¹€à¸”à¸µà¸¢à¸§à¸à¸±à¸™','label-same'],['different','à¸„à¸™à¸¥à¸°à¸„à¸™','label-different'],['uncertain','à¸¢à¸±à¸‡à¹„à¸¡à¹ˆà¹à¸™à¹ˆà¹ƒà¸ˆ','label-uncertain']]) {{
      const btn=make('button',`${{cls}} ${{answer.label===value?'selected':''}}`,text);
      btn.onclick=()=>setLabel(item,value); labels.append(btn);
    }}
    card.append(labels);
    const note=document.createElement('input'); note.className='notes'; note.placeholder='à¸šà¸±à¸™à¸—à¸¶à¸à¹€à¸«à¸•à¸¸à¸œà¸¥à¸ªà¸±à¹‰à¸™ à¹† (optional)'; note.value=answer.note||'';
    note.onchange=()=>{{saved[key]={{...(saved[key]||{{}}),note:note.value}};try{{localStorage.setItem(storageKey,JSON.stringify(saved));}}catch{{}}}};
    card.append(note); root.append(card);
  }}
  progress.textContent=`à¸à¸³à¸à¸±à¸šà¹à¸¥à¹‰à¸§ ${{complete}} / ${{candidates.length}} Â· ${{candidates.length}} candidates`;
  if (!root.children.length) root.append(make('div','empty','à¹„à¸¡à¹ˆà¸¡à¸µà¸£à¸²à¸¢à¸à¸²à¸£à¸—à¸µà¹ˆà¸•à¸£à¸‡à¸à¸±à¸šà¸•à¸±à¸§à¸à¸£à¸­à¸‡'));
}}
document.getElementById('pending-only').onchange=render;
document.getElementById('clear').onclick=()=>{{if(confirm('à¸¥à¹‰à¸²à¸‡à¸„à¸³à¸•à¸­à¸šà¸—à¸µà¹ˆà¸šà¸±à¸™à¸—à¸¶à¸à¹ƒà¸™ browser à¸‚à¸­à¸‡à¸«à¸™à¹‰à¸²à¸™à¸µà¹‰?')){{saved={{}};persist();}}}};
document.getElementById('export').onclick=()=>{{
 const annotations=candidates.map(item=>({{candidate_key:keyOf(item),local_track_id:item.local_track_id,candidate_person_id:item.candidate_person_id,
  similarity:item.similarity,identity_event:item.identity_event,query_frame:item.query_frame,gallery_frame:item.gallery_frame,
  gallery_local_track_ids:item.gallery_local_track_ids,label:(saved[keyOf(item)]||{{}}).label||null,note:(saved[keyOf(item)]||{{}}).note||''}}));
 const blob=new Blob([JSON.stringify({{schema_version:1,similarity_threshold:{safe_threshold},annotations}},null,2)],{{type:'application/json'}});
 const link=document.createElement('a'); link.href=URL.createObjectURL(blob); link.download='reid_annotations.json'; link.click(); setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}};
render();
</script></body></html>"""


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    try:
        candidates, inputs = read_inputs(args)
        if not candidates:
            raise RuntimeError(
                "No candidate_person_id entries were found. Run Phase 3 processing first and check the detections CSV."
            )
        output_dir = args.output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(str(inputs["video_path"]))
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV could not open the video: {inputs['video_path']}")

        for index, item in enumerate(candidates, start=1):
            item["query_image"] = f"candidate_{index:03d}_query.jpg"
            item["gallery_image"] = f"candidate_{index:03d}_gallery.jpg"
            if not save_person_crop(capture, item["query_frame"], item["query_box"], output_dir / item["query_image"]):
                raise RuntimeError(f"Could not crop query frame {item['query_frame']}")
            if not save_person_crop(capture, item["gallery_frame"], item["gallery_box"], output_dir / item["gallery_image"]):
                raise RuntimeError(f"Could not crop gallery frame {item['gallery_frame']}")
        capture.release()

        threshold = float(json.loads(inputs["summary_path"].read_text(encoding="utf-8")).get("reidentification_threshold") or 0.78)
        (output_dir / "index.html").write_text(build_review_html(candidates, threshold), encoding="utf-8")
        template = {
            "schema_version": 1,
            "similarity_threshold": threshold,
            "annotations": [
                {
                    "candidate_key": f"{item['local_track_id']}:{item['candidate_person_id']}",
                    "local_track_id": item["local_track_id"],
                    "candidate_person_id": item["candidate_person_id"],
                    "similarity": item["similarity"],
                    "identity_event": item["identity_event"],
                    "query_frame": item["query_frame"],
                    "gallery_frame": item["gallery_frame"],
                    "gallery_local_track_ids": item["gallery_local_track_ids"],
                    "label": None,
                    "note": "",
                }
                for item in candidates
            ],
        }
        (output_dir / "annotations_template.json").write_text(json.dumps(template, indent=2), encoding="utf-8")
        LOGGER.info("Prepared %d candidate pairs in %s", len(candidates), output_dir)
        LOGGER.info("Open %s in a browser; label pairs and download reid_annotations.json", output_dir / "index.html")
        return 0
    except Exception as exc:
        LOGGER.error("Could not build review page: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

