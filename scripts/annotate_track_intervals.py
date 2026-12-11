"""Create a local review page for correcting identity switches inside tracks."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True, help="Downloaded track-level annotation JSON.")
    parser.add_argument("--interval-annotations", type=Path, help="Optional latest interval annotation JSON to preload.")
    parser.add_argument("--track-review-dir", type=Path, default=Path("processed/reid_track_review"))
    parser.add_argument("--output-dir", type=Path, default=Path("processed/reid_interval_review"))
    return parser.parse_args()


def initial_segments(item: dict[str, Any]) -> list[dict[str, Any]]:
    start, end = int(item["start_frame"]), int(item["end_frame"])
    note = str(item.get("note") or "")
    match = re.search(r"(?:after|à¸«à¸¥à¸±à¸‡)\s*frame\s*(\d+)", note, flags=re.IGNORECASE)
    if match:
        boundary = int(match.group(1))
        if start <= boundary < end:
            return [
                {"start_frame": start, "end_frame": boundary, "ground_truth_person_id": None, "review_status": "pending"},
                {"start_frame": boundary + 1, "end_frame": end, "ground_truth_person_id": None, "review_status": "pending"},
            ]
    return [{
        "start_frame": start,
        "end_frame": end,
        "ground_truth_person_id": item.get("ground_truth_person_id"),
        "review_status": item.get("review_status", "pending"),
    }]


def main() -> int:
    args = parse_args()
    annotation_path = args.annotations.expanduser().resolve()
    review_dir = args.track_review_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    data = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    tracks = []
    for item in data.get("annotations", []):
        track_id = int(item["local_track_id"])
        images = sorted(review_dir.glob(f"track_{track_id:04d}_*.jpg"))
        tracks.append({**item, "segments": initial_segments(item),
                       "images": [f"../reid_track_review/{p.name}" for p in images]})
    if not tracks:
        raise ValueError("No track annotations found")
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(tracks, ensure_ascii=False).replace("</", "<\\/")
    html = PAGE.replace("__TRACKS__", payload)
    preloaded: dict[str, Any] = {}
    if args.interval_annotations:
        current = json.loads(args.interval_annotations.expanduser().resolve().read_text(encoding="utf-8-sig"))
        for item in current.get("annotations", []):
            preloaded[str(int(item["local_track_id"]))] = {"segments": item.get("segments", []), "note": ""}
    html = html.replace("__INITIAL__", json.dumps(preloaded, ensure_ascii=False).replace("</", "<\\/"))
    (output_dir / "index.html").write_text(html, encoding="utf-8")
    (output_dir / "annotations_template.json").write_text(
        json.dumps({"schema_version": 2, "annotations": [
            {"local_track_id": t["local_track_id"], "start_frame": t["start_frame"],
             "end_frame": t["end_frame"], "segments": t["segments"]} for t in tracks
        ]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Created {len(tracks)} track cards: {output_dir / 'index.html'}")
    return 0


PAGE = r'''<!doctype html><html lang="th"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Re-ID interval review</title><style>
body{margin:0;background:#10151e;color:#edf3fa;font:15px/1.5 Segoe UI,sans-serif}header{position:sticky;top:0;background:#10151eee;padding:16px 4%;border-bottom:1px solid #2a394c;z-index:2}main{max-width:1100px;margin:20px auto;padding:0 16px}.card{background:#192230;border:1px solid #2a394c;border-radius:12px;padding:16px;margin:14px 0}.muted{color:#9eafc1;font-size:13px}.samples{display:flex;gap:10px;overflow:auto;margin:12px 0}img{height:210px;max-width:230px;object-fit:contain;background:#090d12;border-radius:8px}.segment{display:grid;grid-template-columns:100px 100px minmax(130px,1fr) 160px auto;gap:8px;align-items:end;border-top:1px solid #304054;padding:10px 0}label{font-size:12px;color:#aab9c8}input,select,button{background:#101720;color:#edf3fa;border:1px solid #394b60;border-radius:7px;padding:8px}input{width:calc(100% - 18px)}button{cursor:pointer}.primary{background:#0879bd}.toolbar{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}@media(max-width:700px){.segment{grid-template-columns:1fr 1fr}.segment button{align-self:center}}
</style><header><b>Review identity by frame interval</b><div class="muted">à¸•à¸£à¸§à¸ˆà¸”à¸¹à¸ à¸²à¸žà¸•à¸±à¸§à¸­à¸¢à¹ˆà¸²à¸‡ à¸«à¸²à¸à¸¡à¸µ ID switch à¹ƒà¸«à¹‰à¹à¸šà¹ˆà¸‡à¸Šà¹ˆà¸§à¸‡à¸•à¸£à¸‡à¹€à¸Ÿà¸£à¸¡à¹à¸£à¸à¸‚à¸­à¸‡à¸„à¸™à¹ƒà¸«à¸¡à¹ˆ à¹à¸¥à¸°à¹ƒà¸Šà¹‰ P01/P02 à¹ƒà¸«à¹‰à¸„à¸‡à¸—à¸µà¹ˆà¸—à¸±à¹‰à¸‡à¸„à¸¥à¸´à¸›</div><div class="toolbar"><button id="import">à¹€à¸›à¸´à¸”à¹„à¸Ÿà¸¥à¹Œ annotation JSON</button><input id="file" type="file" accept=".json,application/json" hidden><label><input id="unresolved" type="checkbox" checked> à¹à¸ªà¸”à¸‡à¹€à¸‰à¸žà¸²à¸°à¸Šà¹ˆà¸§à¸‡à¸£à¸­à¸•à¸£à¸§à¸ˆ/à¹„à¸¡à¹ˆà¹à¸™à¹ˆà¹ƒà¸ˆ</label><button id="export" class="primary">à¸”à¸²à¸§à¸™à¹Œà¹‚à¸«à¸¥à¸” reid_interval_annotations.json</button><button id="reset">à¸¥à¹‰à¸²à¸‡à¸„à¸³à¸•à¸­à¸šà¹ƒà¸™ browser</button><span id="count" class="muted"></span></div></header><main id="root"></main><script type="application/json" id="data">__TRACKS__</script><script type="application/json" id="initial">__INITIAL__</script><script>
const tracks=JSON.parse(document.querySelector('#data').textContent), key='reid-interval-v3:'+location.pathname;
let saved=JSON.parse(document.querySelector('#initial').textContent);try{saved={...saved,...JSON.parse(localStorage.getItem(key)||'{}')}}catch{}
const root=document.querySelector('#root');const clone=x=>JSON.parse(JSON.stringify(x));
function state(t){return saved[t.local_track_id]||{segments:clone(t.segments),note:t.note||''}}
function save(t,s){saved[t.local_track_id]=s;try{localStorage.setItem(key,JSON.stringify(saved))}catch{};render()}
function field(label,value,type='number'){let w=document.createElement('label');w.textContent=label;let i=document.createElement('input');i.type=type;i.value=value??'';w.append(i);return [w,i]}
function render(){root.replaceChildren();let reviewed=0,total=0,unresolved=0;for(const t of tracks){let s=state(t);total+=s.segments.length;reviewed+=s.segments.filter(x=>x.review_status==='labeled'&&x.ground_truth_person_id).length;unresolved+=s.segments.filter(x=>x.review_status!=='labeled'||!x.ground_truth_person_id).length;
if(document.querySelector('#unresolved').checked&&!s.segments.some(x=>x.review_status!=='labeled'||!x.ground_truth_person_id))continue;
let c=document.createElement('section');c.className='card';let h=document.createElement('b');h.textContent=`Local track ${t.local_track_id} Â· predicted ID ${t.predicted_person_ids?.join(', ')||'â€”'} Â· frames ${t.start_frame}â€“${t.end_frame}`;c.append(h);
let note=document.createElement('div');note.className='muted';note.textContent=t.note||'à¹„à¸¡à¹ˆà¸¡à¸µà¸«à¸¡à¸²à¸¢à¹€à¸«à¸•à¸¸';c.append(note);let imgs=document.createElement('div');imgs.className='samples';for(const src of t.images){let im=document.createElement('img');im.loading='lazy';im.src=src;imgs.append(im)}c.append(imgs);
function draw(){let rows=c.querySelector('.rows');if(rows)rows.remove();rows=document.createElement('div');rows.className='rows';s.segments.forEach((seg,index)=>{if(document.querySelector('#unresolved').checked&&seg.review_status==='labeled'&&seg.ground_truth_person_id)return;let row=document.createElement('div');row.className='segment';let [a,ai]=field('à¹€à¸£à¸´à¹ˆà¸¡ frame',seg.start_frame),[b,bi]=field('à¸ˆà¸š frame',seg.end_frame),[g,gi]=field('GT person ID',seg.ground_truth_person_id||'','text');gi.placeholder='P01';let lab=document.createElement('label');lab.textContent='à¸ªà¸–à¸²à¸™à¸°';let sel=document.createElement('select');[['pending','à¸£à¸­à¸•à¸£à¸§à¸ˆ'],['labeled','à¸£à¸°à¸šà¸¸à¹à¸¥à¹‰à¸§'],['uncertain','à¹„à¸¡à¹ˆà¹à¸™à¹ˆà¹ƒà¸ˆ']].forEach(([v,n])=>{let o=document.createElement('option');o.value=v;o.textContent=n;sel.append(o)});sel.value=seg.review_status;lab.append(sel);row.append(a,b,g,lab);
let apply=()=>{seg.start_frame=Number(ai.value);seg.end_frame=Number(bi.value);seg.ground_truth_person_id=gi.value.trim()||null;seg.review_status=sel.value};[ai,bi,gi,sel].forEach(x=>x.onchange=()=>{apply();save(t,s)});
let split=document.createElement('button');split.textContent='à¹à¸šà¹ˆà¸‡à¸à¹ˆà¸­à¸™à¹€à¸Ÿà¸£à¸¡â€¦';split.onclick=()=>{let first=Number(prompt('à¹ƒà¸ªà¹ˆà¹€à¸Ÿà¸£à¸¡à¹à¸£à¸à¸‚à¸­à¸‡à¸Šà¹ˆà¸§à¸‡à¹ƒà¸«à¸¡à¹ˆ',String(seg.start_frame+Math.floor((seg.end_frame-seg.start_frame)/2)+1)));if(!Number.isInteger(first)||first<=seg.start_frame||first>seg.end_frame)return;seg.end_frame=first-1;s.segments.splice(index+1,0,{start_frame:first,end_frame:Number(bi.value),ground_truth_person_id:null,review_status:'pending'});save(t,s)};row.append(split);
let merge=document.createElement('button');merge.textContent='à¸£à¸§à¸¡à¸Šà¹ˆà¸§à¸‡à¸à¹ˆà¸­à¸™à¸«à¸™à¹‰à¸²';merge.disabled=index===0;merge.onclick=()=>{s.segments[index-1].end_frame=seg.end_frame;s.segments.splice(index,1);s.segments[index-1].ground_truth_person_id=null;s.segments[index-1].review_status='pending';save(t,s)};row.append(merge);rows.append(row)});c.append(rows)}draw();
let add=document.createElement('button');add.textContent='Add split';add.onclick=()=>{let at=Number(prompt('First frame of the new interval'));let k=s.segments.findIndex(x=>at>x.start_frame&&at<=x.end_frame);if(k<0)return;let old=s.segments[k];s.segments.splice(k,1,{start_frame:old.start_frame,end_frame:at-1,ground_truth_person_id:null,review_status:'pending'},{start_frame:at,end_frame:old.end_frame,ground_truth_person_id:null,review_status:'pending'});save(t,s)};c.append(add);root.append(c)}document.querySelector('#count').textContent=`Reviewed ${reviewed}/${total} intervals ? unresolved ${unresolved}` }
document.querySelector('#unresolved').onchange=render;
document.querySelector('#import').onclick=()=>document.querySelector('#file').click();
document.querySelector('#file').onchange=async event=>{const file=event.target.files[0];if(!file)return;try{const data=JSON.parse(await file.text()),incoming={};for(const item of data.annotations||[]){const tid=String(Number(item.local_track_id));if(!tracks.some(t=>String(t.local_track_id)===tid))continue;incoming[tid]={segments:item.segments||[],note:''}}if(!Object.keys(incoming).length)throw Error('à¹„à¸¡à¹ˆà¸žà¸š annotation à¸—à¸µà¹ˆà¸•à¸£à¸‡à¸à¸±à¸š tracks');saved=incoming;try{localStorage.setItem(key,JSON.stringify(saved))}catch{};render();alert('à¹‚à¸«à¸¥à¸” annotation à¹à¸¥à¹‰à¸§')}catch(err){alert('à¹€à¸›à¸´à¸”à¹„à¸Ÿà¸¥à¹Œà¹„à¸¡à¹ˆà¹„à¸”à¹‰: '+err.message)}event.target.value=''};
document.querySelector('#reset').onclick=()=>{if(confirm('à¸¥à¹‰à¸²à¸‡à¸„à¸³à¸•à¸­à¸šà¸—à¸µà¹ˆà¸šà¸±à¸™à¸—à¸¶à¸à¹ƒà¸™ browser?')){saved=JSON.parse(document.querySelector('#initial').textContent);try{localStorage.removeItem(key)}catch{};render()}};
document.querySelector('#export').onclick=()=>{let annotations=tracks.map(t=>({local_track_id:t.local_track_id,start_frame:t.start_frame,end_frame:t.end_frame,segments:state(t).segments}));let blob=new Blob([JSON.stringify({schema_version:2,annotations},null,2)],{type:'application/json'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='reid_interval_annotations.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};render();</script></html>'''


if __name__ == "__main__":
    raise SystemExit(main())

