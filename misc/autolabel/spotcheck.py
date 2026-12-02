import glob, json, os, re, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

ROOT = "/kaggle/input/datasets/arnavmadaan/mira-dec01-annotation/"
OUT = Path("/kaggle/working/spotcheck"); OUT.mkdir(parents=True, exist_ok=True)
CLASSES = {
 "orange_flare": {"prompts": ["orange pole", "orange cylinder", "tall orange tube"], "threshold": 0.30, "max_per_image": 1, "min_aspect_hw": 1.5, "max_area_frac": 0.5},
 "yellow_pole": {"prompts": ["yellow pole", "thin yellow stick", "yellow rod"], "threshold": 0.25, "max_per_image": 3, "min_aspect_hw": 2.0, "max_area_frac": 0.3},
 "gate": {"prompts": ["gate", "rectangular frame made of pipes", "goal post"], "threshold": 0.30, "max_per_image": 1, "min_aspect_hw": None, "max_area_frac": 0.98},
}
NAMES = list(CLASSES); FLOOR = 0.15; TT = 0.20; NMS_IOU = 0.5; PER_REC = 14; BS = 4

def nk(s): return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]
files = sorted(glob.glob(ROOT + "**/*left*.jpg", recursive=True), key=nk)
groups = defaultdict(list)
for f in files: groups[str(Path(f).parent)].append(f)
pick = []
for g in sorted(groups, key=nk):
    fs = groups[g]; idx = np.linspace(0, len(fs) - 1, min(PER_REC, len(fs))).round().astype(int)
    pick += [fs[i] for i in sorted(set(idx))]
print(f"{len(files)} left frames in {len(groups)} folders; spot-checking {len(pick)}")

dev = "cuda" if torch.cuda.is_available() else "cpu"
mid = "IDEA-Research/grounding-dino-base"
proc = AutoProcessor.from_pretrained(mid)
model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).to(dev).eval()

def nms(boxes, scores, thr):
    if not len(boxes): return []
    b = np.asarray(boxes, float); o = np.argsort(scores)[::-1]; a = (b[:,2]-b[:,0])*(b[:,3]-b[:,1]); k = []
    while len(o):
        i = o[0]; k.append(int(i))
        xx1 = np.maximum(b[i,0], b[o[1:],0]); yy1 = np.maximum(b[i,1], b[o[1:],1])
        xx2 = np.minimum(b[i,2], b[o[1:],2]); yy2 = np.minimum(b[i,3], b[o[1:],3])
        inter = np.clip(xx2-xx1, 0, None)*np.clip(yy2-yy1, 0, None)
        o = o[1:][inter/(a[i]+a[o[1:]]-inter+1e-9) <= thr]
    return k

def detect(ims):
    out = [[] for _ in ims]; sizes = [im.size[::-1] for im in ims]
    for c in NAMES:
        text = ". ".join(p.lower() for p in CLASSES[c]["prompts"]) + "."
        inp = proc(images=ims, text=[text]*len(ims), return_tensors="pt").to(dev)
        with torch.no_grad(): o = model(**inp)
        try: res = proc.post_process_grounded_object_detection(o, inp.input_ids, threshold=FLOOR, text_threshold=TT, target_sizes=sizes)
        except TypeError: res = proc.post_process_grounded_object_detection(o, inp.input_ids, box_threshold=FLOOR, text_threshold=TT, target_sizes=sizes)
        for i, r in enumerate(res):
            for b, s in zip(r["boxes"].tolist(), r["scores"].tolist()):
                out[i].append({"cls": c, "score": float(s), "box": [float(v) for v in b]})
    return out

def filt(dets, w, h):
    kept = []
    for d in dets:
        cfg = CLASSES[d["cls"]]
        if d["score"] < cfg["threshold"]: continue
        x1, y1, x2, y2 = d["box"]; bw, bh = max(x2-x1, 1e-6), max(y2-y1, 1e-6)
        if bw < 4 or bh < 4 or bw*bh/(w*h) > cfg["max_area_frac"]: continue
        if cfg["min_aspect_hw"] and bh/bw < cfg["min_aspect_hw"]: continue
        kept.append(d)
    idx = nms([d["box"] for d in kept], np.array([d["score"] for d in kept]), NMS_IOU)
    final = [kept[i] for i in idx]; res = []
    for c in NAMES:
        res += sorted([d for d in final if d["cls"] == c], key=lambda d: -d["score"])[:CLASSES[c]["max_per_image"]]
    return res

t0 = time.time(); results = []
for k in range(0, len(pick), BS):
    fs = pick[k:k+BS]; ims = [Image.open(f).convert("RGB") for f in fs]
    for f, im, d in zip(fs, ims, detect(ims)):
        results.append({"file": f, "w": im.size[0], "h": im.size[1], "raw": d, "kept": filt(d, *im.size)})
print(f"detected {len(results)} frames in {time.time()-t0:.0f}s")
json.dump(results, open(OUT / "spotcheck_detections.json", "w"))

COL = {"orange_flare": (255,140,0), "yellow_pole": (255,230,0), "gate": (0,200,255)}
try: font = ImageFont.load_default(size=28)
except Exception: font = None
thumbs = []
for r in results:
    im = Image.open(r["file"]).convert("RGB"); dr = ImageDraw.Draw(im); lw = max(3, im.size[0]//250)
    for d in r["kept"]:
        dr.rectangle(d["box"], outline=COL[d["cls"]], width=lw)
        dr.text((d["box"][0]+4, max(0, d["box"][1]-32)), f"{d['cls']} {d['score']:.2f}", fill=COL[d["cls"]], font=font)
    tag = Path(r["file"]).parent.name + "/" + Path(r["file"]).stem
    dr.rectangle([0, im.size[1]-40, im.size[0], im.size[1]], fill=(0,0,0)); dr.text((6, im.size[1]-36), tag, fill=(255,255,255), font=font)
    thumbs.append(im.resize((480, 270)))
per = 48
for s in range(0, len(thumbs), per):
    part = thumbs[s:s+per]; cols = 6; rows = (len(part)+cols-1)//cols
    sheet = Image.new("RGB", (cols*480, rows*270))
    for i, t in enumerate(part): sheet.paste(t, ((i%cols)*480, (i//cols)*270))
    sheet.save(OUT / f"spotcheck_sheet_{s//per+1}.jpg", quality=85)

cnt = Counter(d["cls"] for r in results for d in r["kept"])
empty = sum(1 for r in results if not r["kept"])
print("boxes kept per class:", dict(cnt)); print("frames with no boxes:", empty, "of", len(results))
for c in NAMES:
    sc = sorted([d["score"] for r in results for d in r["raw"] if d["cls"] == c], reverse=True)
    print(f"  {c}: raw candidates {len(sc)}, top scores {[round(x,2) for x in sc[:8]]}")
by = defaultdict(Counter)
for r in results:
    g = Path(r["file"]).parent.name; by[g]["frames"] += 1
    for d in r["kept"]: by[g][d["cls"]] += 1
for g in sorted(by, key=nk): print(" ", g, dict(by[g]))
print("sheets:", sorted(os.listdir(OUT)))
