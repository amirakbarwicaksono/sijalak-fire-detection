# convert_roboflow.py — fire-only, remap category ids
import json
from pathlib import Path

SRC = Path("dataset/set")
DST = Path("dataset/yolo")

# 1) baca categories dari train
meta = json.load(open(SRC / "train" / "_annotations.coco.json"))
all_cat = {c["id"]: c["name"] for c in meta["categories"]}
print("categories asli:", all_cat)

# 2) kelas yang DIPAKAI (dataset ini hanya 'fire')
KEEP = {"fire"}
kept_old_ids = sorted(cid for cid, name in all_cat.items() if name in KEEP)
id_map = {old: new for new, old in enumerate(kept_old_ids)}   # {1: 0}
names  = {new: all_cat[old] for old, new in id_map.items()}    # {0: 'fire'}
print("remap:", id_map, "→", names)

# 3) konversi per split
for split, out_split in (("train", "train"), ("valid", "val")):
    src_dir = SRC / split
    data = json.load(open(src_dir / "_annotations.coco.json"))
    img_by_id = {im["id"]: im for im in data["images"]}
    ann_by_img = {}
    for a in data["annotations"]:
        ann_by_img.setdefault(a["image_id"], []).append(a)

    out_img = DST / "images" / out_split
    out_lbl = DST / "labels" / out_split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    n_copied = n_empty = n_skipped = n_kept_anns = 0
    for img_id, im in img_by_id.items():
        src = src_dir / im["file_name"]
        if not src.exists():
            n_skipped += 1
            continue

        W, H = im["width"], im["height"]
        lines = []
        for a in ann_by_img.get(img_id, []):
            if a.get("iscrowd", 0):
                continue
            old_id = a["category_id"]
            if old_id not in id_map:
                continue   # skip bottle / kelas lain yang dibuang
            x, y, w, h = a["bbox"]
            xc = max(0.0, min(1.0, (x + w / 2) / W))
            yc = max(0.0, min(1.0, (y + h / 2) / H))
            nw = max(0.0, min(1.0, w / W))
            nh = max(0.0, min(1.0, h / H))
            lines.append(f"{id_map[old_id]} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
            n_kept_anns += 1

        stem = f"{out_split}_{img_id:06d}"
        ext = src.suffix.lower()
        (out_img / f"{stem}{ext}").write_bytes(src.read_bytes())
        (out_lbl / f"{stem}.txt").write_text("\n".join(lines))
        n_copied += 1
        if not lines:
            n_empty += 1

    print(f"{split:5s} → {out_split:5s}: {n_copied} imgs, "
          f"{n_kept_anns} anotasi dipakai, {n_empty} tanpa objek, "
          f"{n_skipped} skipped")

# 4) tulis data.yaml
yaml_path = DST / "data.yaml"
lines = [
    f"path: {DST.resolve()}",
    "train: images/train",
    "val: images/val",
    "names:",
]
for i, name in names.items():
    lines.append(f"  {i}: {name}")
yaml_path.write_text("\n".join(lines) + "\n")

print(f"\n✅ {yaml_path}")
print(yaml_path.read_text())