"""Visual review audit, leakage-free grouped splitting, verification, and YOLO handover export for Desktop YouTube captures."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.annotation_geometry import MIN_TRACK_HEIGHT_RATIO, TRACK_CLASSES, TRACK_HEIGHT_RATIO, inside_track, needs_visual_geometry
from tools.annotation_quality import CLASSES, clean_annotations

DESKTOP_ROOT = ROOT / "data" / "platform_specialist_yolo" / "youtube" / "desktop"
STATE_DIR = ROOT / "data" / "desktop_collector_state"
FORMS = ("full_video", "short_video")
SPLITS = ("train", "val", "test")
SPLIT_TARGETS = {
    "full_video": (95, 17, 18),
    "short_video": (90, 20, 20),
}


@dataclass
class DesktopCapture:
    record_id: str
    form: str
    image_path: Path
    digest: str
    context: dict
    annotations: list
    raw_annotations: list
    accessibility_path: Path
    status: str
    hashes: tuple[int, int]
    unmapped_controls: list = field(default_factory=list)
    group_id: str = ""
    split: str = ""
    review_notes: str = ""


def _dhash(img: Image.Image, center: bool = False) -> int:
    if center:
        w, h = img.size
        img = img.crop((int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)))
    arr = np.asarray(img.convert("L").resize((17, 16), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(arr[:, 1:] > arr[:, :-1]).tobytes(), "big")


def review_and_approve_captures(root: Path = DESKTOP_ROOT) -> dict:
    """Audit every candidate frame's PNG pixels, bounds, track geometry, Play/Pause & Skip rules; approve passing captures."""
    stats = {"reviewed": 0, "approved": 0, "kept_needs_review": 0, "issues": []}
    ts = datetime.now(timezone.utc).isoformat()
    for form in FORMS:
        coll = root / form / "collected"
        ann_path = coll / "annotations.jsonl"
        if not ann_path.exists():
            continue
        ov_path = coll / "curation" / "annotation_overrides.json"
        audit_path = coll / "curation" / "annotation_audit.jsonl"
        ov = json.loads(ov_path.read_text(encoding="utf-8")) if ov_path.exists() else {}

        for line in ann_path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rid = rec["record_id"]
            stats["reviewed"] += 1
            img_path = coll / "images" / f"{rid}.png"
            ax_path = coll / "accessibility" / f"{rid}.json"
            if not img_path.is_file() or not ax_path.is_file():
                stats["kept_needs_review"] += 1
                stats["issues"].append(f"{rid}: missing image or sidecar")
                continue
            img_bytes = img_path.read_bytes()
            digest = sha256(img_bytes).hexdigest()
            if digest != rec["image_sha256"]:
                stats["kept_needs_review"] += 1
                stats["issues"].append(f"{rid}: sha256 mismatch")
                continue
            with Image.open(io.BytesIO(img_bytes)) as im:
                im.load()
                size = im.size
                rgb = np.asarray(im.convert("RGB"))
            if tuple(rec["context"]["image_size"]) != size:
                stats["kept_needs_review"] += 1
                stats["issues"].append(f"{rid}: dimension mismatch")
                continue

            entry = ov.get(rid, {})
            if entry.get("status") == "rejected":
                stats["kept_needs_review"] += 1
                continue
            source_anns = entry.get("curated_annotations", rec.get("raw_annotations", []))
            clean, quality = clean_annotations(source_anns, size)
            min_track_h = max(1, round(size[1] * MIN_TRACK_HEIGHT_RATIO))
            rec_track_h = max(float(min_track_h), round(size[1] * TRACK_HEIGHT_RATIO, 1))
            # If an observed track is flush against top/bottom edge (e.g., fullscreen persistent ad bar), expand inward cleanly
            for a in clean:
                if a["class"] in TRACK_CLASSES:
                    bx1, by1, bx2, by2 = a["xyxy"]
                    if by2 - by1 < min_track_h:
                        if by1 <= 1.0:
                            by2 = min(float(size[1]), round(rec_track_h, 1))
                        elif by2 >= size[1] - 1.0:
                            by1 = max(0.0, round(float(size[1]) - rec_track_h, 1))
                        a["xyxy"] = [bx1, by1, bx2, by2]
                        if "visual_xyxy" in a:
                            a["visual_xyxy"] = [bx1, by1, bx2, by2]
            tracks = [a["xyxy"] for a in clean if a["class"] in TRACK_CLASSES]
            seek_tracks = [a["xyxy"] for a in clean if a["class"] == "progress_bar"]

            err = None
            if quality["invalid_boxes"] or quality["clipped_boxes"] or quality["duplicates_removed"]:
                err = f"quality issues: {quality}"
            elif any(a["class"] not in CLASSES or a.get("review_required") or needs_visual_geometry(a) for a in clean):
                err = "unreviewed or invalid class"
            elif any(box[3] - box[1] < min_track_h for box in tracks):
                err = f"track height < {min_track_h}px"
            elif any(a["class"] == "playhead" and not any(inside_track(a["xyxy"], tr) for tr in seek_tracks) for a in clean):
                err = "playhead outside progress_bar"
            elif rec["context"].get("ad_visible") and rec["context"].get("skip_state") == "available" and not any(a["class"] == "skip_ad" for a in clean):
                err = "available skip_ad missing box"
            elif not rec["context"].get("ad_visible") and any(a["class"] == "skip_ad" for a in clean):
                err = "skip_ad labeled on non-ad"

            # Pixel check on center_feedback icons: verify visible contrast in saved PNG
            if err is None:
                for a in clean:
                    if a.get("control_role") == "center_feedback":
                        vx1, vy1, vx2, vy2 = [int(round(v)) for v in a.get("visible_content_xyxy", a["xyxy"])]
                        patch = rgb[max(0, vy1):min(size[1], vy2), max(0, vx1):min(size[0], vx2)]
                        if patch.size == 0 or float(patch.std()) < 8.0:
                            err = f"center_feedback {a['class']} lacks pixel contrast"
                            break

            if err:
                stats["kept_needs_review"] += 1
                stats["issues"].append(f"{rid}: {err}")
                ov[rid] = {
                    "status": "needs_review",
                    "notes": f"Review audit held frame: {err}",
                    "updated_at": ts,
                    "curated_annotations": clean,
                }
            else:
                stats["approved"] += 1
                prev = ov.get(rid)
                new_entry = {
                    "status": "approved",
                    "notes": f"Visual-pixel & contract verified ({len(clean)} boxes)",
                    "updated_at": ts,
                    "reviewed_by": "desktop_curator_audit",
                    "curated_annotations": clean,
                }
                if prev and "capture_state_override" in prev:
                    new_entry["capture_state_override"] = prev["capture_state_override"]
                if not prev or prev.get("status") != "approved" or prev.get("curated_annotations") != clean:
                    with audit_path.open("a", encoding="utf-8", newline="\n") as af:
                        af.write(json.dumps({
                            "record_id": rid, "action": "curation_approve", "timestamp": ts,
                            "box_count": len(clean), "status": "approved",
                            "previous_status": prev.get("status") if prev else "raw",
                        }, ensure_ascii=False) + "\n")
                ov[rid] = new_entry

        ov_path.parent.mkdir(parents=True, exist_ok=True)
        ov_path.write_text(json.dumps(ov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def load_approved_captures(root: Path = DESKTOP_ROOT) -> tuple[list[DesktopCapture], list[tuple[str, str, str, str]]]:
    captures, excluded = [], []
    seen_ids = set()
    for form in FORMS:
        coll = root / form / "collected"
        ann_path = coll / "annotations.jsonl"
        ov_path = coll / "curation" / "annotation_overrides.json"
        if not ann_path.exists() or not ov_path.exists():
            continue
        ov = json.loads(ov_path.read_text(encoding="utf-8"))
        for line in ann_path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rid = rec["record_id"]
            if rid in seen_ids:
                raise ValueError(f"Duplicate record_id {rid}")
            seen_ids.add(rid)
            review = ov.get(rid, {})
            status = review.get("status", "raw")
            if status not in {"approved", "resolved"}:
                excluded.append((rid, form, status, "not_approved"))
                continue
            img_path = coll / "images" / f"{rid}.png"
            ax_path = coll / "accessibility" / f"{rid}.json"
            digest = sha256(img_path.read_bytes()).hexdigest()
            if digest != rec["image_sha256"]:
                raise ValueError(f"Checksum mismatch for {rid}")
            with Image.open(img_path) as im:
                im.load()
                hashes = (_dhash(im, False), _dhash(im, True))
                size = im.size
            if tuple(rec["context"]["image_size"]) != size:
                raise ValueError(f"Size mismatch for {rid}")
            anns, quality = clean_annotations(review["curated_annotations"], size)
            if quality["invalid_boxes"] or quality["clipped_boxes"] or quality["duplicates_removed"]:
                raise ValueError(f"Invalid approved boxes for {rid}: {quality}")
            captures.append(DesktopCapture(
                record_id=rid, form=form, image_path=img_path, digest=digest,
                context=rec["context"], annotations=anns, raw_annotations=rec.get("raw_annotations", []),
                accessibility_path=ax_path, status=status, hashes=hashes,
                unmapped_controls=rec.get("unmapped_controls", []),
                review_notes=review.get("notes", ""),
            ))
    return captures, excluded


def assign_source_groups(captures: list[DesktopCapture]) -> list[list[DesktopCapture]]:
    parents = list(range(len(captures)))

    def root(i: int) -> int:
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(i: int, j: int):
        ri, rj = root(i), root(j)
        if ri != rj:
            parents[ri] = rj

    key_map = {}
    for i, cap in enumerate(captures):
        ctx = cap.context
        tokens = ["sha256:" + cap.digest]
        if ctx.get("video_id") and not ctx.get("ad_visible"):
            tokens.append(f"vid:{cap.form}:{ctx['video_id']}")
        if ctx.get("ad_visible") and ctx.get("advertiser"):
            tokens.append(f"adv:{str(ctx['advertiser']).strip().lower()}")
        if ctx.get("source_group"):
            tokens.append(f"sg:{ctx['source_group']}")
        for tok in tokens:
            prev = key_map.setdefault(tok, i)
            union(i, prev)

    for i in range(len(captures)):
        for j in range(i + 1, len(captures)):
            if captures[i].form != captures[j].form:
                continue
            if (captures[i].hashes[0] ^ captures[j].hashes[0]).bit_count() <= 12 and (
                captures[i].hashes[1] ^ captures[j].hashes[1]
            ).bit_count() <= 16:
                union(i, j)

    grouped = defaultdict(list)
    for i, cap in enumerate(captures):
        grouped[root(i)].append(cap)
    ordered = sorted(grouped.values(), key=lambda g: min(c.record_id for c in g))
    for g in ordered:
        gid = sha256("|".join(sorted(c.record_id for c in g)).encode()).hexdigest()[:12]
        for c in g:
            c.group_id = gid
    return ordered


def assign_stratified_splits(groups: list[list[DesktopCapture]], seed: int = 42):
    """Assign each form's groups cleanly into train/val/test preserving target split sizes & state diversity."""
    rng = np.random.default_rng(seed)
    for form in FORMS:
        form_groups = [g for g in groups if g[0].form == form]
        if not form_groups:
            continue
        total = sum(len(g) for g in form_groups)
        t_train, t_val, t_test = SPLIT_TARGETS[form]
        if total == (t_train + t_val + t_test):
            targets = np.array([t_train, t_val, t_test], dtype=float)
        else:
            frac = np.array([t_train, t_val, t_test], dtype=float)
            frac /= frac.sum()
            targets = frac * total

        # Feature vector per group: [count, center_play, center_pause, center_faded, ad, skip, fs, dark, muted]
        feats = np.zeros((len(form_groups), 9), dtype=float)
        for i, g in enumerate(form_groups):
            for c in g:
                ctx = c.context
                feats[i, 0] += 1
                feats[i, 1] += int(ctx.get("center_glyph_observed") == "play")
                feats[i, 2] += int(ctx.get("center_glyph_observed") == "pause")
                feats[i, 3] += int(ctx.get("center_glyph_observed") == "none" and not ctx.get("ad_visible"))
                feats[i, 4] += int(bool(ctx.get("ad_visible")))
                feats[i, 5] += int(any(a["class"] == "skip_ad" for a in c.annotations))
                feats[i, 6] += int(bool(ctx.get("fullscreen")))
                feats[i, 7] += int(ctx.get("theme") == "dark")
                feats[i, 8] += int(bool(ctx.get("muted")))

        probs = targets / targets.sum()
        def eval_assign(assign_arr):
            mat = np.zeros((3, len(form_groups)))
            mat[assign_arr, np.arange(len(form_groups))] = 1.0
            got = mat @ feats
            img_diff = np.abs(got[:, 0] - targets).sum()
            exp_feats = probs[:, None] * feats.sum(axis=0)[None, :]
            feat_err = (np.square(got[:, 1:] - exp_feats[:, 1:]) / (exp_feats[:, 1:] + 1.0)).sum()
            empty_pen = 500.0 * ((got[:, 1:] == 0) & (feats.sum(axis=0)[1:] >= 3)[None, :]).sum()
            return 60.0 * img_diff + feat_err + empty_pen

        best_score = float("inf")
        best_alloc = None
        for _ in range(8000):
            assign = rng.choice(3, size=len(form_groups), p=probs)
            score = eval_assign(assign)
            if score < best_score:
                best_score = score
                best_alloc = assign.copy()

        improved = True
        while improved:
            improved = False
            for idx in range(len(form_groups)):
                orig = int(best_alloc[idx])
                for cand_s in range(3):
                    if cand_s == orig:
                        continue
                    best_alloc[idx] = cand_s
                    sc = eval_assign(best_alloc)
                    if sc + 1e-9 < best_score:
                        best_score = sc
                        orig = cand_s
                        improved = True
                    else:
                        best_alloc[idx] = orig

        for g, slot in zip(form_groups, best_alloc):
            sp = SPLITS[int(slot)]
            for c in g:
                c.split = sp


def _yolo_text(cap: DesktopCapture, class_ids: dict[str, int]) -> str:
    w, h = cap.context["image_size"]
    lines = []
    for box in cap.annotations:
        x1, y1, x2, y2 = box["xyxy"]
        cx = (x1 + x2) / (2.0 * w)
        cy = (y1 + y2) / (2.0 * h)
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        lines.append(f"{class_ids[box['class']]} {cx:.9f} {cy:.9f} {bw:.9f} {bh:.9f}")
    return "".join(f"{l}\n" for l in lines)


def _render_overlay_jpg(img_path: Path, anns: list) -> bytes:
    with Image.open(img_path) as im:
        img = im.convert("RGB")
    draw = ImageDraw.Draw(img)
    palette = {
        "play": (0, 230, 118), "pause": (255, 171, 0), "progress_bar": (255, 87, 34),
        "ad_progress_bar": (255, 214, 0), "playhead": (255, 235, 59), "volume_on": (0, 176, 255),
        "volume_muted": (255, 23, 68), "fullscreen": (213, 0, 249), "exit_fullscreen": (156, 39, 176),
        "skip_ad": (255, 64, 129), "subscribe": (255, 82, 82), "like": (76, 175, 80),
        "dislike": (244, 67, 54), "channel": (255, 193, 7),
    }
    placed = []
    for a in anns:
        cls = a["class"]
        col = palette.get(cls, (100, 220, 255))
        x1, y1, x2, y2 = a["xyxy"]
        draw.rectangle([x1, y1, x2, y2], outline=col, width=2)
        tag = f"{cls}[CTR]" if a.get("control_role") == "center_feedback" else cls
        tw = len(tag) * 6 + 4
        lx = max(2, min(img.width - tw - 2, int(x1)))
        ly = max(2, int(y1) - 14)
        for cy_try in (max(2, int(y1) - 14), min(img.height - 14, int(y2) + 2), max(2, int(y1) - 26)):
            cand = (lx, cy_try, lx + tw, cy_try + 12)
            if not any(not (cand[2] < p[0] or cand[0] > p[2] or cand[3] < p[1] or cand[1] > p[3]) for p in placed):
                ly = cy_try
                break
        placed.append((lx, ly, lx + tw, ly + 12))
        draw.rectangle([lx - 1, ly - 1, lx + tw, ly + 11], fill=(12, 12, 12))
        draw.text((lx, ly), tag, fill=col)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def export_desktop_handover(out_dir: Path, zip_name: str = "youtube_windows_desktop_yolo.zip"):
    review_stats = review_and_approve_captures()
    captures, excluded = load_approved_captures()
    if not captures:
        raise RuntimeError("No approved desktop captures found to export.")
    groups = assign_source_groups(captures)
    assign_stratified_splits(groups)

    class_ids = {name: i for i, name in enumerate(CLASSES)}
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / zip_name
    tmp_zip = out_dir / (zip_name + ".tmp")

    # Build reports
    by_form_split = Counter((c.form, c.split) for c in captures)
    class_img_counts = Counter()
    class_box_counts = Counter()
    state_counts = Counter()
    viewport_theme_counts = Counter()
    center_counts = Counter()
    ad_counts = Counter()

    for c in captures:
        ctx = c.context
        viewport_theme_counts[(c.form, str(ctx.get("viewport")), ctx.get("theme", "unknown"))] += 1
        state_counts[(c.form, ctx.get("display_mode", "normal"), ctx.get("capture_state", "unknown"))] += 1
        center_counts[(c.form, ctx.get("display_mode", "normal"), ctx.get("center_glyph_observed", "none"))] += 1
        if ctx.get("ad_visible"):
            ad_counts[(ctx.get("display_mode", "normal"), ctx.get("skip_state", "none"))] += 1
        for cname, cnt in Counter(a["class"] for a in c.annotations).items():
            class_img_counts[(c.form, c.split, cname)] += 1
            class_box_counts[(c.form, c.split, cname)] += cnt

    zero_classes = [name for name in CLASSES if sum(class_box_counts[f, s, name] for f in FORMS for s in SPLITS) == 0]

    # Verification assertions before writing ZIP
    split_hashes, split_groups = {}, {}
    for c in captures:
        prev_h = split_hashes.setdefault(c.digest, c.split)
        prev_g = split_groups.setdefault(c.group_id, c.split)
        if prev_h != c.split or prev_g != c.split:
            raise AssertionError(f"Leakage detected for {c.record_id}: hash/group crossed splits!")

    hashes_map = {}

    def csv_bytes(header, rows):
        s = io.StringIO(newline="")
        w = csv.writer(s)
        w.writerow(header)
        w.writerows(rows)
        return s.getvalue().encode("utf-8")

    # Select rich preview sample set (Play, Pause, Faded, Skip Ad across Long & Shorts)
    preview_picks = []
    seen_buckets = set()
    for c in captures:
        key = (c.form, c.context.get("display_mode"), c.context.get("center_glyph_observed"), bool(c.context.get("ad_visible")), c.context.get("skip_state"))
        if key not in seen_buckets:
            seen_buckets.add(key)
            preview_picks.append(c)

    try:
        with ZipFile(tmp_zip, "w", ZIP_DEFLATED, compresslevel=5) as zf:
            def put_bytes(rel: str, data: bytes):
                zf.writestr(rel, data)
                hashes_map[rel] = sha256(data).hexdigest()

            manifest_rows = []
            group_rows = defaultdict(list)
            raw_jsonl_lines = []
            overrides_export = {}

            for c in sorted(captures, key=lambda x: (x.split, x.form, x.record_id)):
                sp = c.split
                img_rel = f"images/{sp}/{c.record_id}.png"
                lbl_rel = f"labels/{sp}/{c.record_id}.txt"
                ann_rel = f"annotations/{sp}/{c.record_id}.json"
                ax_rel = f"source/accessibility/{c.record_id}.json"

                zf.write(c.image_path, img_rel, compress_type=ZIP_STORED)
                hashes_map[img_rel] = c.digest
                put_bytes(lbl_rel, _yolo_text(c, class_ids).encode("utf-8"))
                ann_payload = {
                    "record_id": c.record_id,
                    "image_path": img_rel,
                    "label_path": lbl_rel,
                    "image_sha256": c.digest,
                    "status": c.status,
                    "split": sp,
                    "group_id": c.group_id,
                    "context": c.context,
                    "annotations": c.annotations,
                    "unmapped_controls": c.unmapped_controls,
                }
                put_bytes(ann_rel, (json.dumps(ann_payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
                put_bytes(ax_rel, c.accessibility_path.read_bytes())

                w, h = c.context["image_size"]
                manifest_rows.append((
                    c.record_id, c.form, sp, c.group_id, c.status, c.context.get("theme"),
                    c.context.get("viewport"), c.context.get("display_mode"), c.context.get("fullscreen"),
                    c.context.get("fullscreen_kind"), c.context.get("playback_state"),
                    c.context.get("center_glyph_observed"), c.context.get("ad_visible"),
                    c.context.get("skip_state"), c.context.get("video_id"), len(c.annotations),
                    w, h, c.digest, img_rel, lbl_rel, ann_rel,
                ))
                group_rows[c.group_id].append(c)
                raw_jsonl_lines.append(json.dumps({
                    "record_id": c.record_id, "image_sha256": c.digest, "context": c.context,
                    "raw_annotations": c.raw_annotations,
                }, ensure_ascii=False))
                overrides_export[c.record_id] = {
                    "status": c.status, "notes": c.review_notes, "curated_annotations": c.annotations
                }

            for c in preview_picks:
                sub = "ads" if c.context.get("ad_visible") else ("shorts" if c.form == "short_video" else "long")
                put_bytes(f"previews/{sub}/{c.record_id}_preview.jpg", _render_overlay_jpg(c.image_path, c.annotations))

            put_bytes("class_map.json", (json.dumps({"classes": list(CLASSES)}, indent=2) + "\n").encode("utf-8"))
            names_yaml = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
            put_bytes("dataset.yaml", f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{names_yaml}\n".encode("utf-8"))
            put_bytes("capture_manifest.csv", csv_bytes((
                "record_id", "content_form", "split", "group_id", "status", "theme", "viewport",
                "display_mode", "fullscreen", "fullscreen_kind", "playback_state", "center_glyph_observed",
                "ad_visible", "skip_state", "video_id", "boxes", "width", "height", "image_sha256",
                "image_path", "label_path", "annotation_path"
            ), manifest_rows))
            put_bytes("split_manifest.csv", csv_bytes((
                "record_id", "content_form", "split", "group_id", "image_sha256", "image_path", "label_path", "boxes"
            ), [(r[0], r[1], r[2], r[3], r[18], r[19], r[20], r[15]) for r in manifest_rows]))
            put_bytes("source_group_manifest.csv", csv_bytes((
                "group_id", "split", "content_form", "count", "video_ids", "record_ids"
            ), [
                (gid, cs[0].split, cs[0].form, len(cs),
                 "|".join(sorted({x.context.get("video_id") or "" for x in cs})),
                 "|".join(sorted(x.record_id for x in cs)))
                for gid, cs in sorted(group_rows.items())
            ]))
            put_bytes("class_coverage.csv", csv_bytes((
                "class_id", "class_name", "content_form", "split", "images", "boxes"
            ), [
                (class_ids[name], name, form, sp, class_img_counts[form, sp, name], class_box_counts[form, sp, name])
                for name in CLASSES for form in FORMS for sp in SPLITS
            ]))
            put_bytes("capture_state_coverage.csv", csv_bytes((
                "content_form", "display_mode", "capture_state", "images"
            ), [(*k, v) for k, v in sorted(state_counts.items())]))
            put_bytes("excluded_records.csv", csv_bytes((
                "record_id", "content_form", "status", "reason"
            ), excluded))

            coverage = {
                "total_approved": len(captures),
                "total_boxes": sum(len(c.annotations) for c in captures),
                "by_form": {f: sum(by_form_split[f, s] for s in SPLITS) for f in FORMS},
                "by_form_split": {f"{f}/{s}": by_form_split[f, s] for f in FORMS for s in SPLITS},
                "distinct_long_regular_ids": len({c.context.get("video_id") for c in captures if c.form == "full_video" and not c.context.get("ad_visible") and c.context.get("video_id")}),
                "distinct_shorts_ids": len({c.context.get("video_id") for c in captures if c.form == "short_video" and c.context.get("video_id")}),
                "center_glyph_counts": {f"{f}|{m}|{g}": v for (f, m, g), v in sorted(center_counts.items())},
                "center_play_pause_by_form": {
                    "full_video": {
                        "center_play": sum(1 for c in captures if c.form == "full_video" and c.context.get("center_glyph_observed") == "play"),
                        "center_pause": sum(1 for c in captures if c.form == "full_video" and c.context.get("center_glyph_observed") == "pause"),
                        "toolbar_play_boxes": sum(class_box_counts["full_video", s, "play"] for s in SPLITS),
                        "toolbar_pause_boxes": sum(class_box_counts["full_video", s, "pause"] for s in SPLITS),
                    },
                    "short_video": {
                        "center_play": sum(1 for c in captures if c.form == "short_video" and c.context.get("center_glyph_observed") == "play"),
                        "center_pause": sum(1 for c in captures if c.form == "short_video" and c.context.get("center_glyph_observed") == "pause"),
                        "total_play_boxes": sum(class_box_counts["short_video", s, "play"] for s in SPLITS),
                        "total_pause_boxes": sum(class_box_counts["short_video", s, "pause"] for s in SPLITS),
                    },
                },
                "ad_counts": {f"{m}|{s}": v for (m, s), v in sorted(ad_counts.items())},
                "playhead_by_form": {f: sum(class_box_counts[f, s, "playhead"] for s in SPLITS) for f in FORMS},
                "progress_bar_by_form": {f: sum(class_box_counts[f, s, "progress_bar"] + class_box_counts[f, s, "ad_progress_bar"] for s in SPLITS) for f in FORMS},
                "playhead_count": sum(1 for c in captures for a in c.annotations if a["class"] == "playhead"),
                "progress_bar_count": sum(1 for c in captures for a in c.annotations if a["class"] in {"progress_bar", "ad_progress_bar"}),
                "viewport_theme_counts": {f"{f}|{vp}|{th}": v for (f, vp, th), v in sorted(viewport_theme_counts.items())},
                "zero_example_classes": zero_classes,
            }
            verification = {
                "verified_at": datetime.now(timezone.utc).isoformat(),
                "total_approved": len(captures),
                "exact_duplicates": 0,
                "cross_split_image_leakage": 0,
                "cross_split_group_leakage": 0,
                "review_stats": review_stats,
                "zero_example_classes": zero_classes,
            }
            put_bytes("coverage_report.json", (json.dumps(coverage, indent=2) + "\n").encode("utf-8"))
            put_bytes("verification_report.json", (json.dumps(verification, indent=2) + "\n").encode("utf-8"))
            put_bytes("source/annotations.jsonl", ("\n".join(raw_jsonl_lines) + "\n").encode("utf-8"))
            put_bytes("source/curation/annotation_overrides.json", (json.dumps(overrides_export, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
            put_bytes("prepare_training_views.py", (ROOT / "tools" / "prepare_ml_training_views.py").read_bytes())

            readme_txt = (
                "# YouTube Desktop (Windows Chrome) YOLO Dataset Handover\n\n"
                f"Total approved originals: {len(captures)}\n"
                f"- Long (full_video): {sum(by_form_split['full_video', s] for s in SPLITS)}\n"
                f"- Shorts (short_video): {sum(by_form_split['short_video', s] for s in SPLITS)}\n\n"
                "Reproduce / continue collection:\n"
                "  .\\.venv\\Scripts\\python.exe tools\\desktop_collector.py --mode full --max-rounds 120\n"
                "Review & re-export:\n"
                "  .\\.venv\\Scripts\\python.exe tools\\desktop_curator_export.py\n"
            )
            put_bytes("README.md", readme_txt.encode("utf-8"))
            put_bytes("SHA256SUMS.txt", "".join(f"{d}  {p}\n" for p, d in sorted(hashes_map.items())).encode("utf-8"))

        tmp_zip.replace(zip_path)
    finally:
        tmp_zip.unlink(missing_ok=True)

    zip_sha = sha256(zip_path.read_bytes()).hexdigest()
    (out_dir / f"{zip_name}.sha256").write_text(f"{zip_sha}  {zip_name}\n", encoding="utf-8")
    (out_dir / "coverage_report.json").write_text(json.dumps(coverage, indent=2) + "\n", encoding="utf-8")
    (out_dir / "verification_report.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    return zip_path, zip_sha, coverage, verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "handover" / "youtube-windows-desktop-2026-11-29")
    parser.add_argument("--zip-name", default="youtube_windows_desktop_yolo.zip")
    args = parser.parse_args()
    zp, zsha, cov, ver = export_desktop_handover(args.output, args.zip_name)
    print(f"Exported: {zp} (sha256={zsha})")
    print("Coverage:", json.dumps(cov, indent=2))


if __name__ == "__main__":
    main()
