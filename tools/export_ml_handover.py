"""Build self-contained YOLO handovers from reviewed dashboard captures."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
import csv
import io
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from PIL import Image

from tools.annotation_quality import CLASSES, clean_annotations, needs_visual_geometry


FORMS = ("full_video", "short_video")
SPLITS = ("train", "val", "test")
AD_CLASSES = {"skip_ad", "visit_advertiser", "ad_info", "ad_more_options", "ad_cta", "ad_progress_bar"}


@dataclass
class Capture:
    record_id: str
    form: str
    image: Path
    digest: str
    context: dict
    status: str
    annotations: list
    raw_annotations: list
    ad: bool
    keys: dict
    hashes: tuple
    group: str = ""
    split: str = "group_review"
    source_review: dict = field(default_factory=dict)
    review_metadata: dict = field(default_factory=dict)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def json_line(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def key_text(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    value = re.split(r",\s*(?:[\d,.]+\s*[kmb]?|no)\s+(?:views|watching)\b", value, maxsplit=1)[0]
    return " ".join(re.findall(r"[^\W_]+", value))


def sidecar_keys(nodes, form, ad):
    """Find the active video title and advertiser using known app layouts."""
    labels = defaultdict(list)
    for node in nodes:
        if node.get("label"):
            labels[node.get("identifier")].append(node["label"])

    if form == "short_video":
        titles = labels["eml.shorts-video-title-new"]
    else:
        titles = list(labels["id.player.overlay.video_heading_view"])
        channel = next((i for i, node in enumerate(nodes)
                        if node.get("identifier") == "id.ui.compact_channel_bar"), None)
        if channel is not None:
            inline = [node["label"] for node in nodes[max(0, channel - 8):channel]
                      if node.get("element_type") == 9 and not node.get("identifier") and node.get("label")
                      and len(key_text(node["label"])) >= 4]
            if len(set(inline)) == 1:
                titles.extend(inline[:1])
        if not titles:
            titles = [node["label"] for node in nodes if node.get("element_type") == 9
                      and re.search(r",\s*(?:[\d,.]+\s*[kmb]?|no)\s+(?:views|watching)\b",
                                    node.get("label") or "", re.I)][:1]

    keys = {"title:" + name: "accessibility_title" for title in titles if (name := key_text(title))}
    if ad:
        names = list(labels["eml.ad_panel_header"])
        for label in labels["id.ui.ad.instream.cta"]:
            match = re.match(r"Sponsored,\s*(.+),\s*[^,]+$", label, re.I)
            if match:
                names.append(match[1])
        for label in labels["eml.banner_text_icon"]:
            if "," in label:
                names.append(label.rsplit(",", 1)[0])
        for name in names:
            if (name := key_text(name)) and name not in {"sponsored", "advertisement", "ad"}:
                keys["ad:" + name] = "advertiser"
    elif form == "full_video":
        for label in labels["id.timestamp.toggle.view"]:
            if match := re.search(r"elapsed of (.+)", label, re.I):
                duration = key_text(match[1])
                if duration:
                    keys["duration:" + duration] = "matching_duration"
    return keys


def difference_hash(image):
    sample = np.asarray(image.convert("L").resize((17, 16), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(sample[:, 1:] > sample[:, :-1]).tobytes(), "big")


def image_hashes(image):
    w, h = image.size
    middle = image.crop((int(w * .15), int(h * .15), int(w * .83), int(h * .80)))
    return difference_hash(image), difference_hash(middle)


def read_captures(root):
    captures, excluded = [], []
    ids = set()
    for form in FORMS:
        directory = root / form / "collected"
        overrides = read_json(directory / "curation" / "annotation_overrides.json")
        source = (directory / "annotations.jsonl").read_text(encoding="utf-8-sig")
        for line in source.split("\n"):
            if not line.strip():
                continue
            raw = json.loads(line)
            rid = raw["record_id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", rid) or rid in ids:
                raise ValueError(f"Invalid or duplicate record ID {rid!r}")
            ids.add(rid)
            review = overrides.get(rid, {})
            status = review.get("status", "raw")
            if status not in {"approved", "resolved"}:
                excluded.append((rid, form, status, "not_approved_or_resolved"))
                continue

            image_path = directory / "images" / f"{rid}.png"
            image_bytes = image_path.read_bytes()
            digest = sha256(image_bytes).hexdigest()
            if digest != raw["image_sha256"]:
                raise ValueError(f"Image checksum differs for {rid}")
            with Image.open(io.BytesIO(image_bytes)) as image:
                image.load()
                hashes = image_hashes(image)
                size = image.size
            if tuple(raw["context"]["image_size"]) != size:
                raise ValueError(f"Image dimensions differ for {rid}")
            annotations, quality = clean_annotations(review["curated_annotations"], size)
            if (any(quality[field] for field in ("invalid_boxes", "clipped_boxes", "duplicates_removed"))
                    or any(box["class"] not in CLASSES or box.get("review_required") or needs_visual_geometry(box)
                           for box in annotations)):
                raise ValueError(f"Annotation validation failed for {rid}: {quality}")
            sidecar = read_json(directory / "accessibility" / f"{rid}.json")
            if sidecar.get("record_id") != rid or sidecar.get("image_sha256") != digest:
                raise ValueError(f"Accessibility metadata does not match {rid}")
            nodes = sidecar["elements"]
            ad = any(box["class"] in AD_CLASSES for box in annotations) or any(
                node.get("identifier") == "id.player.ad_info.button" and node.get("visible") is True for node in nodes)
            context = {key: raw["context"][key] for key in ("environment", "platform", "device", "orientation",
                       "theme", "layout_family", "image_size", "capture_state") if key in raw["context"]}
            context["content_form"] = form
            if state := review.get("capture_state_override"):
                context["original_capture_state"] = context.get("capture_state")
                context["capture_state"] = state
            captures.append(Capture(rid, form, image_path, digest, context, status, annotations,
                                    raw.get("raw_annotations", []), ad, sidecar_keys(nodes, form, ad), hashes,
                                    review_metadata={key: review[key] for key in
                                                     ("notes", "updated_at") if key in review}))
    return captures, excluded


def apply_source_review(captures, review):
    """Add screenshot-verified grouping evidence without editing capture records."""
    by_id = {capture.record_id: capture for capture in captures}
    aliases = {}
    for canonical, variants in review.get("advertiser_aliases", {}).items():
        for variant in [canonical, *variants]:
            aliases["ad:" + key_text(variant)] = "ad:" + key_text(canonical)
    for rid, evidence in review.get("records", {}).items():
        if rid not in by_id:
            raise ValueError(f"Source review refers to missing reviewed capture {rid}")
        capture = by_id[rid]
        if evidence.get("image_sha256") != capture.digest:
            raise ValueError(f"Source review image checksum differs for {rid}")
        if title := evidence.get("video_title"):
            capture.keys["title:" + key_text(title)] = "screenshot_title"
        for advertiser in evidence.get("advertisers", []):
            capture.keys["ad:" + key_text(advertiser)] = "screenshot_advertiser"
            capture.ad = True
        capture.source_review = evidence
    for capture in captures:
        capture.keys = {aliases.get(key, key): value for key, value in capture.keys.items()}


def group_captures(captures):
    parents = list(range(len(captures)))

    def root(index):
        while index != parents[index]:
            index = parents[index]
        return index

    keys = {}
    for i, capture in enumerate(captures):
        for token in (*capture.keys, "sha256:" + capture.digest):
            previous = keys.setdefault(token, i)
            parents[root(i)] = root(previous)
    for (i, first), (j, second) in combinations(enumerate(captures), 2):
        if (first.hashes[0] ^ second.hashes[0]).bit_count() <= 14 and (first.hashes[1] ^ second.hashes[1]).bit_count() <= 18:
            parents[root(i)] = root(j)

    groups = defaultdict(list)
    for i, capture in enumerate(captures):
        groups[root(i)].append(capture)
    ordered = sorted(groups.values(), key=lambda group: min(capture.record_id for capture in group))
    for group in ordered:
        token = "|".join(sorted(capture.record_id for capture in group))
        group_id = sha256(token.encode()).hexdigest()[:12]
        for capture in group:
            capture.group = group_id
    return ordered


def choose_splits(groups, classes, *, seed=42, previous=None):
    """Search deterministically for a grouped 70/15/15 split with class coverage."""
    eligible = []
    for group in groups:
        identified = [capture for capture in group if (
            any(key.startswith("ad:") for key in capture.keys) if capture.ad else bool(capture.keys))]
        if identified:
            eligible.append(identified)
    if len(eligible) < 3:
        raise ValueError("Not enough source groups for distinct train, validation and test sets")
    labels = np.zeros((len(eligible), len(FORMS) * len(classes)), dtype=np.float64)
    states = sorted({str(capture.context.get("capture_state") or "unknown") for group in eligible for capture in group})
    strata_width = 6 + len(states)
    strata = np.zeros((len(eligible), len(FORMS) * strata_width), dtype=np.float64)
    class_ids = {name: i for i, name in enumerate(classes)}
    for i, group in enumerate(eligible):
        for capture in group:
            j = FORMS.index(capture.form)
            offset = strata_width * j
            strata[i, offset] += 1
            strata[i, offset + (1 if capture.context.get("orientation") == "portrait" else 2)] += 1
            strata[i, offset + (3 if capture.ad else 4)] += 1
            strata[i, offset + 6 + states.index(str(capture.context.get("capture_state") or "unknown"))] += 1
            for name in {box["class"] for box in capture.annotations}:
                labels[i, j * len(classes) + class_ids[name]] += 1
            strata[i, offset + 5] += any(box["class"] == "playhead" for box in capture.annotations)

    group_support = (labels > 0).sum(axis=0)
    fractions = np.array([.70, .15, .15])
    strata_target = fractions[:, None] * strata.sum(axis=0)
    label_target = fractions[:, None] * labels.sum(axis=0)
    rng = np.random.default_rng(seed)
    fixed = {}
    previous = previous or {}
    for i, group in enumerate(eligible):
        prior_slots = {previous.get(capture.record_id) for capture in group} & set(SPLITS)
        if prior_slots:
            # Preserve assignments, giving training precedence when new evidence merges splits.
            fixed[i] = next(slot for slot in range(3) if SPLITS[slot] in prior_slots)
    best_score = float("inf")
    best = None
    for _ in range(35):
        samples = rng.choice(3, (1024, len(eligible)), p=fractions)
        for column, slot in fixed.items():
            samples[:, column] = slot
        allocations = (samples[:, None, :] == np.arange(3)[None, :, None]).astype(float)
        strata_counts = allocations @ strata
        label_counts = allocations @ labels
        scores = (np.square(strata_counts - strata_target) / (strata_target + 2)).sum(axis=(1, 2))
        scores += .10 * (np.square(label_counts - label_target) / (label_target + 2)).sum(axis=(1, 2))
        scores += 50 * ((label_counts[:, 0] == 0) & (group_support > 0)).sum(axis=1)
        scores += 5 * ((label_counts[:, 1:] == 0) & (group_support >= 3)).sum(axis=(1, 2))
        scores += 2000 * (strata_counts[:, :, ::strata_width] == 0).sum(axis=(1, 2))
        pick = scores.argmin()
        if scores[pick] < best_score:
            best_score = scores[pick]
            best = samples[pick]
    for group, slot in zip(eligible, best):
        for capture in group:
            capture.split = SPLITS[slot]


def csv_text(header, rows):
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue()


def dataset_yaml(classes, test="images/test"):
    # Ultralytics resolves a local YAML's relative split paths from its directory.
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(classes))
    return f"train: images/train\nval: images/val\ntest: {test}\nnames:\n{names}\n"


def yolo_labels(capture, class_ids):
    width, height = capture.context["image_size"]
    lines = []
    for box in capture.annotations:
        x1, y1, x2, y2 = box["xyxy"]
        normalized = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                      (x2 - x1) / width, (y2 - y1) / height)
        lines.append(f'{class_ids[box["class"]]} ' + " ".join(f"{value:.9f}" for value in normalized))
    return "".join(f"{line}\n" for line in lines)


def portable_boxes(boxes):
    fields = ("class", "xyxy", "visual_xyxy", "interaction_xyxy", "geometry_source", "geometry_policy",
              "visible_content_xyxy", "geometry_policy_version", "geometry_reviewed", "source",
              "autoplay_state", "reviewed_by", "reviewed_at")
    return [{key: box[key] for key in fields if key in box} for box in boxes]


def readme(title, captures, excluded, formats):
    counts = Counter((capture.form, capture.split) for capture in captures)
    breakdown = "\n".join(
        f"  {form:<12} " + " ".join(f"{slot}={counts[form, slot]}" for slot in (*SPLITS, "group_review"))
        for form in formats
    )
    slices = ""
    if len(formats) > 1:
        slices = """
For comparable results, evaluate the combined checkpoint on each test slice:
  yolo detect val model=runs/detect/media_controls/weights/best.pt data=dataset_test_long.yaml split=test imgsz=960
  yolo detect val model=runs/detect/media_controls/weights/best.pt data=dataset_test_shorts.yaml split=test imgsz=960
The long-only ZIP uses the exact same long-video test images and class IDs.
"""
    return f"""{title}
YouTube for iPad | Object detection | November 2026

Extract the whole ZIP into its own folder and open a terminal in that folder.
The images are the original PNGs. YOLO labels use the approved and resolved
dashboard boxes in normalized center-x, center-y, width, height format.
For the planned separate controls and seek detectors, read TRAINING_TASKS.txt
and run prepare_training_views.py first. The 43-class example below is a
single-detector baseline, not a completed training run.

Split counts
{breakdown}
  Reviewed captures in this archive: {len(captures)}
  Reviewed boxes in this archive: {sum(len(capture.annotations) for capture in captures)}
  Unreviewed records excluded: {len(excluded)}

Train, validate and test
1. In a Python environment with PyTorch for your machine, install Ultralytics:
     python -m pip install ultralytics
2. Train a baseline using this dataset:
     yolo detect train data=dataset.yaml model=yolo11n.pt imgsz=960 epochs=80 batch=8 seed=42 name=media_controls fliplr=0 flipud=0 mosaic=0 mixup=0 degrees=0 scale=0.15 translate=0.05
   Use a fresh run name or the checkpoint path reported after training.
   Lower batch size if GPU memory is limited. Keep directional icons oriented
   and preserve small glyphs when tuning image size or augmentations.
3. Tune and choose checkpoints using the validation split:
     yolo detect val model=runs/detect/media_controls/weights/best.pt data=dataset.yaml split=val imgsz=960
4. Freeze the checkpoint and thresholds, then run the held-out test:
     yolo detect val model=runs/detect/media_controls/weights/best.pt data=dataset.yaml split=test imgsz=960
{slices}
Report mAP50-95, mAP50, precision, recall and per-class image and box support.
Use split_manifest.csv to inspect orientation, ads, and effective capture states.
Review small icons at native resolution. Include examples of missed detections,
extra boxes on text/counts, and confusion between complementary control states.
Treat classes with zero test examples as unmeasured and low-support metrics as
provisional. This capture set covers YouTube on iPad only. There is no separate
device or app holdout and no verified set of fully negative frames.

Grouping and files
- Whole groups stay in one split. Grouping uses accessible or reviewed video
  titles, advertiser text, matching long-video durations, and image similarity.
  Original video IDs were unavailable. These signals reduce overlap, and
  undiscovered repeat views of the same video may still cross splits.
- Reviewed captures with incomplete source identity are in images/group_review
  and labels/group_review. If you establish a capture's source later, honor any
  assigned split for its group and check for overlap with known sources.
  dataset.yaml includes only train, val and test.
- source/source_review.json, when present, records screenshot-verified titles,
  advertisers and grouping aliases. Source IDs remain unknown where indicated.
  Advertiser grouping is conservative across different creatives for a brand.
- dataset.yaml has the 43 dashboard class IDs in their original order, shared
  across all packages. class_coverage.csv counts images and boxes per class,
  split and format, including classes with zero examples.
- split_manifest.csv links each image, label, group, checksum and capture state.
  Capture states are metadata. Use the visible reviewed boxes as detection truth.
- source/annotations.jsonl contains a portable copy of the raw record data.
  source/curation/annotation_overrides.json contains the effective reviewed
  boxes in original pixel xyxy coordinates. Paths are relative to this ZIP root.
  Train using labels/, which was converted from the reviewed boxes.
- excluded_records.csv lists captures held out of these splits and why.
  Unreviewed screenshots and device-specific accessibility trees are omitted.
- SHA256SUMS.txt lists the checksum of each other file in this archive.

Ultralytics reference
  https://docs.ultralytics.com/datasets/detect/
  https://docs.ultralytics.com/modes/train/
  https://docs.ultralytics.com/modes/val/
"""


def training_tasks():
    return """TRAINING TASKS

1. Prepare the data views after extracting this archive:
     python prepare_training_views.py
   Preparation uses only the Python standard library. It verifies image
   checksums, labels, and split isolation before creating training_views/.
   It uses hardlinks where supported, falling back to copies. Treat linked
   PNGs as immutable. Pass --copy-images for independent copies instead.
   Existing output directories are refused to avoid overwriting data.

2. Train two separate object detectors:
   - Controls: training_views/controls/dataset.yaml (40 classes).
   - Seek: training_views/seek/dataset.yaml (3 classes: progress_bar,
     playhead, ad_progress_bar, in canonical filtered order).
   The local class IDs are remapped. Each view includes class_map.json
   linking every output ID to the original 43-class dashboard ID. Use
   these mappings when combining predictions inside the app.
   Both tasks retain EVERY eligible image and its original split.
   Empty labels are intentional negatives for that particular task.
   Do not drop images with no visible playhead from seek training.

3. Optional Long/Shorts classifier:
   training_views/content_form/{train,val,test}/{long,shorts}/.
   Use the combined archive for this task; a single-form archive has
   only one class. These labels describe the host YouTube player form,
   including ad layouts, not video duration or pixel aspect ratio.
   This iPad-only set cannot validate a universal cross-platform classifier.

4. Evaluation and deployment:
   Preserve the supplied group split for ALL tasks. Choose checkpoint,
   confidence thresholds and postprocessing on validation data. Evaluate
   the frozen result once on held-out test images, including Long/Shorts,
   portrait/landscape, ads/non-ads and small-glyph slices. Record classes
   with zero support as unmeasured; do not report them as perfect.
   Keep directional icons oriented during augmentation. Preserve track
   detail; resizing alone can erase very thin progress bars.
   Benchmark a separate seek detector against the 43-class baseline.
   Two detectors are an experiment, not a guarantee of better accuracy.
   Export selected checkpoints to ONNX and TFLite as deployment artifacts,
   then compare output boxes/classes and accuracy against the source model
   on the same validation/test images. Use TRAIN images only for any INT8
   representative calibration. Measure latency and stability on the target
   devices; this handover contains data, not trained model binaries.
   Temporal smoothing must not preserve a control after it disappears.
   No training prompt or dataset can guarantee zero false detections.

5. Annotation and state interpretation:
   Tight icon glyph boxes use about 18% padding on each side; counts,
   adjacent labels and circular tap backgrounds are excluded. Subscribe
   covers the full visible button. Skip-ad includes visible text and glyph.
   Progress boxes span the visible track, centered vertically, with a
   screenshot-relative height. Playheads exist only when visibly present.
   Review notes and original/effective capture states are retained in source/.
   Shorts center overlays may be transient tap feedback, so a visible
   Play/Pause glyph is not a reliable standalone playback-state label.
   In the eleven additional Shorts, seven have Play and four have Pause;
   none is a new faded-overlay example. Their original declared state was
   retained. Do not fabricate missing classes or treat declared states as
   evidence that a glyph is visible. Inspect class_coverage.csv and
   capture_mix.csv before making balance or generalization claims.
"""


def write_bundle(destination, title, captures, excluded, formats, classes, *, source_review=None, previous=None):
    captures = sorted((capture for capture in captures if capture.form in formats),
                      key=lambda capture: (capture.split, capture.record_id))
    excluded = [row for row in excluded if row[1] in formats]
    class_ids = {name: index for index, name in enumerate(classes)}
    archive_hashes = {}
    manifest, records, overrides = [], [], {}
    counts = Counter()
    box_counts = Counter()
    image_counts = Counter()
    test_images = defaultdict(list)
    groups = defaultdict(set)
    capture_mix = Counter()
    pending = destination.with_suffix(".tmp")
    try:
        with ZipFile(pending, "w", ZIP_DEFLATED, compresslevel=5) as archive:
            def add_text(path, content):
                data = content.encode("utf-8")
                archive.writestr(path, data)
                archive_hashes[path] = sha256(data).hexdigest()

            for capture in captures:
                rid, form, slot = capture.record_id, capture.form, capture.split
                image_path = f"images/{slot}/{rid}.png"
                label_path = f"labels/{slot}/{rid}.txt"
                archive.write(capture.image, image_path, compress_type=ZIP_STORED)
                archive_hashes[image_path] = capture.digest
                add_text(label_path, yolo_labels(capture, class_ids))
                counts[form, slot] += 1
                groups[form, slot].add(capture.group)
                orientation = capture.context.get("orientation")
                state = capture.context.get("capture_state")
                capture_mix[form, slot, orientation, state, capture.ad] += 1
                for name, count in Counter(box["class"] for box in capture.annotations).items():
                    box_counts[form, slot, name] += count
                    image_counts[form, slot, name] += 1
                width, height = capture.context["image_size"]
                manifest.append((rid, form, slot, capture.group, ";".join(sorted(set(capture.keys.values()))),
                                 capture.status, orientation, state, capture.ad, width, height,
                                 len(capture.annotations), capture.digest, image_path, label_path))
                records.append(json_line({
                    "record_id": rid, "canonical_source": image_path, "image_sha256": capture.digest,
                    "context": capture.context,
                    "raw_annotations": portable_boxes(capture.raw_annotations),
                    "raw_annotation_summary": dict(Counter(box["class"] for box in capture.raw_annotations)),
                }))
                review = {**capture.review_metadata, "status": capture.status,
                          "curated_annotations": portable_boxes(capture.annotations)}
                if "original_capture_state" in capture.context:
                    review["capture_state_override"] = state
                overrides[rid] = review
                if slot == "test":
                    test_images[form].append(f"./{image_path}")

            add_text("dataset.yaml", dataset_yaml(classes))
            add_text("class_map.json", json.dumps({"classes": list(classes)}, indent=2) + "\n")
            add_text("prepare_training_views.py",
                     Path(__file__).with_name("prepare_ml_training_views.py").read_text(encoding="utf-8"))
            add_text("TRAINING_TASKS.txt", training_tasks())
            if len(formats) > 1:
                for form, name in zip(FORMS, ("long", "shorts")):
                    test_list = f"test_{name}.txt"
                    add_text(test_list, "\n".join(test_images[form]) + "\n")
                    add_text(f"dataset_test_{name}.yaml", dataset_yaml(classes, test=test_list))
            add_text("README.txt", readme(title, captures, excluded, formats))
            add_text("split_manifest.csv", csv_text(
                ("record_id", "content_form", "split", "group_id", "group_evidence", "curation_status",
                 "orientation", "capture_state", "ad_visible", "width", "height", "boxes", "image_sha256",
                 "image_path", "label_path"), manifest))
            add_text("class_coverage.csv", csv_text(
                ("class_id", "class_name", "content_form", "split", "images", "boxes"),
                ((class_ids[name], name, form, slot, image_counts[form, slot, name], box_counts[form, slot, name])
                 for name in classes for form in formats for slot in (*SPLITS, "group_review"))))
            add_text("capture_mix.csv", csv_text(
                ("content_form", "split", "orientation", "capture_state", "ad_visible", "images"),
                ((*key, value) for key, value in sorted(capture_mix.items()))))
            group_review = [(c.record_id, c.form, c.status, "source_identity_incomplete")
                            for c in captures if c.split == "group_review"]
            add_text("excluded_records.csv", csv_text(
                ("record_id", "content_form", "curation_status", "reason"), excluded + group_review))
            add_text("source/annotations.jsonl", "\n".join(records) + "\n")
            add_text("source/curation/annotation_overrides.json",
                     json.dumps(overrides, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
            if source_review:
                review_ids = {capture.record_id for capture in captures}
                archive_review = {**source_review, "records": {
                    rid: evidence for rid, evidence in source_review.get("records", {}).items() if rid in review_ids}}
                add_text("source/source_review.json", json.dumps(archive_review, ensure_ascii=False, indent=2) + "\n")
                add_text("source_review.csv", csv_text(
                    ("record_id", "video_title", "video_channel", "advertisers", "identity_status",
                     "evidence", "notes", "group_id", "split"),
                    ((c.record_id, c.source_review.get("video_title", ""),
                      c.source_review.get("video_channel", ""),
                      " | ".join(c.source_review.get("advertisers", [])),
                      c.source_review.get("identity_status", ""), c.source_review.get("evidence", ""),
                      c.source_review.get("notes", ""), c.group, c.split)
                     for c in captures if c.source_review)))
            if previous:
                add_text("split_changes.csv", csv_text(
                    ("record_id", "content_form", "previous_split", "split", "group_id"),
                    ((c.record_id, c.form, previous[c.record_id], c.split, c.group)
                     for c in captures if c.record_id in previous and previous[c.record_id] != c.split)))
            summary = {
                "title": title,
                "reviewed_images": len(captures),
                "reviewed_boxes": sum(len(c.annotations) for c in captures),
                "unreviewed_excluded": len(excluded),
                "split_seed": 42,
                "by_format": {form: {slot: {"images": counts[form, slot], "groups": len(groups[form, slot]),
                                            "boxes": sum(box_counts[form, slot, name] for name in classes)}
                                       for slot in (*SPLITS, "group_review")} for form in formats},
            }
            add_text("summary.json", json.dumps(summary, indent=2) + "\n")
            archive.writestr("SHA256SUMS.txt", "".join(f"{digest}  {path}\n"
                                                      for path, digest in sorted(archive_hashes.items())))
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)
    print(f"{destination.name}: {json_line(summary)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/platform_specialist_yolo/youtube/tablet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-review", type=Path)
    parser.add_argument("--previous-handover", type=Path)
    args = parser.parse_args()
    outputs = [
        ("youtube_ipad_long_yolo.zip", "YouTube iPad long-video training handover", FORMS[:1]),
        ("youtube_ipad_shorts_yolo.zip", "YouTube iPad Shorts training handover", FORMS[1:]),
        ("youtube_ipad_long_and_shorts_yolo.zip", "YouTube iPad long-video and Shorts training handover", FORMS),
    ]
    for filename, _, _ in outputs:
        if (args.output / filename).exists():
            parser.error(f"{args.output / filename} already exists. Choose a new output directory.")
    print("Reading and validating reviewed screenshots…", flush=True)
    captures, excluded = read_captures(args.source)
    source_review = read_json(args.source_review) if args.source_review else None
    if source_review:
        apply_source_review(captures, source_review)
    previous = {}
    if args.previous_handover:
        with ZipFile(args.previous_handover) as archive:
            previous = {row["record_id"]: row["split"] for row in csv.DictReader(
                io.StringIO(archive.read("split_manifest.csv").decode("utf-8")))}
    groups = group_captures(captures)
    choose_splits(groups, CLASSES, previous=previous)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, title, formats in outputs:
        write_bundle(args.output / filename, title, captures, excluded, formats, CLASSES,
                     source_review=source_review, previous=previous)


if __name__ == "__main__":
    main()

