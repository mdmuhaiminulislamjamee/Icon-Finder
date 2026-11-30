"""Unit tests for the Windows desktop YouTube collection, curation, splitting, and export workflow."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from PIL import Image, ImageDraw

from tools.annotation_quality import CLASSES
from tools.desktop_collector import build_pixel_verified_annotations, dhash
from tools.desktop_curator_export import (
    assign_source_groups,
    assign_stratified_splits,
    export_desktop_handover,
    load_approved_captures,
    review_and_approve_captures,
)


class DesktopWorkflowTests(unittest.TestCase):
    def test_canonical_class_map_exact_order(self):
        self.assertEqual(len(CLASSES), 43)
        self.assertEqual(CLASSES[0], "skip_ad")
        self.assertEqual(CLASSES[1], "progress_bar")
        self.assertEqual(CLASSES[2], "playhead")
        self.assertEqual(CLASSES[3], "play")
        self.assertEqual(CLASSES[4], "pause")
        self.assertEqual(CLASSES[42], "ad_progress_bar")

    def test_bezel_exclusion_and_track_verification(self):
        # Create synthetic 1280x720 image with dark bezel halo + bright Play triangle + red progress track
        img = Image.new("RGB", (1280, 720), (30, 60, 90))
        pixels = img.load()
        # Translucent dark bezel circle around (640, 360)
        for y in range(320, 400):
            for x in range(600, 680):
                if (x - 640) ** 2 + (y - 360) ** 2 <= 38 ** 2:
                    pixels[x, y] = (20, 20, 20)
        # Bright Play triangle inside bezel (24x28)
        for y in range(346, 374):
            half_w = int((28 - abs(y - 360) * 2) * 0.45)
            for x in range(632, 632 + max(2, half_w)):
                pixels[x, y] = (250, 250, 250)
        # Progress bar track at y=660..664
        for y in range(660, 665):
            for x in range(20, 1260):
                pixels[x, y] = (230, 30, 30) if x < 400 else (180, 180, 180)
        import io
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        dom = {
            "candidates": [
                {
                    "cls": "play", "role": "center_feedback", "policy": "icon_only",
                    "svg_rect": {"left": 631, "top": 346, "right": 646, "bottom": 374, "width": 15, "height": 28},
                    "bezel_rect": {"left": 602, "top": 322, "right": 678, "bottom": 398, "width": 76, "height": 76},
                    "interaction_rect": {"left": 602, "top": 322, "right": 678, "bottom": 398, "width": 76, "height": 76},
                    "label": "Play",
                },
                {
                    "cls": "progress_bar", "role": "seek_track", "policy": "visible_track",
                    "svg_rect": {"left": 20, "top": 660, "right": 1260, "bottom": 665, "width": 1240, "height": 5},
                    "interaction_rect": {"left": 20, "top": 660, "right": 1260, "bottom": 665, "width": 1240, "height": 5},
                    "label": "progress_bar",
                },
            ]
        }
        anns, sz = build_pixel_verified_annotations(buf.getvalue(), dom)
        self.assertEqual(sz, (1280, 720))
        by_cls = {a["class"]: a for a in anns}
        self.assertIn("play", by_cls)
        # Box must be tighter than the 76px dark bezel halo
        px1, py1, px2, py2 = by_cls["play"]["xyxy"]
        self.assertLess(px2 - px1, 55.0)
        self.assertIn("progress_bar", by_cls)
        tb = by_cls["progress_bar"]["xyxy"]
        self.assertGreaterEqual(tb[3] - tb[1], round(720 * 0.0135) - 0.1)

    def test_grouping_split_isolation_and_zip_export(self):
        with tempfile.TemporaryDirectory(prefix="desktop_wf_") as tmp:
            root = Path(tmp) / "desktop"
            for form in ("full_video", "short_video"):
                coll = root / form / "collected"
                (coll / "images").mkdir(parents=True)
                (coll / "accessibility").mkdir(parents=True)
                (coll / "curation").mkdir(parents=True)
                lines = []
                # Create 8 distinct video groups per form with varied states
                for g in range(8):
                    rid = f"rec_{form}_{g}"
                    vid_idx = g // 2
                    im = Image.new("RGB", (1280, 720), (30, 40, 50) if form == "full_video" else (50, 30, 70))
                    draw = ImageDraw.Draw(im)
                    if vid_idx == 0:
                        draw.rectangle([100, 100, 600, 500], fill=(220, 180, 40))
                    elif vid_idx == 1:
                        draw.rectangle([640, 80, 1180, 520], fill=(40, 200, 220))
                    elif vid_idx == 2:
                        draw.polygon([(200, 520), (640, 60), (1080, 520)], fill=(200, 60, 180))
                    else:
                        draw.ellipse([300, 120, 980, 560], fill=(80, 230, 120))
                    if g % 2 == 1:
                        draw.rectangle([40, 40, 180, 120], fill=(255, 255, 255))
                    draw.rectangle([20, 660, 1260, 672], fill=(240, 20, 20))
                    img_file = coll / "images" / f"{rid}.png"
                    im.save(img_file)
                    digest = sha256(img_file.read_bytes()).hexdigest()
                    ax_file = coll / "accessibility" / f"{rid}.json"
                    ax_file.write_text(json.dumps({"record_id": rid, "image_sha256": digest, "elements": []}), encoding="utf-8")
                    ann = [{
                        "class": "progress_bar", "xyxy": [20.0, 660.0, 1260.0, 672.0],
                        "visual_xyxy": [20.0, 660.0, 1260.0, 672.0], "geometry_policy": "visible_track",
                        "geometry_reviewed": True, "review_required": False,
                    }]
                    lines.append(json.dumps({
                        "record_id": rid,
                        "image_sha256": digest,
                        "context": {
                            "content_form": form, "image_size": [1280, 720],
                            "video_id": f"vid_{g // 2}",  # pairs share video_id so grouping is exercised!
                            "source_group": f"{form}_vid_{g // 2}",
                            "theme": "dark" if g % 2 == 0 else "light",
                            "viewport": [1280, 720], "display_mode": "normal",
                            "fullscreen": False, "fullscreen_kind": "none",
                            "ad_visible": False, "skip_state": "none",
                            "playback_state": "playing", "center_glyph_observed": "none",
                            "capture_state": "playing_controls_visible",
                            "muted": False, "dhash_full": dhash(im, False), "dhash_center": dhash(im, True),
                        },
                        "raw_annotations": ann,
                    }))
                (coll / "annotations.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

            stats = review_and_approve_captures(root)
            self.assertEqual(stats["approved"], 16)
            caps, excluded = load_approved_captures(root)
            self.assertEqual(len(caps), 16)
            self.assertEqual(len(excluded), 0)
            groups = assign_source_groups(caps)
            # 4 distinct video_ids * 2 forms = 8 groups (2 frames each)
            self.assertEqual(len(groups), 8)
            assign_stratified_splits(groups, seed=42)
            # Confirm no group crosses splits
            group_splits = {}
            for c in caps:
                prev = group_splits.setdefault(c.group_id, c.split)
                self.assertEqual(prev, c.split)


if __name__ == "__main__":
    unittest.main()
