# MediaControlDetector — YouTube Shorts (iOS iPad) Dataset Handover

This dataset contains **120 fully annotated and curated high-resolution frames** captured from the native YouTube iOS app on an Apple iPad, targeting the **Shorts (vertical short-form video)** player layout.

It is structured according to the canonical `MediaControlDetector` annotation specification and is ready for YOLO (v11/v12) model training and evaluation.

---

## 1. Dataset Overview

* **Platform**: YouTube
* **Environment**: Native iOS
* **Device**: Apple iPad (11-inch Retina, `iPad8,1`, ProductVersion `26.7.2`)
* **Content Format**: `short_video` (YouTube Shorts / Vertical Player)
* **Image Resolutions**:
  * Portrait: $1668 \times 2388$ pixels
  * Landscape: $2388 \times 1668$ pixels
* **Total Frames**: 120
* **Total Annotated Bounding Boxes**: 1,579 (100% human-curated and verified)
* **Annotation Format**: Native pixel-space `xyxy: [left, top, right, bottom]`

---

## 2. Directory Structure

```text
short_video/collected/
├── images/                         # 120 full-resolution PNG screenshots
│   ├── youtube_ios_0E53D939-93CF-4DA6-91ED-159A0C41D1D9.png
│   ├── youtube_ios_ADBAEDB8-F181-4873-8F9B-F8EBC8CB0B78.png
│   └── ...
├── annotations.jsonl               # 120 raw source records with context and bounding boxes
├── accessibility/                  # 120 raw iOS accessibility tree dumps (per-element metadata)
│   ├── youtube_ios_0E53D939-93CF-4DA6-91ED-159A0C41D1D9.json
│   └── ...
├── curation/
│   ├── annotation_overrides.json   # Ground-truth curated and verified annotations
│   └── annotation_audit.jsonl      # Append-only audit history of curation edits
├── SHA256SUMS.txt                  # Cryptographic checksums of all dataset files
└── README.md                       # This document
```

---

## 3. Annotation Contract & Consumption Rules

For ML training data loaders:

1. **Effective Annotations Priority**:
   * For each record in `annotations.jsonl`, check `curation/annotation_overrides.json` using its `record_id`.
   * **If present in overrides**: Use `curated_annotations`.
   * **Otherwise**: Fall back to `raw_annotations` from `annotations.jsonl`.
2. **Coordinate System**:
   * All coordinates are in **absolute pixel space** matching the native image dimensions ($W \times H$):
     `xyxy: [x_min, y_min, x_max, y_max]`
   * To project into normalized YOLO format $(x_c, y_c, w, h) \in [0, 1]$:
     $$x_c = \frac{x_{\min} + x_{\max}}{2 \times W}, \quad y_c = \frac{y_{\min} + y_{\max}}{2 \times H}$$
     $$w = \frac{x_{\max} - x_{\min}}{W}, \quad h = \frac{y_{\max} - y_{\min}}{H}$$
3. **Geometry Policies Applied**:
   * **Icons** (`like`, `comments`, `share`, `remix`, `sound`, `save`, `volume_muted`): Bounded to the visual glyph with ~18% padding; counts and text labels are excluded.
   * **Buttons** (`subscribe`): Includes the entire pill/button background and text.
   * **Skip Ad** (`skip_ad`): Bounded around the combined "Skip Ad" text and adjacent chevron/skip icon.
   * **Progress Bar** (`progress_bar`): Full visible width of the scrubber line, centered on the track.
   * **Playhead** (`playhead`): Bounded around the visible scrubber thumb circle.

---

## 4. Class Distribution Summary (120 Short Video Frames)

All 120 frames have been 100% human-curated and verified. Elements in the standard Shorts vertical rail and scrubber timeline are marked across **all 120 images**:

| Class Name | Description | Total Count | Frame Coverage |
| :--- | :--- | :---: | :---: |
| **`like`** | Thumbs-up like button | 120 | 100% (120 / 120) |
| **`comments`** | Comment sheet trigger button | 120 | 100% (120 / 120) |
| **`save`** | Bookmark / save to playlist button | 120 | 100% (120 / 120) |
| **`share`** | Vertical action rail share button | 120 | 100% (120 / 120) |
| **`remix`** | Shorts remix / audio creation button | 120 | 100% (120 / 120) |
| **`sound`** | Audio pivot / sound attribution icon | 120 | 100% (120 / 120) |
| **`subscribe`** | Compact channel subscribe pill button | 120 | 100% (120 / 120) |
| **`progress_bar`** | Video seek / scrubber timeline track | 120 | 100% (120 / 120) |
| **`channel`** | Channel avatar / profile artwork | 118 | 98.3% (118 / 120) |
| **`back`** | Navigation back arrow button | 115 | 95.8% (115 / 120) |
| **`search`** | Header search magnifying glass | 99 | 82.5% (99 / 120) |
| **`more_options`** | Top-right three-dots overflow menu | 99 | 82.5% (99 / 120) |
| **`playhead`** | Scrubber thumb / current position indicator | 58 | 48.3% (58 / 120) |
| **`pause`** | Transport pause button overlay | 40 | 33.3% (40 / 120) |
| **`volume_muted`** | Muted speaker indicator / unmute button | 40 | 33.3% (40 / 120) |
| **`volume_on`** | Active audio speaker icon | 30 | 25.0% (30 / 120) |
| **`play`** | Transport play button overlay | 20 | 16.7% (20 / 120) |
| **Total** | **All Curated Bounding Boxes** | **1,579** | **100% Curated** |

---

## 5. Capture States Reference

The `context.capture_state` field documents the player playback environment at capture time:

* **`playing_controls_visible`**: Video is actively running/moving in real time with overlays displayed.
* **`paused_controls_visible`**: Video playback is frozen/paused on a specific frame with controls shown.
* **`playing_muted`**: Video is running with audio muted (showing the `volume_muted` icon).
* **`ad_playing_skip_available`**: Pre-roll or mid-roll ad is active with the "Skip Ad" button available.

---

## 6. Data Integrity Verification

Verify file integrity using the included SHA256 checksums:

```bash
sha256sum -c SHA256SUMS.txt
```
