"""
Packages a collected dataset folder into a clean, audited handover ZIP with SHA256 checksums
ready to deliver to the ML training engineer.
"""

import hashlib
import json
import os
import sys
import zipfile
from datetime import datetime
from pathlib import Path

if __package__:
    from .sync_from_device import UNASSIGNED_DEVICE, record_device_key
else:
    from sync_from_device import UNASSIGNED_DEVICE, record_device_key


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def package_handover(collected_path: str, output_zip: str = None, *, device_key=None):
    collected = Path(collected_path)
    if not collected.exists():
        print(f"Error: {collected} does not exist.")
        return

    images_dir = collected / "images"
    annotations_file = collected / "annotations.jsonl"
    curation_dir = collected / "curation"
    overrides_file = curation_dir / "annotation_overrides.json"
    audit_file = curation_dir / "annotation_audit.jsonl"

    if not annotations_file.exists():
        print(f"Error: No annotations.jsonl found in {collected}")
        return

    raw_index = annotations_file.read_bytes()
    overrides_bytes = overrides_file.read_bytes() if overrides_file.exists() else None
    overrides = {}
    if overrides_bytes is not None:
        try:
            loaded = json.loads(overrides_bytes)
            if isinstance(loaded, dict):
                overrides = loaded
        except ValueError:
            pass

    total_records = 0
    class_counts = {}
    export_rows = []
    selected_ids = set()
    changed = device_key is not None
    for line in raw_index.decode("utf-8-sig").split("\n"):
        if not line.strip():
            continue
        rec = json.loads(line)
        rid = rec.get("record_id")
        override = overrides.get(rid)
        owner = record_device_key(rec, override)
        if device_key is not None and owner != device_key:
            continue
        selected_ids.add(rid)
        total_records += 1
        effective_anns = (
            override.get("curated_annotations")
            if (isinstance(override, dict) and "curated_annotations" in override)
            else rec.get("raw_annotations", [])
        )
        for ann in effective_anns:
            cls = ann.get("class")
            if cls:
                class_counts[cls] = class_counts.get(cls, 0) + 1
        state = override.get("capture_state_override") if isinstance(override, dict) else None
        edit_state = isinstance(state, str) and bool(state)
        include_owner = device_key is not None and owner != UNASSIGNED_DEVICE
        if edit_state or include_owner:
            context = rec.setdefault("context", {})
            if include_owner:
                context["device_key"] = owner
            if edit_state:
                context.setdefault("original_capture_state", context.get("capture_state") or "unknown")
                context["capture_state"] = state
            line = json.dumps(rec, ensure_ascii=False)
            changed = True
        export_rows.append(line)

    if not selected_ids and device_key is not None:
        raise ValueError("No captures match this device, platform and format")
    export_index = ("\n".join(export_rows) + "\n").encode("utf-8") if changed else raw_index
    audit_bytes = audit_file.read_bytes() if audit_file.exists() else None
    if device_key is not None:
        overrides = {rid: entry for rid, entry in overrides.items() if rid in selected_ids}
        overrides_bytes = (json.dumps(overrides, indent=2, ensure_ascii=False) + "\n").encode("utf-8") if overrides else None
        if audit_bytes is not None:
            audit_rows = []
            for line in audit_bytes.decode("utf-8-sig").split("\n"):
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if isinstance(entry, dict) and entry.get("record_id") in selected_ids:
                    audit_rows.append(line)
            audit_bytes = ("\n".join(audit_rows) + "\n").encode("utf-8") if audit_rows else None
    curated_count = sum(isinstance(entry, dict) and "curated_annotations" in entry for entry in overrides.values())

    images = list(images_dir.glob("*.png")) + list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.jpeg"))
    if device_key is not None:
        images = [image for image in images if image.stem in selected_ids]

    print("\n" + "=" * 50)
    print("DATASET HANDOVER SUMMARY")
    print("=" * 50)
    print(f"Source Folder:     {collected}")
    print(f"Total Screenshots: {len(images)}")
    print(f"Total Records:     {total_records}")
    print(f"Curated Overrides: {curated_count}")
    print(f"Class Breakdown:   {json.dumps(class_counts, indent=2)}")
    print("=" * 50 + "\n")

    # Generate SHA256SUMS.txt inside the collected folder
    checksums = {}
    json_files = {annotations_file: raw_index}
    files_to_hash = [annotations_file]
    readme_file = collected / "README.md"
    if readme_file.exists():
        files_to_hash.append(readme_file)
    if overrides_bytes is not None:
        files_to_hash.append(overrides_file)
        json_files[overrides_file] = overrides_bytes
    if audit_bytes is not None:
        files_to_hash.append(audit_file)
        json_files[audit_file] = audit_bytes
    # Diagnostics and unaccepted proposals travel with the handover, while
    # remaining separate from raw records and effective curated annotations.
    for folder in (collected / "accessibility", curation_dir / "proposals"):
        files_to_hash.extend(sorted(path for path in folder.glob("*.json")
                                    if device_key is None or path.stem in selected_ids))
    for img in sorted(images):
        files_to_hash.append(img)

    for fpath in files_to_hash:
        rel_path = fpath.relative_to(collected)
        sha = hashlib.sha256(json_files[fpath]).hexdigest() if fpath in json_files else compute_sha256(fpath)
        checksums[rel_path.as_posix()] = sha

    checksum_file = collected / "SHA256SUMS.txt"
    if device_key is None:
        checksum_file.write_text("".join(f"{sha}  {name}\n" for name, sha in checksums.items()), encoding="utf-8")
        print(f"Generated checksums: {checksum_file}")

    # Build ZIP package
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = collected.parts
    platform_name = parts[-4] if len(parts) >= 4 else "platform"
    device_name = parts[-3] if len(parts) >= 4 else "device"
    format_name = parts[-2] if len(parts) >= 4 else "format"

    default_zip_name = f"handover_{platform_name}_{device_name}_{format_name}_{timestamp}.zip"
    zip_path = Path(output_zip) if output_zip else collected.parent / default_zip_name

    checksums["annotations.jsonl"] = hashlib.sha256(export_index).hexdigest()
    json_files[annotations_file] = export_index
    prefix = Path(platform_name) / device_name / format_name / "collected"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for fpath in files_to_hash:
            arcname = prefix / fpath.relative_to(collected)
            if fpath in json_files:
                z.writestr(arcname.as_posix(), json_files[fpath])
            else:
                z.write(fpath, arcname=arcname.as_posix())
        z.writestr((prefix / checksum_file.name).as_posix(),
                   "".join(f"{sha}  {name}\n" for name, sha in checksums.items()))
        if readme_file.exists():
            z.write(readme_file, arcname="README.md")

    print(f"Successfully created handover package: {zip_path.resolve()}\n")


if __name__ == "__main__":
    target = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "data/platform_specialist_yolo/youtube/tablet/short_video/collected"
    )
    package_handover(target)
