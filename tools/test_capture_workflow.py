"""Capture orchestration regressions. All device operations are mocked."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from zipfile import ZipFile

from fastapi import HTTPException
from PIL import Image
from tools.dashboard import server
from tools.package_handover import package_handover
from tools import sync_from_device as sync


class CaptureWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"CAPTURE_TIMEOUT_SECONDS": "180"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.pause = patch.object(server.stream_mgr, "pause", new_callable=AsyncMock)
        self.resume = patch.object(server.stream_mgr, "resume", new_callable=AsyncMock)
        self.pause.start()
        self.resumer = self.resume.start()
        self.addCleanup(self.pause.stop)
        self.addCleanup(self.resume.stop)
        self.lock = patch.object(server, "CAPTURE_LOCK", asyncio.Lock())
        self.lock.start()
        self.addCleanup(self.lock.stop)

    def invoke(self, log="[plan] finish\nrun=1 fail=0", returncode=0, fresh=None, file_log="", runner_error=None):
        snapshots = [{"udid": "test-ipad", "record_ids": {"old"}},
                     {"udid": "test-ipad", "record_ids": {"old", *(fresh if fresh is not None else ["fresh"])}}]
        imported = {"success": True, "synced_records": 1, "message": "Imported 1 new capture(s).", "errors": []}
        def run(args, **kwargs):
            if runner_error:
                raise runner_error
            if file_log:
                Path(args[args.index("--output-log")+1]).write_text(file_log, encoding="utf-8")
            return SimpleNamespace(returncode=returncode, stdout=log, stderr="")
        with patch.object(sync, "snapshot_device_captures", side_effect=snapshots) as inventory, \
                patch.object(sync, "sync_all_from_device", return_value=imported) as importer, \
                patch.object(server.subprocess, "run", side_effect=run) as runner:
            response = asyncio.run(server.api_capture(server.CaptureRequest(udid="test-ipad")))
        return response, runner, importer, inventory

    def test_native_timeout_and_target_are_explicit_and_only_fresh_id_is_imported(self):
        response, runner, importer, _ = self.invoke()
        self.assertTrue(response["success"])
        args = runner.call_args.args[0]
        self.assertEqual(args[args.index("--timeout")+1], "180")
        self.assertEqual(args[args.index("--udid")+1], "test-ipad")
        self.assertEqual(runner.call_args.kwargs["timeout"], 195)
        self.assertEqual(runner.call_args.kwargs["env"]["PYTHONIOENCODING"], "utf-8")
        self.assertEqual(runner.call_args.kwargs["env"]["PYTHONUTF8"], "1")
        importer.assert_called_once_with(udid="test-ipad", record_ids={"fresh"}, require_sidecar=True)
        self.resumer.assert_awaited_once()

    def test_failed_xctest_cannot_succeed_with_zero_process_exit(self):
        response, _, importer, _ = self.invoke("[case] FAIL broken capture\n[plan] finish\nrun=1 fail=1")
        self.assertFalse(response["success"])
        self.assertFalse(response["capture_success"])
        importer.assert_not_called()

    def test_missing_finish_or_zero_tests_is_not_success(self):
        for log in ("connected", "[plan] finish\nrun=0 fail=0", "run=1 fail=0"):
            with self.subTest(log=log):
                response, _, importer, _ = self.invoke(log)
                self.assertFalse(response["success"])
                importer.assert_not_called()

    def test_output_log_is_checked_even_if_console_claims_success(self):
        response, _, importer, _ = self.invoke(file_log="[case] FAIL missing snapshot")
        self.assertFalse(response["success"])
        importer.assert_not_called()

    def test_invalid_activation_point_calls_out_the_installed_runner(self):
        response, _, importer, _ = self.invoke(file_log=(
            '[case]  FAIL   Capture/testCollect  Failed to determine hittability of "id.ui.generic.button" '
            'Button: Activation point invalid and no suggested hit points based on element frame\n'
        ))
        self.assertFalse(response["success"])
        self.assertIn("no valid tap point", response["message"])
        self.assertIn("updated Capture Runner", response["message"])
        importer.assert_not_called()

    def test_ansi_log_markers_are_supported(self):
        response, _, _, _ = self.invoke("\x1b[32m[plan] finish\x1b[0m\nrun=1 fail=0")
        self.assertTrue(response["success"])

    def test_expected_hit_point_issue_can_complete_and_import(self):
        response, _, importer, _ = self.invoke(
            "[case]  finish Capture/testCollect  status=passed dur=27.0s\n"
            "[suite] finish Capture run=1 fail=0 une=0 skip=0 exp_fail=1 unc=0\n[plan] finish"
        )
        self.assertTrue(response["success"])
        importer.assert_called_once_with(udid="test-ipad", record_ids={"fresh"}, require_sidecar=True)

    def test_process_error_wins_over_passed_log(self):
        response, _, importer, _ = self.invoke(returncode=1)
        self.assertFalse(response["success"])
        importer.assert_not_called()

    def test_no_or_multiple_new_ids_do_not_import_the_old_device_collection(self):
        for fresh in ([], ["fresh", "old_pending"]):
            with self.subTest(fresh=fresh):
                response, _, importer, _ = self.invoke(fresh=fresh)
                self.assertFalse(response["success"])
                self.assertTrue(response["capture_success"])
                importer.assert_not_called()

    def test_capture_timeout_resumes_preview_and_does_not_import(self):
        response, _, importer, _ = self.invoke(runner_error=subprocess.TimeoutExpired("capture", 195))
        self.assertFalse(response["success"])
        self.assertIn("195", response["message"])
        importer.assert_not_called()
        self.resumer.assert_awaited_once()

    def test_timeout_configuration_is_used_and_invalid_values_stop_before_capture(self):
        with patch.dict(os.environ, {"CAPTURE_TIMEOUT_SECONDS": "300"}):
            _, runner, _, _ = self.invoke()
        self.assertEqual(runner.call_args.kwargs["timeout"], 315)
        for value in ("0", "-1", "invalid"):
            with patch.dict(os.environ, {"CAPTURE_TIMEOUT_SECONDS": value}), patch.object(sync, "snapshot_device_captures") as inventory:
                with self.assertRaises(HTTPException):
                    asyncio.run(server.api_capture(server.CaptureRequest()))
                inventory.assert_not_called()

    def test_inventory_failure_does_not_start_a_capture(self):
        with patch.object(sync, "snapshot_device_captures", side_effect=OSError("device unavailable")), \
                patch.object(server.subprocess, "run") as runner:
            response = asyncio.run(server.api_capture(server.CaptureRequest()))
        self.assertFalse(response["success"])
        self.assertEqual(response["stage"], "prepare")
        runner.assert_not_called()

    def test_concurrent_capture_is_rejected(self):
        async def run():
            async with server.CAPTURE_LOCK:
                with self.assertRaises(HTTPException) as raised:
                    await server.api_capture(server.CaptureRequest())
                self.assertEqual(raised.exception.status_code, 409)
        asyncio.run(run())


class GalleryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="capture-gallery-test-")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.data = root / "dataset"
        dataset = patch.object(server, "DATA_ROOT", self.data)
        dataset.start()
        self.addCleanup(dataset.stop)
        history = patch.multiple(sync, STATE_PATH=root / "history.json", LOCK_PATH=root / "history.lock")
        history.start()
        self.addCleanup(history.stop)

    def add_capture(self, record_id, content_format, mtime, captured_at=None, capture_state=None, device_key=None):
        coll = self.data / "youtube" / "tablet" / content_format / "collected"
        image = coll / "images" / f"{record_id}.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"test screenshot")
        os.utime(image, (mtime, mtime))
        context = {}
        if capture_state:
            context["capture_state"] = capture_state
        if device_key:
            context["device_key"] = device_key
        sync._append_record(coll / "annotations.jsonl", {"record_id": record_id, "context": context})
        if captured_at:
            server.write_json(coll / "accessibility" / f"{record_id}.json",
                              {"record_id": record_id, "screenshot_captured_at": captured_at})
        return coll

    def test_gallery_sorts_device_timestamps_and_legacy_image_times_across_formats(self):
        self.add_capture("z_older", "short_video", 1795300000, "2026-11-01T12:00:00Z")
        self.add_capture("legacy", "full_video", 1795000000)
        self.add_capture("a_newest", "short_video", 1790000000, "2026-11-22T12:00:00+06:00")
        self.assertEqual([record["record_id"] for record in server.api_records()],
                         ["a_newest", "legacy", "z_older"])

    def test_deleting_selected_frames_preserves_others_and_import_history(self):
        for record_id in ("keep", "remove_a", "remove_b"):
            coll = self.add_capture(record_id, "full_video", 1795000000, "2026-11-19T12:00:00Z")
        overrides = coll / "curation" / "annotation_overrides.json"
        server.write_json(overrides, {record_id: {"notes": record_id} for record_id in ("keep", "remove_a", "remove_b")})
        for record_id in ("remove_a", "remove_b"):
            detection = coll / "curation" / "detections" / f"{record_id}.json"
            server.write_json(detection, {})
            self.assertTrue(server.api_delete_record("youtube", "tablet", "full_video", record_id)["success"])
            self.assertFalse((coll / "images" / f"{record_id}.png").exists())
            self.assertFalse((coll / "accessibility" / f"{record_id}.json").exists())
            self.assertFalse(detection.exists())
        self.assertEqual([record["record_id"] for record in server.api_records()], ["keep"])
        self.assertEqual(list(json.loads(overrides.read_text())), ["keep"])
        self.assertEqual(sync._load_history().discarded_record_ids, {"remove_a", "remove_b"})

    def test_manual_state_survives_annotation_save_and_exports_with_verified_checksums(self):
        original = "playing_controls_visible"
        corrected = "paused_controls_visible"
        coll = self.add_capture("short", "short_video", 1795000000, capture_state=original)
        Image.new("RGB", (160, 180)).save(coll / "images" / "short.png")
        raw = coll / "annotations.jsonl"
        before = raw.read_bytes()
        args = ("youtube", "tablet", "short_video", "short")
        value = server.api_update_capture_state(*args, server.CaptureStateUpdate(capture_state=corrected))
        self.assertEqual(value, {"capture_state": corrected, "capture_state_edited": True})
        record, = server.api_records()
        self.assertEqual(record["capture_state"], corrected)
        self.assertFalse(record["is_curated"])
        server.api_curate(*args, server.CuratePayload(annotations=[], status="approved"))
        record, = server.api_records()
        self.assertEqual(record["capture_state"], corrected)
        self.assertEqual(record["curation_status"], "approved")
        self.assertEqual(raw.read_bytes(), before)

        archive = coll.parent / "handover.zip"
        package_handover(str(coll), str(archive))
        prefix = "youtube/tablet/short_video/collected/"
        with ZipFile(archive) as zip_file:
            exported = json.loads(zip_file.read(prefix + "annotations.jsonl"))
            self.assertEqual(exported["context"]["capture_state"], corrected)
            self.assertEqual(exported["context"]["original_capture_state"], original)
            for line in zip_file.read(prefix + "SHA256SUMS.txt").decode().splitlines():
                checksum, path = line.split("  ", 1)
                self.assertEqual(hashlib.sha256(zip_file.read(prefix + path)).hexdigest(), checksum)
        self.assertEqual(raw.read_bytes(), before)
        self.assertEqual((coll / "SHA256SUMS.txt").read_text().split()[0], hashlib.sha256(before).hexdigest())

        server.api_update_capture_state(*args, server.CaptureStateUpdate(capture_state=original))
        record, = server.api_records()
        self.assertFalse(record["capture_state_edited"])
        self.assertEqual(record["capture_state"], original)
        self.assertEqual(record["curation_status"], "approved")

    def test_physical_device_views_assignment_and_handover_stay_separate(self):
        first, second = (sync.physical_device_key(serial) for serial in ("first", "second"))
        self.add_capture("first_capture", "short_video", 1795000000, device_key=first)
        self.assertEqual(server.api_records(second), [])
        coll = self.add_capture("second_capture", "short_video", 1795000000, device_key=second)
        self.add_capture("legacy", "short_video", 1795000000)
        overrides = coll / "curation" / "annotation_overrides.json"
        server.write_json(overrides, {"legacy": {"curated_annotations": [], "status": "approved"},
                                      "first_capture": {"notes": "Private to first device"}})
        prefix = "youtube/tablet/short_video/collected/"
        reference = server.FrameReference(platform="youtube", device="tablet", content_format="short_video", record_id="legacy")
        request = server.AssignDeviceRequest(device_key=second, frames=[reference])
        with patch.object(server, "get_connected_device", return_value={"connected": True, "device_key": first}):
            with self.assertRaises(HTTPException):
                server.api_assign_captures(request)
        with patch.object(server, "get_connected_device", return_value={"connected": True, "device_key": second}):
            self.assertEqual(server.api_assign_captures(request)["assigned"], 1)
            self.assertEqual(server.api_assign_captures(request)["assigned"], 0)
        self.assertEqual(server.api_records(sync.UNASSIGNED_DEVICE), [])
        self.assertEqual({row["record_id"] for row in server.api_records(first)}, {"first_capture"})
        captured = {row["record_id"]: row for row in server.api_records(second)}
        self.assertEqual(set(captured), {"second_capture", "legacy"})
        self.assertEqual(captured["legacy"]["curation_status"], "approved")
        self.assertIsNone(server.load_record(coll, "legacy")["context"].get("device_key"))

        for record_id in ("first_capture", "second_capture", "legacy"):
            server.write_json(coll / "accessibility" / f"{record_id}.json", {"record_id": record_id})
            sync._append_record(coll / "curation" / "annotation_audit.jsonl", {"record_id": record_id})
        archive = coll.parent / "second.zip"
        package_handover(str(coll), str(archive), device_key=second)
        with ZipFile(archive) as export:
            self.assertTrue(all("first_capture" not in name for name in export.namelist()))
            for filename in ("annotations.jsonl", "curation/annotation_overrides.json", "curation/annotation_audit.jsonl", "SHA256SUMS.txt"):
                self.assertNotIn("first_capture", export.read(prefix + filename).decode())
            records = [json.loads(line) for line in export.read(prefix + "annotations.jsonl").splitlines()]
            self.assertTrue(all(row["context"]["device_key"] == second for row in records))


if __name__ == "__main__":
    unittest.main()
