"""Shared timeline contracts, source pinning and a CPU-only mixed-film round trip."""
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import post_delivery
import post_edit
import post_sources
from qa_media import file_hash


class SharedPostTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.timeline = self.base / "timeline.json"
        self.out = self.base / "delivery"
        self.sample = ROOT / "samples/pass2-latent-refine-native-av.mp4"
        self.h3 = dict(id="A", engine="h3", src=str(self.sample), in_frame=24, out_frame=96)
        self.flow = dict(id="B", engine="flow", src="takes/B.mp4", frames=72, **{"in": .5, "out": 3.5})
        self.alias = self.base / "takes/B.mp4"
        self.take = self.base / "takes/B/take-01.mp4"
        self.take.parent.mkdir(parents=True)

    def write(self, **doc):
        self.timeline.write_text(json.dumps(doc), encoding="utf-8")
        return self.timeline

    def pin(self):
        self.take.write_bytes(self.alias.read_bytes())
        digest = file_hash(self.alias)
        receipt = self.base / "receipts/B.json"
        receipt.parent.mkdir()
        receipt.write_text(json.dumps(dict(sha256=digest, selected_take=1, takes=[
            dict(take_number=1, file="takes/B/take-01.mp4", sha256=digest)])), encoding="utf-8")

    def test_legacy_imports_share_implementation(self):
        for old, new in (("flow_audio_post", "post_audio"), ("flow_color_engine", "post_color"),
                         ("flow_omni_edit", "post_edit"), ("flow_nle_export", "post_nle"),
                         ("flow_delivery_qa", "post_qa")):
            self.assertIs(import_module(old), import_module(new))

    def test_h3_shots_frame_units_and_flow_seconds(self):
        doc = post_sources.prepare(ROOT / "examples/rainy-sequence.json")
        self.assertEqual(doc["total_frames"], 124)
        self.assertFalse(doc["post"]["clean_veo"])
        self.assertAlmostEqual(doc["clips"][0]["out"], 124/24)
        self.alias.write_bytes(self.sample.read_bytes())
        flow = post_sources.prepare(self.write(clips=[self.flow]))
        self.assertEqual(flow["clips"][0]["in"], .5)
        self.assertEqual(flow["clips"][0]["origin"]["engine"], "flow")
        self.assertEqual(flow["total_frames"], 72)

    def test_drama_manifest_checks_sha_and_continuity(self):
        row = dict(shot_id="S", source=dict(path=str(self.sample), sha256=file_hash(self.sample)),
                   trim_start_frame=2, trim_end_frame_exclusive=35, timeline_start_frame=0)
        doc = post_sources.prepare(self.write(timeline=[row], target_size="1920x1080", fps=24))
        self.assertEqual((doc["total_frames"], doc["aspect_ratio"]), (33, "16:9"))
        with self.assertRaisesRegex(ValueError, "Non-contiguous"):
            post_sources.prepare(self.write(timeline=[dict(row, timeline_start_frame=1)]))
        row["source"]["sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            post_sources.prepare(self.write(timeline=[row]))

    def test_reject_invalid_or_ambiguous_edits(self):
        for clip in (dict(self.h3, engine="other"), dict(self.h3, out_frame=999),
                     dict(self.h3, **{"in": 1}), dict(self.h3, frames=0)):
            with self.subTest(clip=clip), self.assertRaises(ValueError):
                post_sources.prepare(self.write(clips=[clip]))
        with self.assertRaisesRegex(ValueError, "24 fps"):
            post_sources.prepare(self.write(clips=[self.h3], fps=25))
        with self.assertRaisesRegex(ValueError, "after overlaps"):
            post_sources.prepare(self.write(clips=[self.h3], total_frames=300))

    def test_receipt_catches_alias_and_take_changes(self):
        self.alias.write_bytes(b"clip")
        self.pin()
        self.alias.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "receipt mismatch"):
            post_sources.prepare(self.write(clips=[self.flow]))
        self.alias.write_bytes(b"clip")
        self.take.write_bytes(self.sample.read_bytes())
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            post_sources.prepare(self.timeline)

    def test_overlap_and_read_only_check(self):
        self.alias.write_bytes(self.sample.read_bytes())
        tl = self.write(clips=[self.h3, dict(self.flow, transition_in="dissolve")], width=640)
        self.assertEqual(post_sources.prepare(tl)["total_frames"], 132)
        with patch.object(post_delivery.post_nle, "export_all") as export:
            self.assertTrue(post_delivery.deliver(tl, self.out, check=True))
            export.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_mixed_delivery_and_no_clobber(self):
        # External Flow media is not needed in CI. Emulate its 48 kHz take and receipt.
        subprocess.run([post_edit.FF, "-nostdin", "-n", "-v", "error", "-i", self.sample, "-c:v", "copy",
                        "-ar", "48000", "-c:a", "aac", self.alias], check=True)
        self.pin()
        tl = self.write(clips=[self.h3, self.flow], width=640, aspect_ratio="16:9",
                        post=dict(optical_preset="none", audio_profile="cinema_streaming"))
        self.assertTrue(post_delivery.deliver(tl, self.out))
        ir = post_sources.read(self.out / "Film.edit_ir.json")
        self.assertEqual([c["origin"]["engine"] for c in ir["clips"]], ["h3", "flow"])
        self.assertEqual([c["origin"]["sample_rate"] for c in ir["clips"]], [32000, 48000])
        self.assertEqual(Path(ir["clips"][1]["source_path"]), self.take)
        self.assertEqual(ir["total_frames"], 144)
        self.assertEqual(len(ir["outputs"]["stems"]), 4)
        self.assertTrue(post_sources.read(self.out / "QC/qc_report.json")["ok"])
        self.assertEqual(len(post_sources.read(self.out / "nle_validation.json")["validation"]["formats"]), 5)
        master = self.out / "Film.mp4"
        digest = file_hash(master)
        with self.assertRaises(FileExistsError):
            post_delivery.deliver(tl, self.out)
        self.assertEqual(file_hash(master), digest)

    def test_optional_vsr_relink_survives_temporary_stage(self):
        # Never run GPU jobs in tests. The stub copies the real local sample.
        def fake_vsr(src, out, **kwargs):
            out.write_bytes(src.read_bytes())

        tl = self.write(clips=[self.h3], width=640, post=dict(upscale_vsr=True, optical_preset="none"))
        with patch.object(post_edit._color_engine, "upscale_clip_vsr", side_effect=fake_vsr) as upscale:
            post_delivery.deliver(tl, self.out, test=True)
            upscale.assert_not_called()
            post_delivery.deliver(tl, self.out)
            upscale.assert_called_once()
        ir = post_sources.read(self.out / "Film.edit_ir.json")
        picture = Path(ir["clips"][0]["conformed_path"])
        self.assertEqual(picture.parent, self.out / "Film-vsr")
        self.assertEqual(file_hash(picture), file_hash(self.sample))
