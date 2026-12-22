"""CPU-only coverage for the camera and actor state shared with Blender."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from blender_previs import check_180_axis, draw_overhead_floorplan, selected_shots, shot_keyframes


class PrevisAxisTests(unittest.TestCase):
    def setUp(self):
        self.shot = {"id": "S01", "camera": {"location": [0, -2, 1], "target": [0, 0, 1]}}
        self.spec = {
            "actors": [
                {"id": "a", "location": [-1, 0, 0], "face_at": [1, 0, 0]},
                {"id": "b", "location": [1, 0, 0]},
            ],
            "axis_pair": ["a", "b"],
            "shots": [self.shot],
        }

    def test_partial_end_inherits_camera_and_actor_fields(self):
        self.shot.update(
            end_camera={"focal_mm": 42},
            actors={"a": {"location": [-2, 0, 0], "look_at": "b"}, "b": {"yaw_deg": 30}},
            end_actors={"a": {"yaw_deg": 90}},
        )
        base = {a["id"]: a for a in self.spec["actors"]}
        start, end = shot_keyframes(self.shot, base)
        self.assertEqual(end[1], {**self.shot["camera"], "focal_mm": 42})
        self.assertEqual(end[2]["a"]["location"], [-2, 0, 0])
        self.assertEqual(end[2]["a"]["look_at"], "b")
        self.assertEqual(end[2]["b"]["yaw_deg"], 30)
        self.assertNotIn("face_at", end[2]["a"])
        self.assertIn("face_at", start[2]["a"])
        self.assertEqual(base["a"]["location"], [-1, 0, 0])
        self.assertTrue(check_180_axis(self.spec)["axis_ok"])

    def test_actor_only_motion_changes_camera_side(self):
        self.shot["actors"] = {"a": {"location": [2, 0, 0]}}
        self.shot["end_actors"] = {"b": {"location": [3, 0, 0]}}
        report = check_180_axis(self.spec)
        self.assertFalse(report["axis_ok"])
        self.assertEqual([c["side"] for c in report["cameras"]], ["LEFT", "RIGHT"])

    def test_coincident_end_positions_are_unchecked(self):
        self.shot["end_actors"] = {"a": {"location": [1, 0, 1]}}
        report = check_180_axis(self.spec)
        self.assertFalse(report["checked"])
        self.assertIn("S01:end", report["reason"])

    def test_floorplan_marks_missing_axis_and_accepts_partial_end_camera(self):
        self.spec.pop("axis_pair")
        self.shot["end_camera"] = {"focal_mm": 42}
        report = check_180_axis(self.spec)
        self.assertFalse(report["checked"])
        with tempfile.TemporaryDirectory() as tmp, patch("PIL.ImageFont.truetype"), patch("PIL.ImageDraw.ImageDraw.text") as text:
            draw_overhead_floorplan(self.spec, report, Path(tmp) / "plan.png", Path("mock.ttf"))
            labels = [call.args[1] for call in text.call_args_list]
            self.assertTrue(any("UNCHECKED" in label for label in labels))
            self.assertFalse(any("PASS" in label for label in labels))
            self.assertTrue(any("S01:end 42mm" in label for label in labels))

    def test_unknown_selected_shot_cannot_silently_disappear(self):
        self.assertEqual(selected_shots(self.spec, ["S01"]), [self.shot])
        with self.assertRaisesRegex(ValueError, "S02"):
            selected_shots(self.spec, ["S01", "S02"])


if __name__ == "__main__":
    unittest.main()
