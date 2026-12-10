"""Coordinate, mask and geometry regression tests; no GPU or model downloads."""

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comfyui_vipe_remote"))
from splat_dataset import (
    colmap_pose,
    scaled_intrinsics,
    read_masks,
    filter_seeds,
    write_camera_path,
    frame_selection,
    training_size,
)
from splat_stage import run_trainer, scratch_bytes, settings_checked, trainer_command
from splat_depth import depth_prior


class SplatDatasetTests(unittest.TestCase):
    def test_rotated_camera_roundtrip_and_projection(self):
        # Includes 180 degrees, where trace-only quaternion formulas become singular.
        for angle in (0, 90, 180, 179.999):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler("y", angle, degrees=True).as_matrix()
            pose[:3, 3] = [2, -1, 5]
            q, t = colmap_pose(pose)
            rotation = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
            local = np.array([0.2, -0.4, 3.0])
            world = pose[:3, :3] @ local + pose[:3, 3]
            np.testing.assert_allclose(rotation @ world + t, local, atol=1e-10)
        k = scaled_intrinsics([1200, 1150, 800, 450], (1600, 900), (800, 448))
        np.testing.assert_allclose(k, [600, 1150 * 448 / 900, 400, 224])

    def test_packed_and_plain_masks_agree(self):
        masks = {
            k: np.arange(35).reshape(5, 7) % (i + 2) == 0
            for i, k in enumerate(("valid", "sky", "excluded"))
        }
        plain, packed = io.BytesIO(), io.BytesIO()
        np.savez(plain, **masks)
        np.savez(
            packed,
            shape=np.array([5, 7]),
            **{k: np.packbits(v) for k, v in masks.items()},
        )
        for a, b in zip(read_masks(plain.getvalue()), read_masks(packed.getvalue())):
            np.testing.assert_array_equal(a, b)

    def test_depth_support_rejects_free_space_and_deduplicates(self):
        yy, xx = np.mgrid[:40, :40]
        pixels = np.stack([xx.ravel(), yy.ravel()], axis=1)
        pts = np.column_stack(
            [
                (pixels[:, 0] - 20) / 20,
                (pixels[:, 1] - 20) / 20,
                np.full(len(pixels), 2),
            ]
        )
        meta = dict(
            stride=1,
            width=40,
            height=40,
            c2w=np.eye(4).tolist(),
            intrinsics=[40, 40, 20, 20],
        )
        data = dict(pixels=pixels, depths=np.full(len(pixels), 2.0))
        bad = pts[:100] * 0.5
        points = np.concatenate([pts, pts, bad, [[np.nan, 0, 0]]])
        kept, _, report = filter_seeds(
            points, np.ones_like(points), [(meta, data), (meta, data)], 2000
        )
        self.assertEqual(len(kept), 1600)
        np.testing.assert_allclose(kept[:, 2], 2)
        self.assertEqual(report["consistent_points"], 3200)
        limited, _, _ = filter_seeds(
            points, np.ones_like(points), [(meta, data), (meta, data)], 500
        )
        self.assertEqual(len(limited), 500)

    def test_render_path_preserves_camera_frame_conventions(self):
        pose = np.eye(4)
        pose[:3, 3] = [1, 2, 3]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "path.json"
            write_camera_path(
                path, [pose], [[900, 1000, 960, 540]], 1920, 1080, 24, 0.1
            )
            key = json.loads(path.read_text())["keyframes"][0]
        np.testing.assert_allclose(key["position"], [1.1, -2, -3])
        np.testing.assert_allclose(key["rotation"], [1, 0, 0, 0])
        self.assertAlmostEqual(key["focal_length_mm"], 1000 / 1080 * 24)

    def test_settings_and_offline_command(self):
        for value in (True, 0, 60001, "15000"):
            with self.assertRaises(ValueError):
                settings_checked({"splat_iterations": value})
        command = trainer_command("/opt/trainer", "data", "output", {})
        self.assertIn("--no-download", command)
        self.assertEqual(command[command.index("--centralize") + 1], "off")
        self.assertNotIn("--optimize-poses", command)

    def test_presets_scale_the_whole_schedule(self):
        quick = settings_checked({})
        self.assertEqual((quick["splat_preset"], quick["splat_iterations"], quick["splat_frame_step"]), ("quick", 10000, 1))
        quality = settings_checked({"splat_preset": "quality"})
        self.assertEqual((quality["splat_iterations"], quality["splat_max_dimension"], quality["splat_max_gaussians"]), (30000, 2048, 3000000))
        with self.assertRaises(ValueError):
            settings_checked({"splat_preset": "ultra"})
        command = trainer_command("/opt/trainer", "data", "output", {"splat_iterations": 15000})
        # The schedule stays 30k-shaped and is scaled; plain --iter would stop it halfway through densification.
        self.assertEqual(command[command.index("--iter") + 1], "30000")
        self.assertEqual(float(command[command.index("--steps-scaler") + 1]), 0.5)
        self.assertNotIn("--test-every", command)  # artist runs train on every selected frame

    def test_disk_guard_scales_with_the_job(self):
        quick, quality = (scratch_bytes(settings_checked({"splat_preset": p})) for p in ("quick", "quality"))
        self.assertLess(quick, quality)
        self.assertLess(quality, 5 * 1024**3)  # no longer a fixed 5 GiB for every job
        self.assertGreater(quality, 3 * 3000000 * 248)  # PLY, its result copy and the checkpoint

    def test_trainer_steps_reach_the_progress_bar(self):
        # LichtFeld redraws its bar with carriage returns; a counter can be split across reads.
        script = "import sys,time\nfor i in (100, 5000, 10000):\n    sys.stdout.write(f'\\rTraining [==] {i//100}% {i}/10000 | Loss: 0.04 | Splats: 9 '); sys.stdout.flush(); time.sleep(0.05)\nprint()"
        steps = []
        out = io.BytesIO()
        stdout = sys.stdout
        sys.stdout = io.TextIOWrapper(out)
        try:
            run_trainer([sys.executable, "-c", script], None, None, lambda step, total: steps.append((step, total)))
        finally:
            sys.stdout = stdout
        self.assertEqual(steps[-1], (10000, 10000))
        self.assertIn((5000, 10000), steps)
        with self.assertRaises(Exception):
            run_trainer([sys.executable, "-c", "raise SystemExit(3)"], None, None, lambda *a: None)

    def test_frame_selection_and_training_size(self):
        np.testing.assert_array_equal(frame_selection(10, 1), np.arange(10))
        self.assertEqual(len(frame_selection(1000, 1)), 334)  # long shots are subsampled to at most 400 views
        self.assertLessEqual(len(frame_selection(401, 1)), 400)
        # Never upscale a 1280 px solve proxy; keep the plate aspect at even sizes.
        self.assertEqual(training_size((4608, 3164), (1280, 878), 2048), [1280, 878])
        self.assertEqual(training_size((4096, 2160), (4096, 2160), 2048), [2048, 1080])


    def test_depth_guidance_setting_and_trainer_flags(self):
        self.assertIs(settings_checked({})["splat_depth_guidance"], False)  # requests from older add-ons train as before
        self.assertIs(settings_checked({"splat_depth_guidance": True})["splat_depth_guidance"], True)
        for value in (1, "true", None):
            with self.assertRaises(ValueError):
                settings_checked({"splat_depth_guidance": value})
        plain = trainer_command("/opt/trainer", "data", "output", {})
        self.assertNotIn("--use-depth-loss", plain)
        guided = trainer_command("/opt/trainer", "data", "output", {"splat_depth_guidance": True})
        self.assertIn("--use-depth-loss", guided)
        self.assertEqual(guided[guided.index("--depth-loss-mode") + 1], "ssi-depth")
        self.assertNotIn("--use-normal-loss", guided)
        q = settings_checked({"splat_preset": "quality"})
        self.assertGreater(scratch_bytes({**q, "splat_depth_guidance": True}), scratch_bytes(q))

    def test_depth_prior_keeps_static_ceilings_and_drops_sky_edges_and_masks(self):
        h, w = 60, 80
        depth = np.full((h, w), 4.0, np.float32)
        depth[:10] = 5.0                     # ceiling: labelled sky, near the room's depth
        depth[:, 70:] = 400.0                # real sky behind a window: far
        depth[30:40, 30:40] = 2.0            # a box in front of the wall: depth edges around it
        depth[50, 6] = np.nan                # (even coordinates survive the 2x downsample below)
        sky = np.zeros((h, w), bool)
        sky[:10] = True
        sky[:, 70:] = True
        train = np.ones((h, w), bool)
        train[45:, 50:60] = False            # a masked moving person
        png, stats = depth_prior(depth[::2, ::2], train, sky[::2, ::2])  # depth and sky at a lower resolution, as from ViPE
        self.assertEqual(png.dtype, np.uint16)
        self.assertEqual(png.shape, (h, w))
        self.assertTrue((png[2:8, 5:60] > 0).all())        # ceiling kept
        self.assertTrue((png[:, 72:] == 0).all())          # far sky: no prior
        self.assertTrue((png[47:, 52:58] == 0).all())      # masked pixels: no prior
        self.assertEqual(png[50, 6], 0)                    # non-finite depth
        self.assertTrue((png[29:31, 29:41] == 0).any())    # depth edge band left out
        self.assertTrue((png[33:37, 33:37] > 0).all())     # the box's inside is kept
        wall, box = int(png[20, 20]), int(png[35, 35])
        self.assertAlmostEqual(box / wall, 0.5, places=2)  # values keep the depth's shape (scale fitted per frame)
        self.assertGreater(stats["sky_kept"], 0)
        plain, _ = depth_prior(depth[::2, ::2], train, sky[::2, ::2], keep_ceilings=False)
        self.assertTrue((plain[:10] == 0).all())           # without Keep ceilings every sky pixel is left out

if __name__ == "__main__":
    unittest.main()
