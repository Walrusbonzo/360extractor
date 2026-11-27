import json
import math
import os
import tempfile
import unittest

import numpy as np

from ext360.project import Clip, Keyframe, Project, View, ease, view_matrix


class ViewMatrixTest(unittest.TestCase):
    def fwd(self, yaw, pitch, roll=0.0):
        return view_matrix(yaw, pitch, roll) @ np.array([0.0, 0.0, 1.0])

    def test_identity_looks_forward(self):
        np.testing.assert_allclose(self.fwd(0, 0), [0, 0, 1], atol=1e-12)

    def test_positive_yaw_turns_right(self):
        np.testing.assert_allclose(self.fwd(90, 0), [1, 0, 0], atol=1e-12)

    def test_positive_pitch_looks_up(self):
        np.testing.assert_allclose(self.fwd(0, 90), [0, 1, 0], atol=1e-12)

    def test_roll_keeps_forward_and_turns_camera_clockwise(self):
        m = view_matrix(0, 0, 90)
        np.testing.assert_allclose(m @ [0, 0, 1], [0, 0, 1], atol=1e-12)
        # The camera's "right" now points down.
        np.testing.assert_allclose(m @ [1, 0, 0], [0, -1, 0], atol=1e-12)

    def test_rotation_is_orthonormal(self):
        m = view_matrix(33, -12, 7)
        np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(m), 1.0)


class ClipTest(unittest.TestCase):
    def make(self):
        c = Clip("c", 10.0, 20.0)
        c.keyframes = [Keyframe(10.0, View(0, 0, 0, 90), "linear"), Keyframe(14.0, View(40, 10, 0, 60), "smooth"),
                       Keyframe(18.0, View(40, 10, 0, 60), "hold")]
        return c

    def test_holds_before_first_and_after_last(self):
        c = self.make()
        self.assertEqual(c.view_at(5).yaw, 0)
        self.assertEqual(c.view_at(30).fov, 60)

    def test_linear_midpoint(self):
        v = self.make().view_at(12.0)
        self.assertAlmostEqual(v.yaw, 20.0)
        self.assertAlmostEqual(v.pitch, 5.0)
        # FOV interpolates in log space (uniform zoom speed).
        self.assertAlmostEqual(v.fov, math.sqrt(90 * 60))

    def test_easings_hit_endpoints(self):
        for e in ("smooth", "linear", "ease-in", "ease-out"):
            self.assertAlmostEqual(ease(e, 0.0), 0.0)
            self.assertAlmostEqual(ease(e, 1.0), 1.0)
        self.assertEqual(ease("hold", 0.99), 0.0)

    def test_set_keyframe_takes_short_way_round(self):
        c = Clip("c", 0, 10)
        c.set_keyframe(0, View(170, 0, 0, 90))
        k = c.set_keyframe(5, View(-170, 0, 0, 90))
        self.assertAlmostEqual(k.view.yaw, 190.0)  # +20°, not -340°

    def test_set_keyframe_updates_existing(self):
        c = Clip("c", 0, 10)
        c.set_keyframe(2, View(0, 0, 0, 90))
        c.set_keyframe(2.0001, View(10, 0, 0, 80), tol=0.01)
        self.assertEqual(len(c.keyframes), 1)
        self.assertEqual(c.keyframes[0].view.fov, 80)

    def test_set_keyframe_clamps_to_clip(self):
        c = Clip("c", 5, 10)
        self.assertEqual(c.set_keyframe(12, View()).t, 10)

    def test_clamp_keyframes_after_trim(self):
        c = self.make()
        c.end = 15.0
        c.clamp_keyframes()
        self.assertEqual([k.t for k in c.keyframes], [10.0, 14.0, 15.0])


class LevelTest(unittest.TestCase):
    def test_level_keeps_picture_and_round_trips(self):
        p = Project()
        v = View(40, -30, 12, 90)
        before = p.level @ v.matrix()
        nv = p.set_level_from_view(v)
        self.assertEqual((nv.pitch, nv.roll), (0.0, 0.0))
        np.testing.assert_allclose(p.level @ nv.matrix(), before, atol=1e-12)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.e360")
            p.save(path)
            np.testing.assert_allclose(Project.load(path).level, p.level, atol=1e-8)
        back = p.clear_level(nv)
        np.testing.assert_allclose(back.matrix(), before, atol=1e-9)

    def test_view_from_matrix_inverts_view_matrix(self):
        from ext360.project import view_from_matrix

        for y, pi, r in [(0, 0, 0), (170, -60, 30), (-90, 89, -170), (30, 90, 10), (12, -90, 0)]:
            v = view_from_matrix(view_matrix(y, pi, r))
            np.testing.assert_allclose(view_matrix(v.yaw, v.pitch, v.roll), view_matrix(y, pi, r), atol=1e-9)


class ProjectTest(unittest.TestCase):
    def test_round_trip(self):
        p = Project(source="/x/VID.insv")
        c = Clip("Climb", 1.5, 9.25, projection="stereographic")
        c.set_keyframe(1.5, View(10, -20, 3, 120))
        c.set_keyframe(5.0, View(30, 0, 0, 80))
        c.keyframes[0].ease = "ease-out"
        p.clips.append(c)
        p.export.width, p.export.height = 1080, 1920
        p.export.encoder, p.export.prores_profile = "prores_ks_vulkan", "4444"
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.e360")
            p.save(path)
            with open(path) as fh:
                self.assertEqual(json.load(fh)["format"], "ext360-project")
            q = Project.load(path)
        self.assertEqual(q.source, p.source)
        self.assertEqual((q.export.width, q.export.height), (1080, 1920))
        self.assertEqual((q.export.encoder, q.export.prores_profile), ("prores_ks_vulkan", "4444"))
        qc = q.clips[0]
        self.assertEqual((qc.name, qc.start, qc.end, qc.projection), ("Climb", 1.5, 9.25, "stereographic"))
        self.assertEqual(qc.keyframes[0].ease, "ease-out")
        self.assertAlmostEqual(qc.view_at(3.0).yaw, c.view_at(3.0).yaw, places=3)


if __name__ == "__main__":
    unittest.main()
