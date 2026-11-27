import json
import os
import shutil
import struct
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ext360 import spherical  # noqa: E402
from ext360.spherical import inject_spherical, read_spherical  # noqa: E402

WORK = ("/tmp/claude-1000/-home-will--claude-spares-spare-xW03Rx/"
        "9ba3b18b-11bc-474b-af6a-ddbe85d6a862/scratchpad/spherical")


def run(*args):
    return subprocess.run(args, capture_output=True, text=True)


def make_video(path, codec, faststart):
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "lavfi", "-i", "testsrc2=s=512x256:d=2:r=25",
           "-f", "lavfi", "-i", "sine=d=2",
           "-c:v", codec, "-pix_fmt", "yuv420p", "-c:a", "aac"]
    if codec == "libx265":
        cmd += ["-tag:v", "hvc1"]
    if faststart:
        cmd += ["-movflags", "+faststart"]
    r = run(*cmd, path)
    if r.returncode:
        raise RuntimeError(r.stderr)


def framemd5(path):
    r = run("ffmpeg", "-v", "error", "-i", path, "-map", "0", "-f", "framemd5", "-")
    assert r.returncode == 0 and not r.stderr.strip(), r.stderr
    return [l for l in r.stdout.splitlines() if not l.startswith("#")]


def probe(path):
    r = run("ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


class SphericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(WORK, exist_ok=True)

    def check_variant(self, codec, faststart, stereo="mono"):
        name = f"{codec}_{'fs' if faststart else 'nofs'}_{stereo}"
        src = os.path.join(WORK, name + "_src.mp4")
        out = os.path.join(WORK, name + "_out.mp4")
        make_video(src, codec, faststart)
        before = framemd5(src)
        pb = probe(src)

        self.assertIsNone(read_spherical(src))
        inject_spherical(src, out, stereo=stereo)

        # input untouched when out_path given
        self.assertIsNone(read_spherical(src))

        # NOTE: ffmpeg 9.1 refuses to open files whose st3d says
        # top-bottom/left-right ("error reading header"), even for st3d-only
        # files, so ffmpeg-based checks are only done for mono.
        if stereo == "mono":
            v = next(s for s in probe(out)["streams"] if s["codec_type"] == "video")
            sd = [d for d in v.get("side_data_list", [])
                  if d.get("side_data_type") == "Spherical Mapping"]
            self.assertEqual(len(sd), 1, v)
            self.assertEqual(sd[0]["projection"], "equirectangular")

        info = read_spherical(out)
        self.assertIsNotNone(info["v1"])
        self.assertIsNotNone(info["v2"])
        self.assertEqual(info["v1"]["ProjectionType"], "equirectangular")
        self.assertEqual(info["v1"]["Spherical"], "true")
        self.assertEqual(info["v2"]["projection"], "equirectangular")
        self.assertEqual(info["v2"]["stereo"], stereo)
        if stereo != "mono":
            self.assertEqual(info["v1"]["StereoMode"], stereo)

        if stereo == "mono":
            # decodes cleanly, identical frames (proves chunk offsets are right)
            after = framemd5(out)
            self.assertEqual(before, after)
            self.assertEqual(pb["format"]["duration"], probe(out)["format"]["duration"])

        # idempotent
        inject_spherical(out, stereo=stereo)  # in place
        info2 = read_spherical(out)
        self.assertEqual(info2["counts"], {"uuid": 1, "st3d": 1, "sv3d": 1})
        if stereo == "mono":
            self.assertEqual(framemd5(out), before)
        leftovers = [f for f in os.listdir(WORK) if f.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_h264_nofaststart(self):
        self.check_variant("libx264", False)

    def test_h264_faststart(self):
        self.check_variant("libx264", True)

    def test_h265_nofaststart(self):
        self.check_variant("libx265", False)

    def test_h265_faststart(self):
        self.check_variant("libx265", True)

    def test_stereo_top_bottom(self):
        self.check_variant("libx264", True, "top-bottom")

    def test_stereo_left_right(self):
        self.check_variant("libx264", False, "left-right")

    def test_moov_size_zero(self):
        """moov as last box with size==0 (extends to EOF)."""
        src = os.path.join(WORK, "sz0_src.mp4")
        out = os.path.join(WORK, "sz0_out.mp4")
        make_video(src, "libx264", False)
        before = framemd5(src)
        data = bytearray(open(src, "rb").read())
        pos = 0
        while pos < len(data):
            size, typ = struct.unpack_from(">I4s", data, pos)
            if typ == b"moov":
                struct.pack_into(">I", data, pos, 0)
                break
            pos += size
        else:
            self.fail("no moov")
        with open(src, "wb") as f:
            f.write(data)
        inject_spherical(src, out)
        self.assertEqual(framemd5(out), before)
        self.assertIsNotNone(read_spherical(out)["v2"])

    def test_co64_upgrade(self):
        payload = struct.pack(">II", 0, 2) + struct.pack(">II", 100, 0xFFFFFF00)
        t, p = spherical._rewrite_chunk_offsets(b"stco", payload, 0x1000, 50)
        self.assertEqual(t, b"co64")
        self.assertEqual(struct.unpack(">IIQQ", p), (0, 2, 100 + 0x1000, 0xFFFFFF00 + 0x1000))
        t, p = spherical._rewrite_chunk_offsets(b"stco", payload, 16, 200)
        self.assertEqual(t, b"stco")
        self.assertEqual(struct.unpack(">IIII", p), (0, 2, 100, 0xFFFFFF10))

    def test_invalid_args(self):
        with self.assertRaises(ValueError):
            inject_spherical("x.mp4", stereo="bogus")
        with self.assertRaises(ValueError):
            inject_spherical("x.mp4", projection="cubemap")


if __name__ == "__main__":
    unittest.main()
