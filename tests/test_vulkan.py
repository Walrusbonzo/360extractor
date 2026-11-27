import os
import struct
import unittest

import numpy as np

from ext360 import vkshader
from ext360.project import View


class ShaderTest(unittest.TestCase):
    def test_packaged_spirv_matches_source(self):
        """The committed SPIR-V must be rebuilt (tools/build_shaders.py) whenever the shader changes."""
        with open(os.path.join(vkshader.SHADER_DIR, "reproject.spv.sha256")) as fh:
            self.assertEqual(fh.read().strip(), vkshader.source_hash())
        with open(os.path.join(vkshader.SHADER_DIR, "reproject.spv"), "rb") as fh:
            self.assertEqual(struct.unpack("<I", fh.read(4))[0], 0x07230203)  # SPIR-V magic

    def test_std140_layout(self):
        layout, size = vkshader.std140_layout()
        self.assertEqual(layout["u_view0"][2], 0)
        self.assertEqual(layout["u_dims"][2], 48)
        self.assertEqual(layout["u_fov"][2], 80)
        self.assertEqual(layout["u_lens_size"][2], 88)
        self.assertEqual(layout["u_lens_rx"][2:], (112, 16))  # vec3 arrays padded to 16 bytes
        self.assertEqual(layout["u_lens_type"][2:], (272, 16))
        self.assertEqual(size, 464)

    def test_pack_params(self):
        buf = vkshader.pack_params({"u_dims": (7680, 3840, 1920, 1080), "u_fov": 1.5, "u_lens_type[1]": 1,
                                    "u_lens_rx[1]": (0.5, 0.25, 0.125)})
        layout, _ = vkshader.std140_layout()
        self.assertEqual(struct.unpack_from("<4i", buf, layout["u_dims"][2]), (7680, 3840, 1920, 1080))
        self.assertAlmostEqual(struct.unpack_from("<f", buf, layout["u_fov"][2])[0], 1.5)
        self.assertEqual(struct.unpack_from("<i", buf, layout["u_lens_type"][2] + 16)[0], 1)
        self.assertEqual(struct.unpack_from("<3f", buf, layout["u_lens_rx"][2] + 16), (0.5, 0.25, 0.125))

    def test_generic_lens_covers_every_lens_parameter(self):
        from ext360.vkrender import generic_lens_values

        names = {k.split("[")[0] for k in generic_lens_values()}
        wanted = {name for _, name, _ in vkshader.PARAMS if name.startswith("u_lens_") and name != "u_lens_size"}
        self.assertEqual(wanted - names, set())


def _vulkan():
    try:
        from ext360 import vk

        return vk.Context.get()
    except Exception:
        return None


@unittest.skipUnless(_vulkan(), "no Vulkan device")
class RendererTest(unittest.TestCase):
    """Render a synthetic frame on the GPU and check the colour conversions end to end."""

    @classmethod
    def setUpClass(cls):
        from ext360 import vkrender

        cls.r = vkrender.Renderer()
        info = type("Info", (), {"full_range": True})()
        cls.r.configure(info, vkrender.generic_lens_values())
        S = 256
        frame = bytearray(2 * S * S * 3 // 2)
        frame[: 2 * S * S] = bytes([200]) * (2 * S * S)  # full-range Y = 200
        frame[2 * S * S:] = bytes([128]) * (S * S)  # neutral chroma
        cls.r.upload(S, frame)

    @classmethod
    def tearDownClass(cls):
        cls.r.close()

    def test_nv12_grey(self):
        out = np.frombuffer(bytes(self.r.render(View().matrix(), 90, "rectilinear", 64, 32, "nv12")), np.uint8)
        # full-range 200 -> limited range 16 + 219 * 200/255 = 187.8 -> 188
        self.assertTrue(np.all(out[:64 * 32] == 188), np.unique(out[:64 * 32]))
        self.assertTrue(np.all(out[64 * 32:] == 128))

    def test_10bit_planar(self):
        for fmt, chroma_w in (("yuv422p10le", 32), ("yuv444p10le", 64)):
            out = np.frombuffer(bytes(self.r.render(View().matrix(), 90, "rectilinear", 64, 32, fmt)), "<u2")
            self.assertEqual(out.size, 64 * 32 + 2 * chroma_w * 32)
            self.assertTrue(np.all(out[:64 * 32] == 751), np.unique(out[:64 * 32]))  # 64 + 876*200/255
            self.assertTrue(np.all(out[64 * 32:] == 512))

    def test_rgba_and_every_projection(self):
        for proj in ("rectilinear", "stereographic", "equirect"):
            out = np.frombuffer(bytes(self.r.render(View(30, 10, 5, 120).matrix(), 120, proj, 50, 25, "rgba")),
                                np.uint8).reshape(25, 50, 4)
            self.assertTrue(np.all(out[..., 3] == 255))
            self.assertTrue(np.all(np.abs(out[..., :3].astype(int) - 200) <= 1), proj)

    def test_rejects_unaligned_yuv(self):
        with self.assertRaises(ValueError):
            self.r.render(View().matrix(), 90, "rectilinear", 30, 20, "nv12")


if __name__ == "__main__":
    unittest.main()
