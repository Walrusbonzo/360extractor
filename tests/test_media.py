import os
import unittest
from fractions import Fraction
from unittest import mock

from ext360 import media
from ext360.insv import InsvInfo, StreamInfo


def _info(layout="dual_stream"):
    s = StreamInfo(0, "hevc", 3840, 3840, Fraction(30000, 1001), 100, 3.3, "pc")
    streams = [s, StreamInfo(1, "hevc", 3840, 3840, Fraction(30000, 1001), 100, 3.3, "pc")]
    if layout == "sbs":
        streams = [StreamInfo(0, "hevc", 5760, 2880, Fraction(30), 100, 3.3, "tv")]
    return InsvInfo(path="/x/v.insv", duration=3.3, fps=Fraction(30000, 1001), nb_frames=100, layout=layout,
                    lens_size=3840 if layout == "dual_stream" else 2880, video_streams=streams, has_audio=True,
                    full_range=True)


class CommandTest(unittest.TestCase):
    def test_vaapi_decode_shares_one_device_and_stacks_on_gpu(self):
        cmd = media.decode_command(_info(), 1.0, 1920, "vaapi")
        self.assertIn("-init_hw_device", cmd)
        fc = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("scale_vaapi=w=1920:h=1920", fc)
        self.assertIn("hstack_vaapi", fc)
        self.assertEqual(cmd[cmd.index("-pix_fmt") + 1], "nv12")
        self.assertIn("pipe:1", cmd)

    def test_fast_seek_flag(self):
        self.assertIn("-noaccurate_seek", media.decode_command(_info(), 5.0, 1024, "none", accurate=False))
        self.assertNotIn("-noaccurate_seek", media.decode_command(_info(), 5.0, 1024, "none"))

    def test_software_sbs_layout(self):
        cmd = media.decode_command(_info("sbs"), 0.0, 1440, "none")
        fc = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("scale=2880:1440", fc)
        self.assertNotIn("-ss", cmd)

    def test_vaapi_encode_avoids_flags_that_corrupt_output(self):
        cmd = media.encode_command("/o.mp4", 1920, 1080, Fraction(30000, 1001), "hevc_vaapi", 20, audio="/a.m4a")
        out_part = cmd[cmd.index("pipe:0"):]
        self.assertNotIn("hvc1", cmd)
        self.assertNotIn("-colorspace", out_part)
        self.assertIn("-colorspace", cmd[:cmd.index("pipe:0")])
        self.assertEqual(cmd[cmd.index("-c:a") + 1], "copy")

    def test_x265_tagged_hvc1(self):
        cmd = media.encode_command("/o.mp4", 640, 320, Fraction(30), "libx265", 20)
        self.assertEqual(cmd[cmd.index("-tag:v") + 1], "hvc1")

    def test_remux_is_stream_copy_of_both_lenses(self):
        cmd = media.remux_command(_info(), "/o.mp4")
        self.assertEqual(cmd[cmd.index("-c") + 1], "copy")
        self.assertIn("0:0", cmd)
        self.assertIn("0:1", cmd)
        self.assertIn("0:a?", cmd)


class BackendTest(unittest.TestCase):
    def test_cuda_and_vulkan_decode_scale_on_gpu_and_stack_on_cpu(self):
        for hw, scaler in (("cuda", "scale_cuda=w=1920:h=1920:format=nv12"), ("vulkan", "scale_vulkan=w=1920:h=1920")):
            cmd = media.decode_command(_info(), 0.0, 1920, hw)
            self.assertEqual(cmd[cmd.index("-init_hw_device") + 1].split("=")[0], hw)
            self.assertEqual(cmd[cmd.index("-hwaccel") + 1], hw)
            fc = cmd[cmd.index("-filter_complex") + 1]
            self.assertIn(scaler, fc)
            self.assertEqual(fc.count("hwdownload,format=nv12"), 2)
            self.assertIn("[a][b]hstack=inputs=2[out]", fc)

    def test_full_resolution_still_converts_to_nv12_on_gpu(self):
        for hw in ("vaapi", "cuda", "vulkan"):
            fc = media.decode_command(_info(), 0.0, 3840, hw)
            fc = fc[fc.index("-filter_complex") + 1]
            self.assertIn("w=3840:h=3840", fc)

    def test_nvenc_encode_uses_constant_quality(self):
        cmd = media.encode_command("/o.mp4", 1920, 1080, Fraction(30), "hevc_nvenc", 21)
        self.assertEqual(cmd[cmd.index("-cq") + 1], "21")
        self.assertEqual(cmd[cmd.index("-rc") + 1], "vbr")
        self.assertNotIn("hwupload", " ".join(cmd))
        self.assertNotIn("hvc1", cmd)

    def test_vulkan_encode_uploads_to_its_own_device(self):
        cmd = media.encode_command("/o.mp4", 1920, 1080, Fraction(30), "hevc_vulkan", 21)
        self.assertEqual(cmd[cmd.index("-filter_hw_device") + 1], "enc")
        self.assertIn("vulkan=enc:", cmd[cmd.index("-init_hw_device") + 1])
        self.assertEqual(cmd[cmd.index("-rc_mode") + 1], "cqp")
        self.assertIn("format=nv12,hwupload", cmd)
        self.assertNotIn("hvc1", cmd)

    def test_frame_size_limits(self):
        self.assertEqual(media.max_frame_size("h264_vulkan"), 4096)
        self.assertEqual(media.max_frame_size("h264_nvenc"), 4096)
        self.assertEqual(media.max_frame_size("hevc_vaapi"), 8192)
        self.assertIsNone(media.max_frame_size("libx264"))

    def test_detect_prefers_choice_then_falls_back_in_auto_order(self):
        works = {"cuda": False, "vaapi": True, "vulkan": True}
        with mock.patch.object(media, "hwaccel_works", lambda info, hw: works.get(hw, True)), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EXT360_HWACCEL", None)
            self.assertEqual(media.detect_hwaccel(_info(), "vulkan"), "vulkan")
            self.assertEqual(media.detect_hwaccel(_info(), "cuda"), "vaapi")
            self.assertEqual(media.detect_hwaccel(_info(), "auto"), "vaapi")
            self.assertEqual(media.detect_hwaccel(_info(), "none"), "none")
            works["vaapi"] = works["vulkan"] = False
            self.assertEqual(media.detect_hwaccel(_info(), "auto"), "none")
            os.environ["EXT360_HWACCEL"] = "none"
            works["vaapi"] = True
            self.assertEqual(media.detect_hwaccel(_info(), "vaapi"), "none")
            os.environ.pop("EXT360_HWACCEL")

    def test_default_encoder_matches_decoder_api(self):
        ok = {"hevc_nvenc": False, "hevc_vaapi": True, "hevc_vulkan": True, "libx264": True}
        with mock.patch.object(media, "encoder_works", lambda e: ok.get(e, False)):
            self.assertEqual(media.default_encoder("vulkan"), "hevc_vulkan")
            self.assertEqual(media.default_encoder("vaapi"), "hevc_vaapi")
            self.assertEqual(media.default_encoder("cuda"), "hevc_vaapi")  # NVENC missing
            self.assertEqual(media.default_encoder(None), "hevc_vaapi")


class ProResTest(unittest.TestCase):
    def test_prores_cpu_command(self):
        cmd = media.encode_command("/o.mov", 1920, 1080, Fraction(30), "prores_ks", 20, audio="/a.m4a",
                                   prores_profile="hq")
        self.assertEqual(cmd[cmd.index("-pix_fmt") + 1], "yuv422p10le")
        self.assertEqual(cmd[cmd.index("-profile:v") + 1], "3")
        self.assertEqual(cmd[cmd.index("-vendor") + 1], "apl0")
        self.assertEqual(cmd[-3:], ["-f", "mov", "/o.mov"])
        self.assertNotIn("-crf", cmd)
        self.assertNotIn("-qp", cmd)
        self.assertEqual(cmd[cmd.index("-c:a") + 1], "copy")

    def test_prores_4444_uses_full_chroma(self):
        cmd = media.encode_command("/o.mov", 1920, 1080, Fraction(30), "prores_ks", 20, prores_profile="4444xq")
        self.assertEqual(cmd[cmd.index("-pix_fmt") + 1], "yuv444p10le")
        self.assertEqual(cmd[cmd.index("-profile:v") + 1], "5")

    def test_prores_vulkan_uploads_10bit_frames(self):
        cmd = media.encode_command("/o.mov", 1920, 1080, Fraction(30), "prores_ks_vulkan", 20, prores_profile="lt")
        self.assertIn("format=yuv422p10le,hwupload", cmd)
        self.assertEqual(cmd[cmd.index("-filter_hw_device") + 1], "enc")
        self.assertEqual(cmd[cmd.index("-profile:v") + 1], "1")

    def test_containers_and_formats(self):
        self.assertEqual(media.container_ext("prores_ks"), ".mov")
        self.assertEqual(media.container_ext("hevc_vaapi"), ".mp4")
        self.assertEqual(media.with_container_ext("/x/clip.mp4", "prores_ks_vulkan"), "/x/clip.mov")
        self.assertEqual(media.with_container_ext("/x/clip.mov", "prores_ks"), "/x/clip.mov")
        self.assertEqual(media.output_pix_fmt("hevc_vulkan", "4444"), "nv12")
        self.assertIsNone(media.max_frame_size("prores_ks_vulkan"))
        self.assertEqual(media.encode_command("/o.mp4", 64, 64, Fraction(30), "libx264", 20)[-3:-1], ["-f", "mp4"])

    def test_frame_sizes(self):
        from ext360.vkrender import frame_bytes

        self.assertEqual(frame_bytes(1920, 1080, "nv12"), 1920 * 1080 * 3 // 2)
        self.assertEqual(frame_bytes(1920, 1080, "yuv422p10le"), 1920 * 1080 * 4)
        self.assertEqual(frame_bytes(1920, 1080, "yuv444p10le"), 1920 * 1080 * 6)
        self.assertEqual(frame_bytes(1920, 1080, "rgba"), 1920 * 1080 * 4)


if __name__ == "__main__":
    unittest.main()
