import os
import struct
import tempfile
import unittest

from ext360.insv import TRAILER_MAGIC, _decode_protobuf, read_metadata, read_trailer_records

# Optional real-footage check: point EXT360_SAMPLE at a dual-lens .insv (e.g. from an X5).
SAMPLE = os.environ.get("EXT360_SAMPLE", "")


def _pb_str(field: int, s: str) -> bytes:
    b = s.encode()
    return bytes([(field << 3) | 2, len(b)]) + b


def _pb_varint(field: int, v: int) -> bytes:
    out = bytearray([(field << 3) | 0])
    while True:
        byte = v & 0x7F
        v >>= 7
        out.append(byte | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _fake_insv(path: str, meta: bytes) -> None:
    """MP4-ish prefix + Insta360 trailer: [record data][fmt id size] ... [pad32][size][ver][magic]."""
    record = meta + struct.pack("<BBI", 0x01, 0x01, len(meta))
    tail_len = 32 + 4 + 4 + 32
    extra = len(record) + tail_len
    with open(path, "wb") as fh:
        fh.write(b"\x00\x00\x00\x08free")
        fh.write(record)
        fh.write(b"\x00" * 32 + struct.pack("<II", extra, 3) + TRAILER_MAGIC)


class TrailerTest(unittest.TestCase):
    def test_protobuf_decoding(self):
        buf = _pb_str(2, "Insta360 X5") + _pb_varint(7, 20260707135751) + _pb_str(5, "2_1_2_3")
        d = _decode_protobuf(buf)
        self.assertEqual(d[2], "Insta360 X5")
        self.assertEqual(d[7], 20260707135751)
        self.assertEqual(d[5], "2_1_2_3")

    def test_synthetic_trailer(self):
        meta = _pb_str(1, "SERIAL1") + _pb_str(2, "Insta360 X5") + _pb_str(3, "v1.0")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.insv")
            _fake_insv(p, meta)
            recs = read_trailer_records(p)
            self.assertEqual([(r[0], r[1]) for r in recs], [(1, 1)])
            m = read_metadata(p)
        self.assertEqual(m[2], "Insta360 X5")
        self.assertEqual(m[1], "SERIAL1")

    def test_plain_mp4_has_no_trailer(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.mp4")
            with open(p, "wb") as fh:
                fh.write(b"\x00" * 200)
            self.assertEqual(read_trailer_records(p), [])
            self.assertEqual(read_metadata(p), {})

    @unittest.skipUnless(SAMPLE and os.path.exists(SAMPLE), "set EXT360_SAMPLE to an .insv file to run")
    def test_sample_file(self):
        from ext360.insv import probe

        i = probe(SAMPLE)
        self.assertEqual(i.layout, "dual_stream")
        self.assertEqual(i.lens_size, 3840)
        self.assertEqual(i.camera, "Insta360 X5")
        self.assertIn(5, i.calibration)


if __name__ == "__main__":
    unittest.main()
