//! Inject 360° spherical video metadata into MP4 files.
//!
//! Writes both Spherical Video V1 (a Google `uuid` box with GSpherical RDF/XML
//! inside the video `trak`) and Spherical Video V2 (`st3d` + `sv3d` inside the
//! video sample entry). Only `moov` is parsed/rebuilt in memory; every other
//! top-level box (notably `mdat`) is streamed.
//!
//! Caveat: fragmented MP4 (`moof`/`traf` with absolute base_data_offset) is not
//! adjusted; only `stco`/`co64` chunk offsets are shifted.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};

pub const SPHERICAL_V1_UUID: [u8; 16] =
    [0xff, 0xcc, 0x82, 0x63, 0xf8, 0x55, 0x4a, 0x93, 0x88, 0x14, 0x58, 0x7a, 0x02, 0x52, 0x1f, 0xdd];
pub const STITCHING_SOFTWARE: &str = "ext360";
pub const V2_SOURCE: &str = "ext360";
/// VisualSampleEntry bytes before child boxes.
const VISUAL_ENTRY_FIXED: usize = 78;
const MAX_U32: u64 = 0xFFFF_FFFF;

// ---- box helpers ----------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct BoxRef {
    typ: [u8; 4],
    /// Payload start.
    ps: usize,
    /// Box end.
    be: usize,
    /// Box start.
    bs: usize,
}

/// Boxes in `buf[start..end]`; yields an error (then stops) on a corrupt box.
struct Boxes<'a> {
    buf: &'a [u8],
    pos: usize,
    end: usize,
    done: bool,
}

fn boxes(buf: &[u8], start: usize, end: usize) -> Boxes<'_> {
    Boxes { buf, pos: start, end: end.min(buf.len()), done: false }
}

impl Iterator for Boxes<'_> {
    type Item = Result<BoxRef>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.pos + 8 > self.end {
            return None;
        }
        let (buf, pos, end) = (self.buf, self.pos, self.end);
        let typ: [u8; 4] = buf[pos + 4..pos + 8].try_into().unwrap();
        let mut size = be_u32(buf, pos) as u64;
        let mut hdr = 8u64;
        if size == 1 {
            if pos + 16 > end {
                self.done = true;
                return Some(Err(anyhow!("truncated largesize box")));
            }
            size = be_u64(buf, pos + 8);
            hdr = 16;
        } else if size == 0 {
            size = (end - pos) as u64;
        }
        if size < hdr || pos as u64 + size > end as u64 {
            self.done = true;
            return Some(Err(anyhow!("corrupt box {:?} at {pos}", String::from_utf8_lossy(&typ))));
        }
        let be = pos + size as usize;
        self.pos = be;
        Some(Ok(BoxRef { typ, ps: pos + hdr as usize, be, bs: pos }))
    }
}

fn be_u32(b: &[u8], i: usize) -> u32 {
    u32::from_be_bytes(b[i..i + 4].try_into().unwrap())
}

fn be_u64(b: &[u8], i: usize) -> u64 {
    u64::from_be_bytes(b[i..i + 8].try_into().unwrap())
}

/// Bounds-checked big-endian reads (failing past the end of the buffer).
fn get_u32(b: &[u8], i: usize) -> Result<u32> {
    b.get(i..i + 4).map(|s| u32::from_be_bytes(s.try_into().unwrap())).ok_or_else(|| anyhow!("truncated box"))
}

fn mk(typ: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let size = 8 + payload.len() as u64;
    let mut out = Vec::with_capacity(payload.len() + 16);
    if size > MAX_U32 {
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(typ);
        out.extend_from_slice(&(16 + payload.len() as u64).to_be_bytes());
    } else {
        out.extend_from_slice(&(size as u32).to_be_bytes());
        out.extend_from_slice(typ);
    }
    out.extend_from_slice(payload);
    out
}

fn fullbox(typ: &[u8; 4], body: &[u8], version: u8, flags: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(4 + body.len());
    p.push(version);
    p.extend_from_slice(&flags.to_be_bytes()[1..]);
    p.extend_from_slice(body);
    mk(typ, &p)
}

/// (type, box_start, box_end) of the top-level boxes.
fn scan_top(f: &mut File, filesize: u64) -> Result<Vec<([u8; 4], u64, u64)>> {
    let mut out = Vec::new();
    let mut pos = 0u64;
    while pos + 8 <= filesize {
        f.seek(SeekFrom::Start(pos))?;
        let mut head = [0u8; 16];
        let n = read_up_to(f, &mut head)?;
        let typ: [u8; 4] = head[4..8].try_into().unwrap();
        let mut size = be_u32(&head, 0) as u64;
        let hdr;
        if size == 1 {
            if n < 16 {
                break;
            }
            size = be_u64(&head, 8);
            hdr = 16;
        } else {
            hdr = 8;
            if size == 0 {
                size = filesize - pos;
            }
        }
        if size < hdr || pos.checked_add(size).is_none_or(|e| e > filesize) {
            if out.is_empty() {
                bail!("not a valid MP4 file");
            }
            break; // trailing garbage
        }
        out.push((typ, pos, pos + size));
        pos += size;
    }
    Ok(out)
}

fn read_up_to(f: &mut File, buf: &mut [u8]) -> io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match f.read(&mut buf[n..])? {
            0 => break,
            k => n += k,
        }
    }
    Ok(n)
}

// ---- metadata box builders --------------------------------------------------------------

fn v1_box() -> Vec<u8> {
    let xml = format!(
        "<?xml version=\"1.0\"?><rdf:SphericalVideo\n\
         xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"\n\
         xmlns:GSpherical=\"http://ns.google.com/videos/1.0/spherical/\">\
         <GSpherical:Spherical>true</GSpherical:Spherical>\
         <GSpherical:Stitched>true</GSpherical:Stitched>\
         <GSpherical:StitchingSoftware>{STITCHING_SOFTWARE}</GSpherical:StitchingSoftware>\
         <GSpherical:ProjectionType>equirectangular</GSpherical:ProjectionType>\
         </rdf:SphericalVideo>"
    );
    let mut p = SPHERICAL_V1_UUID.to_vec();
    p.extend_from_slice(xml.as_bytes());
    mk(b"uuid", &p)
}

fn v2_boxes() -> Vec<u8> {
    let st3d = fullbox(b"st3d", &[0], 0, 0); // mono
    let mut src = V2_SOURCE.as_bytes().to_vec();
    src.push(0);
    let svhd = fullbox(b"svhd", &src, 0, 0);
    let prhd = fullbox(b"prhd", &[0u8; 12], 0, 0); // 16.16 yaw/pitch/roll
    let equi = fullbox(b"equi", &[0u8; 16], 0, 0); // bounds t/b/l/r
    let proj = mk(b"proj", &[prhd, equi].concat());
    let sv3d = mk(b"sv3d", &[svhd, proj].concat());
    [st3d, sv3d].concat()
}

// ---- moov rewriting -------------------------------------------------------------------

struct Ctx {
    shift: i64,
    moov_off: u64,
    v1: Vec<u8>,
    v2: Vec<u8>,
    /// First video trak already handled.
    done: bool,
    /// Current trak is the injection target.
    inject: bool,
    /// Indexes of chunk-offset boxes upgraded to co64.
    upgraded: HashSet<usize>,
    prev_upgraded: HashSet<usize>,
    idx: usize,
}

fn is_video_trak(buf: &[u8], start: usize, end: usize) -> Result<bool> {
    for b in boxes(buf, start, end) {
        let b = b?;
        if &b.typ != b"mdia" {
            continue;
        }
        for c in boxes(buf, b.ps, b.be) {
            let c = c?;
            if &c.typ == b"hdlr" && c.be - c.ps >= 12 {
                return Ok(&buf[c.ps + 8..c.ps + 12] == b"vide");
            }
        }
    }
    Ok(false)
}

/// Shift stco/co64 entries >= `moov_off` by `shift`; upgrade to co64 when needed
/// (or when `force64`). Returns the new box type and payload.
fn rewrite_chunk_offsets(typ: &[u8; 4], payload: &[u8], shift: i64, moov_off: u64, force64: bool) -> Result<([u8; 4], Vec<u8>)> {
    let ver_flags = get_u32(payload, 0)?;
    let count = get_u32(payload, 4)? as usize;
    let wide = typ == b"co64";
    let need = 8 + count * if wide { 8 } else { 4 };
    if payload.len() < need {
        bail!("truncated {} box", String::from_utf8_lossy(typ));
    }
    let mut vals: Vec<u64> = (0..count)
        .map(|i| if wide { be_u64(payload, 8 + i * 8) } else { be_u32(payload, 8 + i * 4) as u64 })
        .collect();
    if shift != 0 {
        for v in &mut vals {
            if *v >= moov_off {
                *v = v.checked_add_signed(shift).ok_or_else(|| anyhow!("chunk offset out of range"))?;
            }
        }
    }
    let mut out = Vec::with_capacity(8 + count * 8);
    out.extend_from_slice(&ver_flags.to_be_bytes());
    out.extend_from_slice(&(count as u32).to_be_bytes());
    if wide || force64 || vals.iter().any(|&v| v > MAX_U32) {
        for v in vals {
            out.extend_from_slice(&v.to_be_bytes());
        }
        Ok((*b"co64", out))
    } else {
        for v in vals {
            out.extend_from_slice(&(v as u32).to_be_bytes());
        }
        Ok((*b"stco", out))
    }
}

fn rewrite_stsd(buf: &[u8], ps: usize, be: usize, ctx: &Ctx) -> Result<Vec<u8>> {
    let mut out = buf[ps..(ps + 8).min(be)].to_vec(); // version/flags + entry_count
    for e in boxes(buf, ps + 8, be) {
        let e = e?;
        let fixed_end = (e.ps + VISUAL_ENTRY_FIXED).min(e.be);
        let mut payload = buf[e.ps..fixed_end].to_vec();
        for k in boxes(buf, e.ps + VISUAL_ENTRY_FIXED, e.be) {
            let k = k?;
            if &k.typ == b"st3d" || &k.typ == b"sv3d" {
                continue;
            }
            payload.extend_from_slice(&buf[k.bs..k.be]);
        }
        payload.extend_from_slice(&ctx.v2);
        out.extend(mk(&e.typ, &payload));
    }
    Ok(out)
}

fn rewrite_container(buf: &[u8], ps: usize, be: usize, ctx: &mut Ctx, parent: &[u8; 4]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for b in boxes(buf, ps, be) {
        let b = b?;
        let t = &b.typ;
        if parent == b"trak" && t == b"uuid" && ctx.inject && buf.get(b.ps..b.ps + 16) == Some(&SPHERICAL_V1_UUID[..]) {
            continue;
        }
        if t == b"trak" {
            let is_video = is_video_trak(buf, b.ps, b.be)?;
            ctx.inject = is_video && !ctx.done;
            if ctx.inject {
                ctx.done = true;
            }
            let body = rewrite_container(buf, b.ps, b.be, ctx, b"trak")?;
            ctx.inject = false;
            out.extend(mk(t, &body));
        } else if t == b"mdia" || t == b"minf" || t == b"stbl" {
            let body = rewrite_container(buf, b.ps, b.be, ctx, t)?;
            out.extend(mk(t, &body));
        } else if t == b"stsd" && ctx.inject {
            out.extend(mk(t, &rewrite_stsd(buf, b.ps, b.be, ctx)?));
        } else if t == b"stco" || t == b"co64" {
            let i = ctx.idx;
            ctx.idx += 1;
            let force = ctx.prev_upgraded.contains(&i);
            let (nt, body) = rewrite_chunk_offsets(t, &buf[b.ps..b.be], ctx.shift, ctx.moov_off, force)?;
            if &nt == b"co64" {
                ctx.upgraded.insert(i);
            }
            out.extend(mk(&nt, &body));
        } else {
            out.extend_from_slice(&buf[b.bs..b.be]);
            if parent == b"trak" && t == b"tkhd" && ctx.inject {
                out.extend_from_slice(&ctx.v1);
            }
        }
    }
    Ok(out)
}

/// New `moov` box (header included). Iterates until the chunk-offset shift
/// matches the size change (co64 upgrades can grow it further).
fn build_moov(moov_payload: &[u8], moov_off: u64, old_size: u64) -> Result<Vec<u8>> {
    let mut shift = 0i64;
    let mut prev_upgraded = HashSet::new();
    for _ in 0..8 {
        let mut ctx = Ctx {
            shift,
            moov_off,
            v1: v1_box(),
            v2: v2_boxes(),
            done: false,
            inject: false,
            upgraded: HashSet::new(),
            prev_upgraded: prev_upgraded.clone(),
            idx: 0,
        };
        let body = rewrite_container(moov_payload, 0, moov_payload.len(), &mut ctx, b"moov")?;
        if !ctx.done {
            bail!("no video track found");
        }
        let new = mk(b"moov", &body);
        let delta = new.len() as i64 - old_size as i64;
        if delta == shift {
            return Ok(new);
        }
        shift = delta;
        prev_upgraded.extend(ctx.upgraded);
    }
    bail!("moov size did not converge")
}

// ---- public API -------------------------------------------------------------------------

fn copy_range(src: &mut File, dst: &mut File, start: u64, end: u64) -> Result<()> {
    src.seek(SeekFrom::Start(start))?;
    let n = end - start;
    let copied = io::copy(&mut (&*src).take(n), dst)?;
    if copied != n {
        bail!("unexpected end of file");
    }
    Ok(())
}

/// (moov start, moov end, moov payload).
fn find_moov(f: &mut File, filesize: u64) -> Result<(u64, u64, Vec<u8>)> {
    for (typ, s, e) in scan_top(f, filesize)? {
        if &typ == b"moov" {
            f.seek(SeekFrom::Start(s))?;
            let mut head = [0u8; 4];
            f.read_exact(&mut head)?;
            let hdr = if u32::from_be_bytes(head) == 1 { 16 } else { 8 };
            f.seek(SeekFrom::Start(s + hdr))?;
            let mut payload = vec![0u8; (e - s - hdr) as usize];
            f.read_exact(&mut payload)?;
            return Ok((s, e, payload));
        }
    }
    bail!("no moov box found")
}

/// Add Spherical Video V1 and V2 metadata (mono, equirectangular) to the first
/// video track of an MP4, rewriting it in place through a temporary file in the
/// same directory. Existing spherical boxes on that track are replaced, so
/// injecting twice is harmless.
pub fn inject_spherical(path: &Path) -> Result<()> {
    let filesize = fs::metadata(path).with_context(|| format!("{}", path.display()))?.len();

    let mut src = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let (moov_off, moov_end, payload) = find_moov(&mut src, filesize)?;
    let new_moov = build_moov(&payload, moov_off, moov_end - moov_off)?;
    drop(payload);

    let target_abs = std::path::absolute(path)?;
    let dir = target_abs.parent().unwrap_or(Path::new("/"));
    let (tmp, mut dst) = create_temp(dir)?;
    let result = (|| -> Result<()> {
        copy_range(&mut src, &mut dst, 0, moov_off)?;
        dst.write_all(&new_moov)?;
        copy_range(&mut src, &mut dst, moov_end, filesize)?;
        dst.flush()?;
        drop(dst);
        if let Ok(m) = fs::metadata(path) {
            let _ = fs::set_permissions(&tmp, m.permissions());
        }
        fs::rename(&tmp, &target_abs).with_context(|| format!("replacing {}", target_abs.display()))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

fn create_temp(dir: &Path) -> Result<(PathBuf, File)> {
    for _ in 0..100 {
        let p = dir.join(format!(".spherical-{}{}.tmp", crate::project::new_id(), crate::project::new_id()));
        match fs::OpenOptions::new().write(true).create_new(true).open(&p) {
            Ok(f) => return Ok((p, f)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).with_context(|| format!("creating a temporary file in {}", dir.display())),
        }
    }
    bail!("could not create a temporary file in {}", dir.display())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn work_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ext360-spherical-{}-{}", name, crate::project::new_id()));
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn have_ffmpeg() -> bool {
        let ok = |b: &str| Command::new(b).arg("-version").output().is_ok_and(|o| o.status.success());
        ok("ffmpeg") && ok("ffprobe")
    }

    fn make_video(path: &Path, codec: &str, faststart: bool) {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=512x256:d=2:r=25", "-f", "lavfi", "-i", "sine=d=2"]);
        cmd.args(["-c:v", codec, "-pix_fmt", "yuv420p", "-c:a", "aac"]);
        if codec == "libx265" {
            cmd.args(["-tag:v", "hvc1", "-x265-params", "log-level=error"]);
        }
        if faststart {
            cmd.args(["-movflags", "+faststart"]);
        }
        let o = cmd.arg(path).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    }

    fn framemd5(path: &Path) -> Vec<String> {
        let o = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(path)
            .args(["-map", "0", "-f", "framemd5", "-"])
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(o.status.success() && err.trim().is_empty(), "{err}");
        String::from_utf8_lossy(&o.stdout).lines().filter(|l| !l.starts_with('#')).map(str::to_string).collect()
    }

    fn probe(path: &Path) -> serde_json::Value {
        let o = Command::new("ffprobe")
            .args(["-v", "error", "-show_streams", "-show_format", "-of", "json"])
            .arg(path)
            .output()
            .unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        serde_json::from_slice(&o.stdout).unwrap()
    }

    /// (uuid, st3d, sv3d) spherical boxes in the file.
    fn box_counts(path: &Path) -> (usize, usize, usize) {
        let d = fs::read(path).unwrap();
        let n = |pat: &[u8]| d.windows(pat.len()).filter(|w| *w == pat).count();
        (n(&SPHERICAL_V1_UUID), n(b"st3d"), n(b"sv3d"))
    }

    fn spherical_side_data(path: &Path) -> Vec<serde_json::Value> {
        let p = probe(path);
        let v = p["streams"].as_array().unwrap().iter().find(|s| s["codec_type"] == "video").unwrap().clone();
        v["side_data_list"]
            .as_array()
            .map(|a| a.iter().filter(|d| d["side_data_type"] == "Spherical Mapping").cloned().collect())
            .unwrap_or_default()
    }

    fn check_variant(codec: &str, faststart: bool) {
        if !have_ffmpeg() {
            eprintln!("ffmpeg not found; skipping");
            return;
        }
        let dir = work_dir(&format!("{codec}-{faststart}"));
        let path = dir.join("video.mp4");
        make_video(&path, codec, faststart);
        let before = framemd5(&path);
        let duration = probe(&path)["format"]["duration"].clone();
        assert!(spherical_side_data(&path).is_empty());

        inject_spherical(&path).unwrap();
        let sd = spherical_side_data(&path);
        assert_eq!(sd.len(), 1);
        assert_eq!(sd[0]["projection"], "equirectangular");
        assert_eq!(box_counts(&path), (1, 1, 1));
        // decodes to identical frames (proves chunk offsets are right)
        assert_eq!(framemd5(&path), before);
        assert_eq!(probe(&path)["format"]["duration"], duration);

        // idempotent
        inject_spherical(&path).unwrap();
        assert_eq!(box_counts(&path), (1, 1, 1));
        assert_eq!(framemd5(&path), before);
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn h264_nofaststart() {
        check_variant("libx264", false);
    }

    #[test]
    fn h264_faststart() {
        check_variant("libx264", true);
    }

    #[test]
    fn h265_nofaststart() {
        check_variant("libx265", false);
    }

    #[test]
    fn h265_faststart() {
        check_variant("libx265", true);
    }

    /// moov as last box with size==0 (extends to EOF).
    #[test]
    fn moov_size_zero() {
        if !have_ffmpeg() {
            return;
        }
        let dir = work_dir("sz0");
        let src = dir.join("src.mp4");
        make_video(&src, "libx264", false);
        let before = framemd5(&src);
        let mut data = fs::read(&src).unwrap();
        let mut pos = 0;
        loop {
            assert!(pos < data.len(), "no moov");
            let size = be_u32(&data, pos) as usize;
            if &data[pos + 4..pos + 8] == b"moov" {
                data[pos..pos + 4].copy_from_slice(&0u32.to_be_bytes());
                break;
            }
            pos += size;
        }
        fs::write(&src, &data).unwrap();
        inject_spherical(&src).unwrap();
        assert_eq!(framemd5(&src), before);
        assert_eq!(box_counts(&src), (1, 1, 1));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn co64_upgrade() {
        let mut payload = Vec::new();
        for v in [0u32, 2, 100, 0xFFFFFF00] {
            payload.extend_from_slice(&v.to_be_bytes());
        }
        let (t, p) = rewrite_chunk_offsets(b"stco", &payload, 0x1000, 50, false).unwrap();
        assert_eq!(&t, b"co64");
        assert_eq!((be_u32(&p, 0), be_u32(&p, 4), be_u64(&p, 8), be_u64(&p, 16)), (0, 2, 100 + 0x1000, 0xFFFFFF00 + 0x1000));
        let (t, p) = rewrite_chunk_offsets(b"stco", &payload, 16, 200, false).unwrap();
        assert_eq!(&t, b"stco");
        assert_eq!((be_u32(&p, 0), be_u32(&p, 4), be_u32(&p, 8), be_u32(&p, 12)), (0, 2, 100, 0xFFFFFF10));
        // forced upgrade keeps 64-bit even when values fit
        let (t, _) = rewrite_chunk_offsets(b"stco", &payload, 0, 0, true).unwrap();
        assert_eq!(&t, b"co64");
    }

    #[test]
    fn missing_file() {
        assert!(inject_spherical(Path::new("/nonexistent/x.mp4")).is_err());
    }

    #[test]
    fn largesize_box_header() {
        let b = mk(b"free", &[1, 2, 3]);
        assert_eq!(b, [0, 0, 0, 11, b'f', b'r', b'e', b'e', 1, 2, 3]);
        let fb = fullbox(b"st3d", &[2], 0, 0x010203);
        assert_eq!(fb, [0, 0, 0, 13, b's', b't', b'3', b'd', 0, 1, 2, 3, 2]);
    }
}
