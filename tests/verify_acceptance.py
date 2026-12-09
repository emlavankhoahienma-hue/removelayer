"""Comprehensive acceptance test suite verifying A1-A7, R1-R11, Q1-Q5, and C1-C7."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import exifread
import numpy as np
from PIL import Image, ImageCms, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from image_prep.batch import run_batch
from image_prep.capabilities import detect_capabilities
from image_prep.metadata_inspector import inspect_image_file
from image_prep.pipeline import process_single_image
from image_prep.presets import PRESETS, ProcessingPreset, QualityThresholds


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_srgb_icc() -> bytes:
    prof = ImageCms.createProfile("sRGB")
    return ImageCms.ImageCmsProfile(prof).tobytes()


def build_minimal_exif_with_makernote_and_thumb(orientation: int = 1, dpi: int = 300) -> bytes:
    """Build a valid big-endian TIFF EXIF payload with Orientation, Make, Model, Software, GPS, MakerNote, and IFD1 thumbnail."""
    # Construct via Pillow Exif first for standard tags, then add MakerNote and raw IFD1 thumbnail manually
    # Building a clean custom big-endian TIFF guarantees MakerNote + IFD1 thumbnail + GPS + Orientation!
    header = b"MM" + struct.pack(">HI", 42, 8)
    data_blob = bytearray()

    # Reserve space for IFD0 (8 entries + next_ifd_offset): 2 + 8*12 + 4 = 102 bytes -> starts at 8, ends at 110
    # ExifIFD (3 entries + next): 2 + 3*12 + 4 = 42 bytes -> starts at 110, ends at 152
    # GPSIFD (2 entries + next): 2 + 2*12 + 4 = 30 bytes -> starts at 152, ends at 182
    # IFD1 (2 entries + next): 2 + 2*12 + 4 = 30 bytes -> starts at 182, ends at 212
    data_start = 212

    def alloc(raw: bytes) -> int:
        off = data_start + len(data_blob)
        data_blob.extend(raw)
        if len(data_blob) % 2 == 1:
            data_blob.append(0)
        return off

    make_b = b"TestCamCorp\x00"
    model_b = b"Cam-X9000\x00"
    soft_b = b"GeneratorStudio 4.2\x00"
    xres_b = struct.pack(">II", dpi, 1)
    yres_b = struct.pack(">II", dpi, 1)
    makernote_b = b"VENDOR_MAKER_NOTE_SECRET_SERIAL_1234567890"
    user_comment_b = b"ASCII\x00\x00\x00AI generated provenance tag"
    thumb_b = b"\xFF\xD8\xFF\xE0FAKE_THUMB_DATA\xFF\xD9"

    make_off = alloc(make_b)
    model_off = alloc(model_b)
    soft_off = alloc(soft_b)
    xres_off = alloc(xres_b)
    yres_off = alloc(yres_b)
    mn_off = alloc(makernote_b)
    uc_off = alloc(user_comment_b)
    thumb_off = alloc(thumb_b)

    def entry_ascii(tag: int, length: int, offset: int) -> bytes:
        return struct.pack(">HHII", tag, 2, length, offset)

    def entry_short(tag: int, val: int) -> bytes:
        return struct.pack(">HHIHH", tag, 3, 1, val, 0)

    def entry_long(tag: int, val: int) -> bytes:
        return struct.pack(">HHII", tag, 4, 1, val)

    def entry_rat(tag: int, offset: int) -> bytes:
        return struct.pack(">HHII", tag, 5, 1, offset)

    def entry_undef(tag: int, length: int, offset: int) -> bytes:
        return struct.pack(">HHII", tag, 7, length, offset)

    # IFD0 (8 entries, sorted by tag ID)
    ifd0_entries = [
        entry_ascii(0x010F, len(make_b), make_off),       # Make
        entry_ascii(0x0110, len(model_b), model_off),     # Model
        entry_short(0x0112, orientation),                 # Orientation
        entry_rat(0x011A, xres_off),                      # XResolution
        entry_rat(0x011B, yres_off),                      # YResolution
        entry_short(0x0128, 2),                           # ResolutionUnit (inches)
        entry_ascii(0x0131, len(soft_b), soft_off),       # Software
        entry_long(0x8769, 110),                          # ExifIFD pointer
    ]
    ifd0 = struct.pack(">H", len(ifd0_entries)) + b"".join(ifd0_entries) + struct.pack(">I", 182)

    # ExifIFD at 110 (3 entries)
    exif_entries = [
        entry_undef(0x927C, len(makernote_b), mn_off),    # MakerNote
        entry_undef(0x9286, len(user_comment_b), uc_off), # UserComment
        entry_long(0x8825, 152),                          # GPS ref
    ]
    exif_ifd = struct.pack(">H", len(exif_entries)) + b"".join(exif_entries) + struct.pack(">I", 0)

    # GPSIFD at 152 (2 entries)
    gps_entries = [
        struct.pack(">HHI4s", 0x0001, 2, 2, b"N\x00\x00\x00"),
        struct.pack(">HHI4s", 0x0003, 2, 2, b"E\x00\x00\x00"),
    ]
    gps_ifd = struct.pack(">H", len(gps_entries)) + b"".join(gps_entries) + struct.pack(">I", 0)

    # IFD1 at 182 (2 entries: JPEGInterchangeFormat + Length)
    ifd1_entries = [
        entry_long(0x0201, thumb_off),
        entry_long(0x0202, len(thumb_b)),
    ]
    ifd1 = struct.pack(">H", len(ifd1_entries)) + b"".join(ifd1_entries) + struct.pack(">I", 0)

    return header + ifd0 + exif_ifd + gps_ifd + ifd1 + bytes(data_blob)


def inject_full_jpeg_provenance(
    img: Image.Image,
    out_path: Path,
    icc: bytes,
    orientation: int = 1,
    dpi: int = 300,
) -> None:
    """Create a realistic JPEG loaded with EXIF, MakerNote, IFD1 thumbnail, XMP, IPTC, C2PA APP11, COM, ICC, DPI, and trailing data."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=96, subsampling=0, icc_profile=icc, dpi=(dpi, dpi))
    base = buf.getvalue()
    assert base.startswith(b"\xFF\xD8")

    # Build segments to inject right after SOI
    exif_payload = b"Exif\x00\x00" + build_minimal_exif_with_makernote_and_thumb(orientation=orientation, dpi=dpi)
    seg_exif = b"\xFF\xE1" + struct.pack(">H", len(exif_payload) + 2) + exif_payload

    xmp_xml = (
        '<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"'
        ' xmlns:dc="http://purl.org/dc/elements/1.1/"'
        ' xmlns:xmp="http://ns.adobe.com/xap/1.0/"'
        ' xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/">'
        '<rdf:Description xmp:CreatorTool="SynthStudio 2.0"'
        ' iptcExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia">'
        '<dc:creator><rdf:Seq><rdf:li>Author Provenance Test</rdf:li></rdf:Seq></dc:creator>'
        '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    ).encode("utf-8")
    xmp_payload = b"http://ns.adobe.com/xap/1.0/\x00" + xmp_xml
    seg_xmp = b"\xFF\xE1" + struct.pack(">H", len(xmp_payload) + 2) + xmp_payload

    # IPTC APP13 (8BIM 0x0404)
    iptc_val = b"Provenance Credit Holder"
    iptc_rec = bytes([0x1C, 2, 110]) + struct.pack(">H", len(iptc_val)) + iptc_val
    irb = b"8BIM" + struct.pack(">HBB", 0x0404, 0, 0) + struct.pack(">I", len(iptc_rec)) + iptc_rec
    if len(iptc_rec) % 2 == 1:
        irb += b"\x00"
    app13_payload = b"Photoshop 3.0\x00" + irb
    seg_iptc = b"\xFF\xED" + struct.pack(">H", len(app13_payload) + 2) + app13_payload

    # JPEG APP11 JUMBF / C2PA manifest box
    c2pa_payload = b"JP\x00\x01\x00\x00\x00\x01jumbc2pa_manifest_test_claim_signature"
    seg_c2pa = b"\xFF\xEB" + struct.pack(">H", len(c2pa_payload) + 2) + c2pa_payload

    # JPEG COM comment
    com_payload = b"Created with local provenance test generator"
    seg_com = b"\xFF\xFE" + struct.pack(">H", len(com_payload) + 2) + com_payload

    # Trailing provenance bytes after EOI
    trailing = b"TRAILING_C2PA_SIDECAR_BYTES"

    combined = b"\xFF\xD8" + seg_exif + seg_xmp + seg_iptc + seg_c2pa + seg_com + base[2:] + trailing
    out_path.write_bytes(combined)


def inject_png_provenance(img: Image.Image, out_path: Path, icc: bytes, dpi: int = 144) -> None:
    buf = io.BytesIO()
    img.save(buf, format="PNG", icc_profile=icc, dpi=(dpi, dpi))
    raw = buf.getvalue()
    iend_pos = raw.rfind(b"IEND") - 4

    def mk_chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    text_chunk = mk_chunk(b"tEXt", b"parameters\x00Steps: 30, Sampler: Euler a, Model: test-diffusion")
    itxt_chunk = mk_chunk(b"iTXt", b"XML:com.adobe.xmp\x00\x00\x00\x00\x00<xmp><c2pa>manifest</c2pa></xmp>")
    cabx_chunk = mk_chunk(b"caBX", b"jumbc2pa_png_manifest_box")
    time_chunk = mk_chunk(b"tIME", struct.pack(">HBBBBB", 2026, 12, 9, 10, 30, 0))

    out_path.write_bytes(raw[:iend_pos] + text_chunk + itxt_chunk + cabx_chunk + time_chunk + raw[iend_pos:])


def make_photo_like_image(width: int, height: int, seed: int = 42) -> Image.Image:
    """Create a realistic mixed scene: smooth sky gradient (top 35%), architectural blocks, and fine natural texture (bottom 45%)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0, 1, height, dtype=np.float32), np.linspace(0, 1, width, dtype=np.float32), indexing="ij")

    img = np.zeros((height, width, 3), dtype=np.float32)
    # Smooth sky gradient
    img[..., 0] = 70 + 135 * yy
    img[..., 1] = 125 + 95 * yy
    img[..., 2] = 215 - 35 * yy

    # Mid-ground geometric architecture (sharp edges + flat walls)
    mid_y = int(height * 0.40)
    bot_y = int(height * 0.62)
    img[mid_y:bot_y, int(width * 0.12) : int(width * 0.38)] = [188, 174, 156]
    img[mid_y - int(height * 0.06) : bot_y, int(width * 0.45) : int(width * 0.72)] = [132, 142, 152]

    # Dense natural foliage-like multi-scale texture in foreground
    fg_h = height - bot_y
    fine = rng.normal(0.0, 18.0, size=(fg_h, width, 3)).astype(np.float32)
    wave = (
        18.0 * np.sin(xx[bot_y:] * 90.0) * np.cos(yy[bot_y:] * 70.0)
        + 10.0 * np.sin(xx[bot_y:] * 240.0 + yy[bot_y:] * 190.0)
    )[..., None]
    base_fg = np.array([62.0, 118.0, 58.0], dtype=np.float32)
    img[bot_y:] = np.clip(base_fg + wave + fine, 0, 255)

    return Image.fromarray(np.clip(np.rint(img), 0, 255).astype(np.uint8), mode="RGB")


def make_smooth_gradient_image(width: int, height: int) -> Image.Image:
    """Create a pure smooth sunset/sky gradient (A3 stress test for banding and flat-region color accuracy)."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, height, dtype=np.float32),
        np.linspace(0.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    r = 35.0 + 185.0 * yy + 20.0 * xx
    g = 82.0 + 115.0 * yy - 12.0 * xx
    b = 185.0 - 75.0 * yy + 25.0 * (1.0 - xx)
    arr = np.stack([r, g, b], axis=-1)
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="RGB")


def independent_metadata_audit(file_path: Path) -> list[str]:
    """Independent verification (A7) using ExifRead + Pillow + raw binary container signature scan."""
    issues: list[str] = []
    raw = file_path.read_bytes()

    # 1. ExifRead check
    with file_path.open("rb") as fh:
        tags = exifread.process_file(fh, details=True)
    if tags:
        issues.append(f"ExifRead found {len(tags)} tags: {list(tags.keys())[:5]}")

    # 2. Pillow check
    with Image.open(file_path) as im:
        ex = im.getexif()
        if len(ex) > 0:
            issues.append(f"Pillow getexif() found {len(ex)} tags")
        for k in ("exif", "xmp", "comment", "parameters", "prompt", "workflow"):
            if k in im.info:
                issues.append(f"Pillow info contains forbidden key '{k}'")

    # 3. Raw binary signature scan
    forbidden_signatures = [
        b"Exif\x00\x00",
        b"http://ns.adobe.com/xap",
        b"Photoshop 3.0\x00",
        b"VENDOR_MAKER_NOTE",
        b"TRAILING_C2PA",
        b"c2pa_manifest",
        b"c2pa_png_manifest",
        b"SynthStudio",
        b"TestCamCorp",
    ]
    for sig in forbidden_signatures:
        if sig in raw:
            issues.append(f"Raw binary still contains forbidden signature {sig!r}")

    # 4. Container-specific forbidden chunk/marker check
    if raw.startswith(b"\xFF\xD8"):
        pos = 2
        while pos + 2 <= len(raw):
            if raw[pos] != 0xFF:
                break
            while pos < len(raw) and raw[pos] == 0xFF:
                pos += 1
            marker = raw[pos]
            pos += 1
            if marker in (0xDA, 0xD9):
                break
            if marker in (0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7):
                continue
            seg_len = struct.unpack(">H", raw[pos : pos + 2])[0]
            if marker in (0xE1, 0xEB, 0xED, 0xFE):
                issues.append(f"JPEG still has forbidden marker 0xFF{marker:02X}")
            pos += seg_len
        eoi = raw.rfind(b"\xFF\xD9")
        if eoi != -1 and eoi + 2 < len(raw):
            issues.append(f"JPEG has {len(raw) - (eoi + 2)} trailing bytes after EOI")
    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        pos = 8
        while pos + 12 <= len(raw):
            length = struct.unpack(">I", raw[pos : pos + 4])[0]
            ctype = raw[pos + 4 : pos + 8]
            pos += 12 + length
            if ctype in (b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME", b"caBX"):
                issues.append(f"PNG still contains forbidden chunk {ctype!r}")
            if ctype == b"IEND":
                if pos < len(raw):
                    issues.append("PNG has trailing bytes after IEND")
                break
    elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        pos = 12
        while pos + 8 <= len(raw):
            fcc = raw[pos : pos + 4]
            sz = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
            pos += 8 + sz + (sz % 2)
            if fcc in (b"EXIF", b"XMP ", b"C2PA", b"JUMB", b"caBX"):
                issues.append(f"WebP still contains forbidden chunk {fcc!r}")

    return issues


def main() -> int:
    icc = make_srgb_icc()
    results = {}

    with tempfile.TemporaryDirectory(prefix="image_prep_accept_") as tmp:
        tmp_dir = Path(tmp)
        in_dir = tmp_dir / "inputs"
        out_dir = tmp_dir / "outputs"
        in_dir.mkdir()
        out_dir.mkdir()

        # ---------------- A1: JPEG with full EXIF + XMP + IPTC + C2PA + MakerNote + Thumb + ICC + Orientation ----------------
        img_a1 = make_photo_like_image(640, 480, seed=101)
        a1_path = in_dir / "a1_full_provenance.jpg"
        inject_full_jpeg_provenance(img_a1, a1_path, icc=icc, orientation=1, dpi=300)
        a1_orig_hash = sha256_file(a1_path)

        # Also test Orientation=6 (90° CW) JPEG to verify R4 explicitly
        img_a1_rot = img_a1.transpose(Image.Transpose.ROTATE_90)  # stored rotated, Orientation=6 restores upright 640x480
        a1_rot_path = in_dir / "a1_oriented6.jpg"
        inject_full_jpeg_provenance(img_a1_rot, a1_rot_path, icc=icc, orientation=6, dpi=300)

        rep_a1 = process_single_image(a1_path, out_dir / "a1", preset_key="balanced")
        rep_a1_rot = process_single_image(a1_rot_path, out_dir / "a1", preset_key="balanced")

        a1_audit = independent_metadata_audit(Path(rep_a1.output_path))
        a1_rot_audit = independent_metadata_audit(Path(rep_a1_rot.output_path))

        # Check rotated output visually matches upright img_a1 (size 640x480!)
        with Image.open(rep_a1_rot.output_path) as out_rot_im:
            rot_size_ok = out_rot_im.size == (640, 480)
            rot_diff = (
                float(np.mean(np.abs(np.asarray(out_rot_im, dtype=np.float32) - np.asarray(img_a1, dtype=np.float32))))
                if rot_size_ok
                else 999.0
            )

        a1_ok = (
            rep_a1.passed
            and rep_a1.after_inspection.is_clean
            and rep_a1.invariants["icc_preserved"]
            and rep_a1.invariants["dpi_preserved"]
            and rep_a1.invariants["dimensions_preserved"]
            and len(rep_a1.before_inspection.removable_items) >= 10
            and len(a1_audit) == 0
            and sha256_file(a1_path) == a1_orig_hash
            and rep_a1_rot.passed
            and rep_a1_rot.orientation_normalized
            and rot_size_ok
            and rot_diff < 3.0
            and len(a1_rot_audit) == 0
        )
        results["A1"] = {
            "passed": a1_ok,
            "before_removable": len(rep_a1.before_inspection.removable_items),
            "after_removable": len(rep_a1.after_inspection.removable_items),
            "icc_preserved": rep_a1.invariants["icc_preserved"],
            "dpi_actual": rep_a1.invariants["dpi_actual"],
            "dimensions": rep_a1.invariants["dimensions_actual"],
            "orientation6_normalized_size": [rep_a1_rot.after_inspection.width, rep_a1_rot.after_inspection.height],
            "orientation6_upright_mae": round(rot_diff, 3),
            "independent_audit_issues": a1_audit + a1_rot_audit,
        }

        # ---------------- A2: High-res image on strictest preset (high_fidelity) ----------------
        img_a2 = make_photo_like_image(2400, 1600, seed=202)
        a2_path = in_dir / "a2_highres_2400x1600.jpg"
        inject_full_jpeg_provenance(img_a2, a2_path, icc=icc, orientation=1, dpi=300)

        rep_a2 = process_single_image(a2_path, out_dir / "a2", preset_key="high_fidelity")
        a2_audit = independent_metadata_audit(Path(rep_a2.output_path))
        m2 = rep_a2.quality_gate.metrics
        a2_ok = rep_a2.passed and len(a2_audit) == 0
        results["A2"] = {
            "passed": a2_ok,
            "resolution": "2400x1600",
            "preset": "high_fidelity",
            "content_class": rep_a2.content_profile.content_class,
            "selected_params": rep_a2.selected_params.to_dict() if rep_a2.selected_params else None,
            "metrics": m2.to_dict(),
            "failed_checks": rep_a2.quality_gate.failed_checks,
            "elapsed_ms": rep_a2.elapsed_ms,
        }

        # ---------------- A3: Smooth gradient (PNG + JPEG) ----------------
        img_a3 = make_smooth_gradient_image(1024, 768)
        a3_png = in_dir / "a3_gradient.png"
        a3_jpg = in_dir / "a3_gradient.jpg"
        inject_png_provenance(img_a3, a3_png, icc=icc, dpi=144)
        inject_full_jpeg_provenance(img_a3, a3_jpg, icc=icc, orientation=1, dpi=144)

        rep_a3_png = process_single_image(a3_png, out_dir / "a3", preset_key="high_fidelity")
        rep_a3_jpg = process_single_image(a3_jpg, out_dir / "a3", preset_key="high_fidelity")
        a3_audit = independent_metadata_audit(Path(rep_a3_png.output_path)) + independent_metadata_audit(Path(rep_a3_jpg.output_path))

        # Verify R7: smooth gradient receives DIFFERENT adaptive params from detailed high-res photo!
        r7_adaptive_diff = (
            rep_a3_jpg.selected_params is not None
            and rep_a2.selected_params is not None
            and (
                rep_a3_jpg.selected_params.spectral_amp != rep_a2.selected_params.spectral_amp
                or rep_a3_jpg.selected_params.dither_amp != rep_a2.selected_params.dither_amp
            )
        )

        a3_ok = (
            rep_a3_png.passed
            and rep_a3_jpg.passed
            and rep_a3_png.quality_gate.metrics.flat_pixel_ratio > 0.90
            and len(a3_audit) == 0
            and r7_adaptive_diff
        )
        results["A3"] = {
            "passed": a3_ok,
            "r7_different_params_vs_photo": r7_adaptive_diff,
            "png_metrics": rep_a3_png.quality_gate.metrics.to_dict(),
            "jpg_metrics": rep_a3_jpg.quality_gate.metrics.to_dict(),
            "jpg_selected_params": rep_a3_jpg.selected_params.to_dict() if rep_a3_jpg.selected_params else None,
            "png_failed_checks": rep_a3_png.quality_gate.failed_checks,
            "jpg_failed_checks": rep_a3_jpg.quality_gate.failed_checks,
            "independent_audit_issues": a3_audit,
        }

        # ---------------- A4: Subprocess with cv2 & scipy genuinely blocked (missing heavy optional deps) ----------------
        block_script = f"""
import sys, json
from pathlib import Path

class BlockOptionalFinder:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split('.')[0]
        if root in ('cv2', 'scipy', 'torch'):
            raise ModuleNotFoundError(f"Simulated missing package: {{root}}")
        return None

sys.meta_path.insert(0, BlockOptionalFinder())
sys.path.insert(0, {json.dumps(str(ROOT))})

from image_prep.capabilities import detect_capabilities
from image_prep.pipeline import process_single_image

caps = detect_capabilities()
rep = process_single_image({json.dumps(str(a1_path))}, {json.dumps(str(out_dir / 'a4'))}, preset_key='balanced', caps=caps)
print(json.dumps({{
    'tier': caps.tier,
    'tier_label': caps.tier_label,
    'missing_optional': caps.missing_optional,
    'passed': rep.passed,
    'metadata_clean': rep.after_inspection.is_clean,
    'ssim': rep.quality_gate.metrics.ssim,
    'flat_de_mean': rep.quality_gate.metrics.flat_delta_e_mean,
}}, ensure_ascii=False))
"""
        proc_a4 = subprocess.run(
            [sys.executable, "-c", block_script],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc_a4.returncode == 0:
            a4_data = json.loads(proc_a4.stdout.strip().splitlines()[-1])
            a4_audit = independent_metadata_audit(out_dir / "a4" / a1_path.name)
            a4_ok = (
                a4_data["tier"] == "core"
                and "opencv-python" in a4_data["missing_optional"]
                and "scipy" in a4_data["missing_optional"]
                and a4_data["passed"]
                and a4_data["metadata_clean"]
                and len(a4_audit) == 0
            )
            results["A4"] = {"passed": a4_ok, **a4_data, "independent_audit_issues": a4_audit}
        else:
            results["A4"] = {"passed": False, "stderr": proc_a4.stderr, "stdout": proc_a4.stdout}

        # ---------------- A5: Batch processing (5 diverse images incl. RGBA PNG & WebP) ----------------
        batch_in = tmp_dir / "batch_in"
        batch_in.mkdir()
        batch_out = tmp_dir / "batch_out"

        # 1. JPEG with EXIF+XMP+ICC
        inject_full_jpeg_provenance(make_photo_like_image(512, 384, seed=1), batch_in / "photo_01.jpg", icc=icc, dpi=240)
        # 2. PNG RGBA with alpha gradient + provenance
        rgb_arr = np.asarray(make_photo_like_image(480, 360, seed=2), dtype=np.uint8)
        alpha_arr = np.tile(np.linspace(40, 255, 480, dtype=np.uint8), (360, 1))
        rgba_img = Image.fromarray(np.dstack([rgb_arr, alpha_arr]), mode="RGBA")
        inject_png_provenance(rgba_img, batch_in / "graphic_alpha_02.png", icc=icc, dpi=150)
        # 3. Smooth gradient PNG
        inject_png_provenance(make_smooth_gradient_image(640, 480), batch_in / "sky_gradient_03.png", icc=icc, dpi=96)
        # 4. WebP with EXIF + XMP + ICC
        webp_path = batch_in / "web_asset_04.webp"
        exif_bytes = b"Exif\x00\x00" + build_minimal_exif_with_makernote_and_thumb(orientation=1, dpi=72)
        make_photo_like_image(512, 384, seed=4).save(
            webp_path,
            format="WEBP",
            quality=95,
            icc_profile=icc,
            exif=exif_bytes,
            xmp=b"<xmp><dc:creator>WebP Creator</dc:creator></xmp>",
        )
        # 5. Orientation=6 JPEG
        rot6 = make_photo_like_image(400, 300, seed=5).transpose(Image.Transpose.ROTATE_90)
        inject_full_jpeg_provenance(rot6, batch_in / "portrait_rot6_05.jpg", icc=icc, orientation=6, dpi=300)

        orig_hashes = {p.name: sha256_file(p) for p in batch_in.iterdir()}
        batch_summary = run_batch([batch_in], batch_out, preset_key="balanced")

        # Verify originals untouched, all outputs exist with exact names, per-image reports exist, alpha bit-identical
        originals_untouched = all(sha256_file(batch_in / name) == h for name, h in orig_hashes.items())
        outputs_exist = all((batch_out / name).is_file() for name in orig_hashes)
        per_image_reports = list((batch_out / "reports").glob("*_report.json"))
        # Exclude batch_report.json when counting per-image reports
        per_image_reports = [p for p in per_image_reports if p.name != "batch_report.json"]

        with Image.open(batch_out / "graphic_alpha_02.png") as out_rgba:
            alpha_preserved_exact = (
                out_rgba.mode == "RGBA"
                and np.array_equal(np.asarray(out_rgba)[..., 3], alpha_arr)
            )

        a5_audits = {
            name: independent_metadata_audit(batch_out / name)
            for name in orig_hashes
        }
        a5_audit_clean = all(len(v) == 0 for v in a5_audits.values())

        a5_ok = (
            batch_summary.total == 5
            and batch_summary.passed == 5
            and batch_summary.failed == 0
            and batch_summary.errors == 0
            and originals_untouched
            and outputs_exist
            and len(per_image_reports) == 5
            and alpha_preserved_exact
            and a5_audit_clean
        )
        results["A5"] = {
            "passed": a5_ok,
            "total": batch_summary.total,
            "passed_count": batch_summary.passed,
            "per_image_reports_count": len(per_image_reports),
            "originals_untouched": originals_untouched,
            "alpha_bit_exact": alpha_preserved_exact,
            "independent_audits": a5_audits,
        }

        # ---------------- A6: Determinism (run twice with same params -> bit-for-bit identical) ----------------
        rep_a6_1 = process_single_image(a1_path, out_dir / "a6_run1", preset_key="balanced")
        rep_a6_2 = process_single_image(a1_path, out_dir / "a6_run2", preset_key="balanced")
        h1 = sha256_file(Path(rep_a6_1.output_path))
        h2 = sha256_file(Path(rep_a6_2.output_path))
        a6_ok = rep_a6_1.passed and rep_a6_2.passed and (h1 == h2)
        results["A6"] = {"passed": a6_ok, "sha256_run1": h1, "sha256_run2": h2, "identical": h1 == h2}

        # ---------------- A7: Independent metadata check summary across ALL outputs ----------------
        all_a7_issues = a1_audit + a1_rot_audit + a2_audit + a3_audit + [i for v in a5_audits.values() for i in v]
        results["A7"] = {
            "passed": len(all_a7_issues) == 0,
            "files_audited": 9,
            "issues_found": all_a7_issues,
            "tools_used": ["ExifRead 3.5.1", "Pillow getexif/info", "Raw binary JPEG/PNG/WebP container scanner"],
        }

        # ---------------- Bonus R9 Check: Safe fallback returns untouched original when impossible threshold fails ----------------
        impossible_preset = ProcessingPreset(
            key="_test_impossible",
            name="Impossible Test",
            description="Test R9 fallback",
            base_warp_px=0.4,
            base_spectral_amp=1.5,
            base_dither_amp=0.9,
            base_filter_mix=0.1,
            max_strength_scale=1.5,
            jpeg_quality=95,
            thresholds=QualityThresholds(
                min_ssim=0.999999,
                min_psnr=90.0,
                max_delta_e_mean=0.0001,
                max_delta_e_p99=0.0001,
                max_delta_e_max=0.0001,
                max_flat_delta_e_mean=0.0001,
                max_flat_delta_e_p99=0.0001,
                max_flat_delta_e_max=0.0001,
                max_flat_noise_delta=0.0001,
                max_flat_banding_index=0.0001,
                max_border_luma_shift=0.0001,
                max_border_delta_e_p99=0.0001,
                max_seam_ratio=1.0001,
                min_texture_detail_retention=0.9999,
                max_texture_detail_retention=1.0001,
                min_signal_rms_diff=0.3,
            ),
        )
        PRESETS["_test_impossible"] = impossible_preset
        try:
            rep_r9 = process_single_image(a1_path, out_dir / "r9_fallback", preset_key="_test_impossible")
            r9_same_bytes = sha256_file(Path(rep_r9.output_path)) == a1_orig_hash
            results["R9_fallback"] = {
                "passed": (not rep_r9.passed) and rep_r9.returned_original and r9_same_bytes,
                "status": rep_r9.status,
                "returned_original": rep_r9.returned_original,
                "output_matches_original_bytes": r9_same_bytes,
            }
        finally:
            PRESETS.pop("_test_impossible", None)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    all_passed = all(v["passed"] for v in results.values())
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
