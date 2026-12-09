"""Post-encode binary container metadata sanitizer, orientation normalizer, and ICC/DPI preserver (R2-R5)."""

from __future__ import annotations

import io
import struct
import zlib
from typing import Optional, Tuple

from PIL import Image


def apply_orientation(image: Image.Image, orientation: int) -> Tuple[Image.Image, bool]:
    """Losslessly bake EXIF orientation (1-8) into pixel coordinates before stripping EXIF (R4)."""
    if orientation == 1 or not (1 <= orientation <= 8):
        return image, False

    ops = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_270,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90,
    }
    op = ops.get(orientation)
    if op is None:
        return image, False
    return image.transpose(op), True


def _build_clean_jfif_segment(dpi: Optional[Tuple[float, float]]) -> bytes:
    if dpi and dpi[0] > 0 and dpi[1] > 0:
        units = 1  # dots per inch
        xd = max(1, min(65535, int(round(dpi[0]))))
        yd = max(1, min(65535, int(round(dpi[1]))))
    else:
        units = 0
        xd = 1
        yd = 1
    payload = b"JFIF\x00\x01\x01" + struct.pack(">BHHBB", units, xd, yd, 0, 0)
    return b"\xFF\xE0" + struct.pack(">H", len(payload) + 2) + payload


def _build_icc_app2_segments(icc_profile: bytes) -> bytes:
    max_chunk = 65533 - 14  # 65519 bytes per APP2 chunk
    chunks = [icc_profile[i : i + max_chunk] for i in range(0, len(icc_profile), max_chunk)]
    total = len(chunks)
    if total > 255:
        raise ValueError("ICC profile exceeds JPEG 255-chunk specification limit.")
    out = bytearray()
    for idx, chunk in enumerate(chunks, start=1):
        payload = b"ICC_PROFILE\x00" + bytes([idx, total]) + chunk
        out += b"\xFF\xE2" + struct.pack(">H", len(payload) + 2) + payload
    return bytes(out)


def strip_jpeg_metadata(
    raw: bytes,
    icc_profile: Optional[bytes],
    dpi: Optional[Tuple[float, float]],
    keep_adobe_for_cmyk: bool = False,
) -> bytes:
    """Binary JPEG sanitizer: strips every metadata/provenance/comment/trailing byte after encoding (R2, R5)."""
    if not raw.startswith(b"\xFF\xD8"):
        raise ValueError("Input bytes do not start with JPEG SOI marker.")

    out = bytearray(b"\xFF\xD8")
    out += _build_clean_jfif_segment(dpi)
    if icc_profile:
        out += _build_icc_app2_segments(icc_profile)

    pos = 2
    n = len(raw)

    while pos + 2 <= n:
        if raw[pos] != 0xFF:
            raise ValueError(f"Invalid JPEG marker alignment at offset {pos}.")
        while pos < n and raw[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = raw[pos]
        pos += 1

        if marker == 0xD9:  # EOI
            out += b"\xFF\xD9"
            break
        if marker == 0xDA:  # SOS — copy entropy-coded scan up to EOI, drop anything after EOI
            eoi_idx = raw.rfind(b"\xFF\xD9")
            if eoi_idx == -1:
                out += b"\xFF\xDA" + raw[pos:]
                out += b"\xFF\xD9"
            else:
                out += b"\xFF\xDA" + raw[pos : eoi_idx + 2]
            break
        if marker in (0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7):
            out += bytes([0xFF, marker])
            continue

        if pos + 2 > n:
            break
        seg_len = struct.unpack(">H", raw[pos : pos + 2])[0]
        seg_full = raw[pos : pos + seg_len]
        pos += seg_len

        # Strip ALL APP0-APP15 and COM (0xFE) except APP14 when CMYK requires Adobe color transform
        if marker == 0xEE and keep_adobe_for_cmyk:
            out += bytes([0xFF, marker]) + seg_full
        elif (0xE0 <= marker <= 0xEF) or marker == 0xFE:
            continue
        else:
            out += bytes([0xFF, marker]) + seg_full

    return bytes(out)


def _make_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def strip_png_metadata(
    raw: bytes,
    icc_profile: Optional[bytes],
    dpi: Optional[Tuple[float, float]],
) -> bytes:
    """Binary PNG sanitizer: keeps only critical pixel chunks + clean iCCP/pHYs; drops all text/EXIF/C2PA/tIME."""
    sig = b"\x89PNG\r\n\x1a\n"
    if not raw.startswith(sig):
        raise ValueError("Input bytes do not start with PNG signature.")

    out = bytearray(sig)
    pos = 8
    n = len(raw)

    allowed_structural = {b"PLTE", b"tRNS", b"sBIT", b"bKGD", b"IDAT"}
    color_fallback_chunks = {b"sRGB", b"gAMA", b"cHRM"} if not icc_profile else set()

    inserted_header_chunks = False

    while pos + 12 <= n:
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length

        if ctype == b"IHDR":
            out += _make_png_chunk(ctype, cdata)
            if not inserted_header_chunks:
                if icc_profile:
                    comp_icc = zlib.compress(icc_profile, level=9)
                    iccp_data = b"ICC Profile\x00\x00" + comp_icc
                    out += _make_png_chunk(b"iCCP", iccp_data)
                if dpi and dpi[0] > 0 and dpi[1] > 0:
                    ppu_x = max(1, int(round(dpi[0] / 0.0254)))
                    ppu_y = max(1, int(round(dpi[1] / 0.0254)))
                    phys_data = struct.pack(">IIB", ppu_x, ppu_y, 1)
                    out += _make_png_chunk(b"pHYs", phys_data)
                inserted_header_chunks = True
        elif ctype == b"IEND":
            out += _make_png_chunk(b"IEND", b"")
            break
        elif ctype in allowed_structural or ctype in color_fallback_chunks:
            out += _make_png_chunk(ctype, cdata)
        else:
            # Drop tEXt, zTXt, iTXt, eXIf, tIME, caBX, old iCCP/pHYs, unknown ancillary chunks
            continue

    return bytes(out)


def strip_webp_metadata(raw: bytes, icc_profile: Optional[bytes]) -> bytes:
    """Binary WebP RIFF sanitizer: strips EXIF/XMP/C2PA/unknown chunks, clears VP8X metadata flags, preserves ICC."""
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WEBP":
        raise ValueError("Input bytes are not a valid WebP RIFF container.")

    pos = 12
    n = len(raw)
    vp8x_data: Optional[bytearray] = None
    body_chunks: list[tuple[bytes, bytes]] = []
    has_alpha = False
    has_anim = False

    while pos + 8 <= n:
        fourcc = raw[pos : pos + 4]
        size = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        cdata = raw[pos + 8 : pos + 8 + size]
        pos += 8 + size + (size % 2)

        if fourcc == b"VP8X" and len(cdata) >= 10:
            vp8x_data = bytearray(cdata[:10])
        elif fourcc in (b"VP8 ", b"VP8L", b"ALPH", b"ANIM", b"ANMF"):
            if fourcc == b"ALPH":
                has_alpha = True
            if fourcc in (b"ANIM", b"ANMF"):
                has_anim = True
            body_chunks.append((fourcc, cdata))
        else:
            # Drop EXIF, XMP , old ICCP (rebuilt below), C2PA, JUMB, unknown chunks
            continue

    payload = bytearray(b"WEBP")

    def append_chunk(fcc: bytes, data: bytes) -> None:
        payload.extend(fcc)
        payload.extend(struct.pack("<I", len(data)))
        payload.extend(data)
        if len(data) % 2 == 1:
            payload.append(0)

    need_vp8x = (vp8x_data is not None) or bool(icc_profile) or has_alpha or has_anim
    if need_vp8x and vp8x_data is not None:
        flags = vp8x_data[0]
        # Clear EXIF (0x08) and XMP (0x04) bits strictly
        flags &= ~(0x08 | 0x04)
        if icc_profile:
            flags |= 0x20
        else:
            flags &= ~0x20
        vp8x_data[0] = flags
        append_chunk(b"VP8X", bytes(vp8x_data))

    if icc_profile:
        append_chunk(b"ICCP", icc_profile)

    for fcc, data in body_chunks:
        append_chunk(fcc, data)

    return b"RIFF" + struct.pack("<I", len(payload)) + bytes(payload)


def strip_container_metadata(
    raw: bytes,
    fmt: str,
    icc_profile: Optional[bytes],
    dpi: Optional[Tuple[float, float]],
    is_cmyk: bool = False,
) -> bytes:
    fmt_u = fmt.upper()
    if fmt_u in ("JPEG", "JPG") or raw.startswith(b"\xFF\xD8"):
        return strip_jpeg_metadata(raw, icc_profile=icc_profile, dpi=dpi, keep_adobe_for_cmyk=is_cmyk)
    if fmt_u == "PNG" or raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return strip_png_metadata(raw, icc_profile=icc_profile, dpi=dpi)
    if fmt_u == "WEBP" or (len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"):
        return strip_webp_metadata(raw, icc_profile=icc_profile)
    return raw


def encode_image_clean(
    image: Image.Image,
    target_format: str,
    icc_profile: Optional[bytes],
    dpi: Optional[Tuple[float, float]],
    jpeg_quality: int = 96,
    webp_lossless: bool = False,
) -> bytes:
    """Encode image preserving color mode, alpha, ICC, and DPI, then sanitize container bytes (R2, R3, R5)."""
    fmt = target_format.upper()
    if fmt == "JPG":
        fmt = "JPEG"

    buf = io.BytesIO()
    save_kwargs: dict = {}

    if icc_profile:
        save_kwargs["icc_profile"] = icc_profile
    if dpi and dpi[0] > 0 and dpi[1] > 0:
        save_kwargs["dpi"] = (dpi[0], dpi[1])

    if fmt == "JPEG":
        # Preserve exact mode (RGB, L, CMYK). JPEG cannot hold alpha.
        save_kwargs["quality"] = jpeg_quality
        save_kwargs["subsampling"] = 0  # 4:4:4 prevents chroma banding on gradients
        save_kwargs["optimize"] = True
        image.save(buf, format="JPEG", **save_kwargs)
    elif fmt == "PNG":
        save_kwargs["optimize"] = False
        save_kwargs["compress_level"] = 6
        image.save(buf, format="PNG", **save_kwargs)
    elif fmt == "WEBP":
        save_kwargs["lossless"] = webp_lossless
        save_kwargs["quality"] = 100 if webp_lossless else jpeg_quality
        save_kwargs["method"] = 4
        # WebP Pillow encoder does not accept dpi kwarg
        save_kwargs.pop("dpi", None)
        image.save(buf, format="WEBP", **save_kwargs)
    elif fmt in ("TIFF", "TIF"):
        save_kwargs["compression"] = "tiff_deflate"
        image.save(buf, format="TIFF", **save_kwargs)
    elif fmt == "BMP":
        save_kwargs.pop("icc_profile", None)
        image.save(buf, format="BMP", **save_kwargs)
    else:
        image.save(buf, format="PNG", **save_kwargs)
        fmt = "PNG"

    encoded = buf.getvalue()
    # Post-encode container sanitization guarantees encoder-injected metadata is also eliminated (R2)
    return strip_container_metadata(
        encoded,
        fmt=fmt,
        icc_profile=icc_profile,
        dpi=dpi,
        is_cmyk=(image.mode == "CMYK"),
    )
