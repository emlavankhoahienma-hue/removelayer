"""Deep local inspection of image metadata, provenance manifests, ICC, DPI, and orientation (R1, C4)."""

from __future__ import annotations

import io
import re
import struct
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import ExifTags, Image

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass


SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".tif",
    ".tiff",
    ".bmp",
}

MAX_DECOMPRESS_BYTES = 16 * 1024 * 1024

EXIF_TAG_NAMES: Dict[int, str] = dict(ExifTags.TAGS)
GPS_TAG_NAMES: Dict[int, str] = dict(ExifTags.GPSTAGS)

IPTC_DATASET_NAMES: Dict[int, str] = {
    5: "ObjectName",
    15: "Category",
    25: "Keywords",
    55: "DateCreated",
    60: "TimeCreated",
    80: "By-line",
    85: "By-lineTitle",
    90: "City",
    95: "Province-State",
    101: "Country-PrimaryLocationName",
    105: "Headline",
    110: "Credit",
    115: "Source",
    116: "CopyrightNotice",
    120: "Caption-Abstract",
    122: "Writer-Editor",
}

PROVENANCE_KEYWORDS = (
    "c2pa",
    "jumb",
    "c2ma",
    "c2cs",
    "c2cl",
    "contentcredentials",
    "digitalsourcetype",
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "ai_generated",
    "midjourney",
    "dall-e",
    "stable diffusion",
    "comfyui",
    "parameters",
    "prompt",
    "workflow",
    "synthid",
)


@dataclass
class ProvenanceItem:
    category: str  # EXIF, XMP, IPTC, C2PA/JUMBF, Comment, Thumbnail, MakerNote, Container, ICC, DPI
    source: str
    key: str
    value: str
    action: str = "remove"  # "remove" or "preserve"

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "source": self.source,
            "key": self.key,
            "value": self.value,
            "action": self.action,
        }


@dataclass
class InspectionReport:
    path: str
    filename: str
    format: str
    width: int
    height: int
    color_mode: str
    has_alpha: bool
    file_size_bytes: int
    orientation: int
    dpi: Optional[Tuple[float, float]]
    has_icc: bool
    icc_name: Optional[str]
    icc_size_bytes: int
    icc_profile: Optional[bytes] = field(default=None, repr=False)
    items: List[ProvenanceItem] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def removable_items(self) -> List[ProvenanceItem]:
        return [item for item in self.items if item.action == "remove"]

    @property
    def preserved_items(self) -> List[ProvenanceItem]:
        return [item for item in self.items if item.action == "preserve"]

    @property
    def is_clean(self) -> bool:
        return len(self.removable_items) == 0

    def summary_by_category(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for item in self.removable_items:
            counts[item.category] = counts.get(item.category, 0) + 1
        return counts

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "filename": self.filename,
            "format": self.format,
            "width": self.width,
            "height": self.height,
            "color_mode": self.color_mode,
            "has_alpha": self.has_alpha,
            "file_size_bytes": self.file_size_bytes,
            "orientation": self.orientation,
            "dpi": [round(self.dpi[0], 2), round(self.dpi[1], 2)] if self.dpi else None,
            "has_icc": self.has_icc,
            "icc_name": self.icc_name,
            "icc_size_bytes": self.icc_size_bytes,
            "removable_count": len(self.removable_items),
            "removable_by_category": self.summary_by_category(),
            "is_clean": self.is_clean,
            "items": [i.to_dict() for i in self.items],
            "warnings": list(self.warnings),
        }


def _truncate_text(val: Any, max_len: int = 180) -> str:
    if isinstance(val, bytes):
        if len(val) <= 64:
            try:
                decoded = val.decode("utf-8")
                if all(ch.isprintable() or ch in "\r\n\t" for ch in decoded):
                    return _truncate_text(decoded, max_len)
            except UnicodeDecodeError:
                pass
        return f"<{len(val)} bytes>"
    text = str(val).replace("\x00", "").strip()
    text = re.sub(r"\s+", " ", text)
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def _safe_zlib_decompress(data: bytes) -> bytes:
    decomp = zlib.decompressobj()
    out = decomp.decompress(data, MAX_DECOMPRESS_BYTES + 1)
    if len(out) > MAX_DECOMPRESS_BYTES:
        return out[:MAX_DECOMPRESS_BYTES]
    return out


def extract_icc_description(icc_bytes: Optional[bytes]) -> Optional[str]:
    if not icc_bytes or len(icc_bytes) < 132:
        return None
    try:
        tag_count = struct.unpack(">I", icc_bytes[128:132])[0]
        if tag_count > 256:
            return None
        offset = 132
        for _ in range(tag_count):
            if offset + 12 > len(icc_bytes):
                break
            sig = icc_bytes[offset : offset + 4]
            tag_off, tag_size = struct.unpack(">II", icc_bytes[offset + 4 : offset + 12])
            offset += 12
            if sig == b"desc" and tag_off + tag_size <= len(icc_bytes) and tag_size >= 12:
                tag_data = icc_bytes[tag_off : tag_off + tag_size]
                tag_type = tag_data[:4]
                if tag_type == b"desc" and len(tag_data) >= 12:
                    ascii_len = struct.unpack(">I", tag_data[8:12])[0]
                    raw_str = tag_data[12 : 12 + min(ascii_len, tag_size - 12)]
                    name = raw_str.split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()
                    if name:
                        return name
                elif tag_type == b"mluc" and len(tag_data) >= 28:
                    rec_count = struct.unpack(">I", tag_data[8:12])[0]
                    if rec_count >= 1:
                        str_len, str_off = struct.unpack(">II", tag_data[20:28])
                        if str_off + str_len <= len(tag_data):
                            name = tag_data[str_off : str_off + str_len].decode("utf-16-be", errors="replace").strip()
                            if name:
                                return name
    except Exception:
        return None
    return "Embedded ICC Profile"


def _parse_xmp_xml_safe(xml_bytes: bytes, source: str, items: List[ProvenanceItem]) -> None:
    # Security guard (C4): strip or reject XML DTD/ENTITY declarations before parsing
    text = xml_bytes.decode("utf-8", errors="replace").strip("\x00 \r\n\t")
    start = text.find("<")
    if start > 0:
        text = text[start:]
    end = text.rfind(">")
    if end != -1:
        text = text[: end + 1]
    if not text:
        return
    upper_head = text[:2048].upper()
    if "<!DOCTYPE" in upper_head or "<!ENTITY" in upper_head:
        items.append(
            ProvenanceItem(
                category="XMP",
                source=source,
                key="RawXMP",
                value=f"XMP block ({len(xml_bytes)} bytes, DTD skipped for safety)",
                action="remove",
            )
        )
        return

    parsed_any = False
    try:
        root = ET.fromstring(text)
        for elem in root.iter():
            tag_local = elem.tag.split("}", 1)[-1] if "}" in elem.tag else elem.tag
            for attr_k, attr_v in elem.attrib.items():
                attr_local = attr_k.split("}", 1)[-1] if "}" in attr_k else attr_k
                if attr_local in {"about", "parseType"} or not attr_v.strip():
                    continue
                lower_k = (attr_local + " " + attr_v).lower()
                cat = "C2PA/JUMBF" if any(k in lower_k for k in ("c2pa", "digitalsourcetype", "trainedalgorithmic")) else "XMP"
                items.append(
                    ProvenanceItem(
                        category=cat,
                        source=source,
                        key=attr_local,
                        value=_truncate_text(attr_v),
                        action="remove",
                    )
                )
                parsed_any = True
            if elem.text and elem.text.strip():
                val = elem.text.strip()
                lower_all = (tag_local + " " + val).lower()
                cat = "C2PA/JUMBF" if any(k in lower_all for k in ("c2pa", "digitalsourcetype", "trainedalgorithmic")) else "XMP"
                items.append(
                    ProvenanceItem(
                        category=cat,
                        source=source,
                        key=tag_local,
                        value=_truncate_text(val),
                        action="remove",
                    )
                )
                parsed_any = True
    except Exception:
        pass

    if not parsed_any:
        items.append(
            ProvenanceItem(
                category="XMP",
                source=source,
                key="XMPPacket",
                value=f"Raw XMP packet ({len(xml_bytes)} bytes)",
                action="remove",
            )
        )


def _parse_iptc_8bim(data: bytes, source: str, items: List[ProvenanceItem]) -> None:
    pos = 0
    found_any = False
    while pos + 12 <= len(data):
        if data[pos : pos + 4] != b"8BIM":
            break
        res_id = struct.unpack(">H", data[pos + 4 : pos + 6])[0]
        name_len = data[pos + 6]
        name_padded = name_len + 1
        if name_padded % 2 == 1:
            name_padded += 1
        size_off = pos + 6 + name_padded
        if size_off + 4 > len(data):
            break
        res_size = struct.unpack(">I", data[size_off : size_off + 4])[0]
        val_start = size_off + 4
        val_end = min(len(data), val_start + res_size)
        block = data[val_start:val_end]
        if res_id == 0x0404:
            # Parse IPTC IIM records: 0x1C, record_num, dataset_num, len(2)
            i = 0
            while i + 5 <= len(block):
                if block[i] != 0x1C:
                    break
                rec_num = block[i + 1]
                ds_num = block[i + 2]
                ds_len = struct.unpack(">H", block[i + 3 : i + 5])[0]
                i += 5
                if ds_len & 0x8000:
                    break
                ds_val = block[i : i + ds_len]
                i += ds_len
                if rec_num == 2:
                    key = IPTC_DATASET_NAMES.get(ds_num, f"IPTC:2:{ds_num}")
                    items.append(
                        ProvenanceItem(
                            category="IPTC",
                            source=source,
                            key=key,
                            value=_truncate_text(ds_val),
                            action="remove",
                        )
                    )
                    found_any = True
        pos = val_start + res_size + (res_size % 2)

    if not found_any:
        items.append(
            ProvenanceItem(
                category="IPTC",
                source=source,
                key="PhotoshopIRB",
                value=f"Photoshop APP13 resource block ({len(data)} bytes)",
                action="remove",
            )
        )


def _parse_tiff_exif_binary(
    tiff_bytes: bytes, source: str, items: List[ProvenanceItem]
) -> Tuple[int, Optional[Tuple[float, float]]]:
    """Parse raw TIFF EXIF structure to capture Orientation, DPI, MakerNote, GPS, and IFD1 thumbnail."""
    orientation = 1
    x_res: Optional[float] = None
    y_res: Optional[float] = None
    res_unit = 2  # inches

    if len(tiff_bytes) < 8:
        items.append(
            ProvenanceItem("EXIF", source, "RawEXIF", f"<{len(tiff_bytes)} bytes>", "remove")
        )
        return orientation, None

    endian_sig = tiff_bytes[:2]
    if endian_sig == b"II":
        endian = "<"
    elif endian_sig == b"MM":
        endian = ">"
    else:
        items.append(
            ProvenanceItem("EXIF", source, "RawEXIF", f"<{len(tiff_bytes)} bytes>", "remove")
        )
        return orientation, None

    magic, ifd0_offset = struct.unpack(endian + "HI", tiff_bytes[2:8])
    if magic != 42:
        return orientation, None

    type_sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
    visited_ifds = set()

    def read_value(dtype: int, count: int, val_field: bytes) -> Any:
        unit_size = type_sizes.get(dtype, 1)
        total = unit_size * count
        if total <= 4:
            raw = val_field[:total]
        else:
            off = struct.unpack(endian + "I", val_field)[0]
            if off + total > len(tiff_bytes):
                return f"<{total} bytes>"
            raw = tiff_bytes[off : off + total]

        try:
            if dtype == 2:  # ASCII
                return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            if dtype == 3 and count == 1:
                return struct.unpack(endian + "H", raw[:2])[0]
            if dtype == 4 and count == 1:
                return struct.unpack(endian + "I", raw[:4])[0]
            if dtype == 5 and count == 1 and len(raw) >= 8:
                num, den = struct.unpack(endian + "II", raw[:8])
                return (num / den) if den else 0.0
            if dtype == 10 and count == 1 and len(raw) >= 8:
                num, den = struct.unpack(endian + "ii", raw[:8])
                return (num / den) if den else 0.0
        except Exception:
            pass
        return raw

    def parse_ifd(offset: int, ifd_name: str, tag_map: Dict[int, str]) -> int:
        nonlocal orientation, x_res, y_res, res_unit
        if offset <= 0 or offset + 2 > len(tiff_bytes) or offset in visited_ifds:
            return 0
        visited_ifds.add(offset)
        num_entries = struct.unpack(endian + "H", tiff_bytes[offset : offset + 2])[0]
        pos = offset + 2
        for _ in range(min(num_entries, 512)):
            if pos + 12 > len(tiff_bytes):
                break
            tag_id, dtype, count = struct.unpack(endian + "HHI", tiff_bytes[pos : pos + 8])
            val_field = tiff_bytes[pos + 8 : pos + 12]
            pos += 12

            if tag_id == 0x8769 and ifd_name == "IFD0":  # ExifOffset
                sub_off = struct.unpack(endian + "I", val_field)[0]
                parse_ifd(sub_off, "ExifIFD", EXIF_TAG_NAMES)
                continue
            if tag_id == 0x8825 and ifd_name == "IFD0":  # GPSInfo
                sub_off = struct.unpack(endian + "I", val_field)[0]
                parse_ifd(sub_off, "GPS", GPS_TAG_NAMES)
                continue
            if tag_id == 0xA005 and ifd_name == "ExifIFD":  # InteropOffset
                sub_off = struct.unpack(endian + "I", val_field)[0]
                parse_ifd(sub_off, "Interop", EXIF_TAG_NAMES)
                continue

            val = read_value(dtype, count, val_field)
            tag_name = tag_map.get(tag_id, f"0x{tag_id:04X}")

            if ifd_name == "IFD0":
                if tag_id == 0x0112 and isinstance(val, int) and 1 <= val <= 8:
                    orientation = val
                elif tag_id == 0x011A and isinstance(val, (int, float)) and val > 0:
                    x_res = float(val)
                elif tag_id == 0x011B and isinstance(val, (int, float)) and val > 0:
                    y_res = float(val)
                elif tag_id == 0x0128 and isinstance(val, int):
                    res_unit = val

            if tag_id == 0x927C:  # MakerNote
                unit_size = type_sizes.get(dtype, 1)
                items.append(
                    ProvenanceItem(
                        category="MakerNote",
                        source=f"{source}/{ifd_name}",
                        key="MakerNote",
                        value=f"Vendor MakerNote ({unit_size * count} bytes)",
                        action="remove",
                    )
                )
            elif ifd_name == "IFD1" and tag_id in (0x0201, 0x0202):
                if tag_id == 0x0202:
                    items.append(
                        ProvenanceItem(
                            category="Thumbnail",
                            source=f"{source}/IFD1",
                            key="EmbeddedThumbnail",
                            value=f"EXIF JPEG thumbnail ({val} bytes)",
                            action="remove",
                        )
                    )
            else:
                cat = "EXIF"
                if ifd_name == "GPS":
                    cat = "EXIF (GPS)"
                items.append(
                    ProvenanceItem(
                        category=cat,
                        source=f"{source}/{ifd_name}",
                        key=tag_name,
                        value=_truncate_text(val),
                        action="remove",
                    )
                )

        if pos + 4 <= len(tiff_bytes):
            return struct.unpack(endian + "I", tiff_bytes[pos : pos + 4])[0]
        return 0

    next_ifd = parse_ifd(ifd0_offset, "IFD0", EXIF_TAG_NAMES)
    if next_ifd and next_ifd < len(tiff_bytes):
        parse_ifd(next_ifd, "IFD1", EXIF_TAG_NAMES)

    dpi: Optional[Tuple[float, float]] = None
    if x_res and y_res:
        if res_unit == 3:  # pixels per cm -> DPI
            dpi = (x_res * 2.54, y_res * 2.54)
        elif res_unit == 2:  # pixels per inch
            dpi = (x_res, y_res)

    return orientation, dpi


def _inspect_jpeg(
    raw: bytes, items: List[ProvenanceItem]
) -> Tuple[int, Optional[Tuple[float, float]], Optional[bytes]]:
    orientation = 1
    jfif_dpi: Optional[Tuple[float, float]] = None
    exif_dpi: Optional[Tuple[float, float]] = None
    icc_chunks: Dict[int, bytes] = {}
    icc_total = 0

    pos = 2
    n = len(raw)
    eoi_pos = -1

    while pos + 2 <= n:
        if raw[pos] != 0xFF:
            break
        while pos < n and raw[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = raw[pos]
        pos += 1

        if marker == 0xD9:  # EOI
            eoi_pos = pos
            break
        if marker == 0xDA:  # SOS — scan until EOI
            idx = raw.rfind(b"\xFF\xD9")
            if idx != -1:
                eoi_pos = idx + 2
            break
        if marker in (0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8):
            continue

        if pos + 2 > n:
            break
        seg_len = struct.unpack(">H", raw[pos : pos + 2])[0]
        payload = raw[pos + 2 : pos + seg_len]
        pos += seg_len

        if marker == 0xE0:  # APP0
            if payload.startswith(b"JFIF\x00") and len(payload) >= 14:
                units = payload[7]
                xd, yd = struct.unpack(">HH", payload[8:12])
                tw, th = payload[12], payload[13]
                if units == 1 and xd > 0 and yd > 0:
                    jfif_dpi = (float(xd), float(yd))
                elif units == 2 and xd > 0 and yd > 0:
                    jfif_dpi = (xd * 2.54, yd * 2.54)
                if tw > 0 or th > 0 or len(payload) > 14:
                    items.append(
                        ProvenanceItem(
                            category="Thumbnail",
                            source="JPEG APP0",
                            key="JFIFThumbnail",
                            value=f"{tw}x{th} ({max(0, len(payload) - 14)} bytes)",
                            action="remove",
                        )
                    )
            elif payload.startswith(b"JFXX\x00"):
                items.append(
                    ProvenanceItem(
                        category="Thumbnail",
                        source="JPEG APP0",
                        key="JFXXExtension",
                        value=f"JFXX thumbnail/extension ({len(payload)} bytes)",
                        action="remove",
                    )
                )
            else:
                items.append(
                    ProvenanceItem(
                        category="Container",
                        source="JPEG APP0",
                        key="CustomAPP0",
                        value=f"<{len(payload)} bytes>",
                        action="remove",
                    )
                )
        elif marker == 0xE1:  # APP1
            if payload.startswith(b"Exif\x00\x00"):
                ori, e_dpi = _parse_tiff_exif_binary(payload[6:], "JPEG APP1", items)
                orientation = ori
                if e_dpi:
                    exif_dpi = e_dpi
            elif payload.startswith(b"http://ns.adobe.com/xap/1.0/\x00"):
                _parse_xmp_xml_safe(payload[29:], "JPEG APP1 (XMP)", items)
            elif payload.startswith(b"http://ns.adobe.com/xmp/extension/\x00"):
                items.append(
                    ProvenanceItem(
                        category="XMP",
                        source="JPEG APP1 (ExtendedXMP)",
                        key="ExtendedXMPChunk",
                        value=f"Extended XMP segment ({len(payload)} bytes)",
                        action="remove",
                    )
                )
            else:
                items.append(
                    ProvenanceItem(
                        category="Container",
                        source="JPEG APP1",
                        key="UnknownAPP1",
                        value=f"<{len(payload)} bytes>",
                        action="remove",
                    )
                )
        elif marker == 0xE2:  # APP2
            if payload.startswith(b"ICC_PROFILE\x00") and len(payload) >= 14:
                seq_no = payload[12]
                icc_total = payload[13]
                icc_chunks[seq_no] = payload[14:]
            else:
                sig = payload[:12].decode("ascii", errors="replace").strip("\x00")
                cat = "C2PA/JUMBF" if b"jumb" in payload.lower() or b"c2pa" in payload.lower() else "Container"
                items.append(
                    ProvenanceItem(
                        category=cat,
                        source="JPEG APP2",
                        key=sig or "NonICC_APP2",
                        value=f"Non-ICC APP2 segment ({len(payload)} bytes)",
                        action="remove",
                    )
                )
        elif marker == 0xEB:  # APP11 — JPEG XT / JUMBF / C2PA
            lower_p = payload.lower()
            is_c2pa = (b"c2pa" in lower_p) or (b"jumb" in lower_p)
            items.append(
                ProvenanceItem(
                    category="C2PA/JUMBF" if is_c2pa else "Container",
                    source="JPEG APP11",
                    key="JUMBF_C2PA_Manifest" if is_c2pa else "APP11_Segment",
                    value=f"JPEG XT / JUMBF provenance box ({len(payload)} bytes)",
                    action="remove",
                )
            )
        elif marker == 0xED:  # APP13 — Photoshop / IPTC
            if payload.startswith(b"Photoshop 3.0\x00"):
                _parse_iptc_8bim(payload[14:], "JPEG APP13", items)
            else:
                items.append(
                    ProvenanceItem(
                        category="IPTC",
                        source="JPEG APP13",
                        key="APP13_Data",
                        value=f"<{len(payload)} bytes>",
                        action="remove",
                    )
                )
        elif marker == 0xFE:  # COM
            items.append(
                ProvenanceItem(
                    category="Comment",
                    source="JPEG COM",
                    key="JPEGComment",
                    value=_truncate_text(payload),
                    action="remove",
                )
            )
        elif 0xE3 <= marker <= 0xEF and marker != 0xEE:
            app_num = marker - 0xE0
            lower_p = payload.lower()
            cat = "C2PA/JUMBF" if (b"c2pa" in lower_p or b"jumb" in lower_p) else "Container"
            items.append(
                ProvenanceItem(
                    category=cat,
                    source=f"JPEG APP{app_num}",
                    key=f"APP{app_num}_Segment",
                    value=f"Application metadata segment ({len(payload)} bytes)",
                    action="remove",
                )
            )

    if eoi_pos != -1 and eoi_pos < n:
        trailing = raw[eoi_pos:]
        if trailing.strip(b"\x00"):
            lower_t = trailing.lower()
            cat = "C2PA/JUMBF" if (b"c2pa" in lower_t or b"jumb" in lower_t) else "Container"
            items.append(
                ProvenanceItem(
                    category=cat,
                    source="JPEG Trailing",
                    key="TrailingDataAfterEOI",
                    value=f"Appended data after EOI ({len(trailing)} bytes)",
                    action="remove",
                )
            )

    icc_bytes: Optional[bytes] = None
    if icc_chunks:
        ordered = [icc_chunks[i] for i in sorted(icc_chunks)]
        icc_bytes = b"".join(ordered)

    return orientation, (jfif_dpi or exif_dpi), icc_bytes


def _inspect_png(
    raw: bytes, items: List[ProvenanceItem]
) -> Tuple[int, Optional[Tuple[float, float]], Optional[bytes]]:
    orientation = 1
    dpi: Optional[Tuple[float, float]] = None
    icc_bytes: Optional[bytes] = None

    pos = 8
    n = len(raw)
    iend_end = -1
    safe_chunks = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"sBIT", b"bKGD", b"iCCP", b"pHYs"}

    while pos + 12 <= n:
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length

        if ctype == b"IEND":
            iend_end = pos
            break
        elif ctype == b"pHYs" and len(cdata) >= 9:
            ppu_x, ppu_y, unit = struct.unpack(">IIB", cdata[:9])
            if unit == 1 and ppu_x > 0 and ppu_y > 0:
                dpi = (ppu_x * 0.0254, ppu_y * 0.0254)
        elif ctype == b"iCCP":
            sep = cdata.find(b"\x00")
            if sep != -1 and sep + 2 <= len(cdata):
                try:
                    icc_bytes = _safe_zlib_decompress(cdata[sep + 2 :])
                except Exception:
                    pass
        elif ctype == b"eXIf":
            ori, e_dpi = _parse_tiff_exif_binary(cdata, "PNG eXIf", items)
            orientation = ori
            if not dpi and e_dpi:
                dpi = e_dpi
        elif ctype == b"tEXt":
            sep = cdata.find(b"\x00")
            key = cdata[:sep].decode("latin-1", errors="replace") if sep != -1 else "tEXt"
            val = cdata[sep + 1 :] if sep != -1 else cdata
            if "xmp" in key.lower():
                _parse_xmp_xml_safe(val, f"PNG tEXt ({key})", items)
            else:
                low = (key + " " + val[:200].decode("latin-1", errors="replace")).lower()
                cat = "C2PA/JUMBF" if any(k in low for k in PROVENANCE_KEYWORDS) else "Comment"
                items.append(ProvenanceItem(cat, "PNG tEXt", key, _truncate_text(val), "remove"))
        elif ctype == b"zTXt":
            sep = cdata.find(b"\x00")
            key = cdata[:sep].decode("latin-1", errors="replace") if sep != -1 else "zTXt"
            val = b""
            if sep != -1 and sep + 2 <= len(cdata):
                try:
                    val = _safe_zlib_decompress(cdata[sep + 2 :])
                except Exception:
                    val = b"<compressed>"
            if "xmp" in key.lower():
                _parse_xmp_xml_safe(val, f"PNG zTXt ({key})", items)
            else:
                items.append(ProvenanceItem("Comment", "PNG zTXt", key, _truncate_text(val), "remove"))
        elif ctype == b"iTXt":
            parts = cdata.split(b"\x00", 1)
            key = parts[0].decode("latin-1", errors="replace")
            rest = parts[1] if len(parts) > 1 else b""
            val_bytes = rest
            if len(rest) >= 2:
                comp_flag = rest[0]
                after_flags = rest[2:]
                sub = after_flags.split(b"\x00", 2)
                text_payload = sub[2] if len(sub) >= 3 else after_flags
                if comp_flag == 1:
                    try:
                        val_bytes = _safe_zlib_decompress(text_payload)
                    except Exception:
                        val_bytes = b"<compressed>"
                else:
                    val_bytes = text_payload
            if "xmp" in key.lower():
                _parse_xmp_xml_safe(val_bytes, f"PNG iTXt ({key})", items)
            else:
                low = (key + " " + val_bytes[:200].decode("utf-8", errors="replace")).lower()
                cat = "C2PA/JUMBF" if any(k in low for k in PROVENANCE_KEYWORDS) else "Comment"
                items.append(ProvenanceItem(cat, "PNG iTXt", key, _truncate_text(val_bytes), "remove"))
        elif ctype == b"caBX":
            items.append(
                ProvenanceItem(
                    category="C2PA/JUMBF",
                    source="PNG caBX",
                    key="C2PA_Manifest",
                    value=f"PNG Content Credentials (caBX) manifest ({length} bytes)",
                    action="remove",
                )
            )
        elif ctype == b"tIME":
            val_desc = f"<{length} bytes>"
            if len(cdata) == 7:
                yr, mo, dy, hr, mi, sc = struct.unpack(">HBBBBB", cdata)
                val_desc = f"{yr:04d}-{mo:02d}-{dy:02d} {hr:02d}:{mi:02d}:{sc:02d} UTC"
            items.append(ProvenanceItem("Container", "PNG tIME", "ModificationTime", val_desc, "remove"))
        elif ctype not in safe_chunks:
            cname = ctype.decode("ascii", errors="replace")
            cat = "C2PA/JUMBF" if b"c2pa" in cdata.lower() or b"jumb" in cdata.lower() else "Container"
            items.append(
                ProvenanceItem(
                    category=cat,
                    source=f"PNG {cname}",
                    key=f"AncillaryChunk:{cname}",
                    value=f"Ancillary chunk ({length} bytes)",
                    action="remove",
                )
            )

    if iend_end != -1 and iend_end < n:
        trailing = raw[iend_end:]
        if trailing.strip(b"\x00"):
            items.append(
                ProvenanceItem(
                    category="Container",
                    source="PNG Trailing",
                    key="TrailingDataAfterIEND",
                    value=f"Appended bytes after IEND ({len(trailing)} bytes)",
                    action="remove",
                )
            )

    return orientation, dpi, icc_bytes


def _inspect_webp(
    raw: bytes, items: List[ProvenanceItem]
) -> Tuple[int, Optional[Tuple[float, float]], Optional[bytes]]:
    orientation = 1
    dpi: Optional[Tuple[float, float]] = None
    icc_bytes: Optional[bytes] = None

    pos = 12
    n = len(raw)
    safe_chunks = {b"VP8 ", b"VP8L", b"VP8X", b"ALPH", b"ANIM", b"ANMF", b"ICCP"}

    while pos + 8 <= n:
        fourcc = raw[pos : pos + 4]
        size = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        cdata = raw[pos + 8 : pos + 8 + size]
        pos += 8 + size + (size % 2)

        if fourcc == b"ICCP":
            icc_bytes = cdata
        elif fourcc == b"EXIF":
            exif_payload = cdata[6:] if cdata.startswith(b"Exif\x00\x00") else cdata
            ori, e_dpi = _parse_tiff_exif_binary(exif_payload, "WebP EXIF", items)
            orientation = ori
            dpi = e_dpi
        elif fourcc == b"XMP ":
            _parse_xmp_xml_safe(cdata, "WebP XMP", items)
        elif fourcc in (b"C2PA", b"JUMB", b"caBX"):
            items.append(
                ProvenanceItem(
                    category="C2PA/JUMBF",
                    source=f"WebP {fourcc.decode('ascii', errors='replace')}",
                    key="C2PA_Manifest",
                    value=f"WebP provenance box ({size} bytes)",
                    action="remove",
                )
            )
        elif fourcc not in safe_chunks:
            fname = fourcc.decode("ascii", errors="replace").strip()
            cat = "C2PA/JUMBF" if b"c2pa" in cdata.lower() or b"jumb" in cdata.lower() else "Container"
            items.append(
                ProvenanceItem(
                    category=cat,
                    source=f"WebP {fname}",
                    key=f"Chunk:{fname}",
                    value=f"Metadata chunk ({size} bytes)",
                    action="remove",
                )
            )

    return orientation, dpi, icc_bytes


def inspect_image_bytes(raw: bytes, filename: str = "image", path_str: str = "") -> InspectionReport:
    items: List[ProvenanceItem] = []
    warnings: List[str] = []

    with Image.open(io.BytesIO(raw)) as img:
        fmt = (img.format or Path(filename).suffix.lstrip(".").upper() or "UNKNOWN").upper()
        width, height = img.size
        color_mode = img.mode
        has_alpha = color_mode in ("RGBA", "LA", "PA", "RGBa", "La") or ("transparency" in img.info)
        pil_icc = img.info.get("icc_profile")
        pil_dpi = img.info.get("dpi")
        pil_exif = img.getexif()

    orientation = 1
    container_dpi: Optional[Tuple[float, float]] = None
    container_icc: Optional[bytes] = None

    if raw.startswith(b"\xFF\xD8"):
        fmt = "JPEG"
        orientation, container_dpi, container_icc = _inspect_jpeg(raw, items)
    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        fmt = "PNG"
        orientation, container_dpi, container_icc = _inspect_png(raw, items)
    elif len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        fmt = "WEBP"
        orientation, container_dpi, container_icc = _inspect_webp(raw, items)
    else:
        # Generic Pillow fallback (TIFF, BMP, HEIF, etc.)
        if pil_exif:
            for tag_id, val in pil_exif.items():
                if tag_id == 0x0112 and isinstance(val, int) and 1 <= val <= 8:
                    orientation = val
                tag_name = EXIF_TAG_NAMES.get(tag_id, f"0x{tag_id:04X}")
                if tag_id in (256, 257, 258, 259, 262, 273, 277, 278, 279, 282, 283, 284, 296, 338, 34675):
                    continue  # Baseline TIFF image/resolution/ICC structural tags
                items.append(
                    ProvenanceItem("EXIF", f"{fmt} EXIF", tag_name, _truncate_text(val), "remove")
                )
        with Image.open(io.BytesIO(raw)) as img:
            for k, v in img.info.items():
                if k in ("icc_profile", "dpi", "jfif", "jfif_version", "jfif_unit", "jfif_density", "compression", "progressive", "transparency", "gamma", "chromaticity", "srgb"):
                    continue
                if k == "xmp" and isinstance(v, (bytes, str)):
                    b = v if isinstance(v, bytes) else v.encode("utf-8", errors="replace")
                    _parse_xmp_xml_safe(b, f"{fmt} XMP", items)
                elif k == "exif":
                    continue
                else:
                    items.append(ProvenanceItem("Container", f"{fmt} info", str(k), _truncate_text(v), "remove"))

    icc_profile = container_icc or pil_icc
    dpi: Optional[Tuple[float, float]] = None
    if container_dpi:
        dpi = (float(container_dpi[0]), float(container_dpi[1]))
    elif pil_dpi and len(pil_dpi) >= 2 and float(pil_dpi[0]) > 0 and float(pil_dpi[1]) > 0:
        dpi = (float(pil_dpi[0]), float(pil_dpi[1]))

    icc_name = extract_icc_description(icc_profile) if icc_profile else None
    if icc_profile:
        items.append(
            ProvenanceItem(
                category="ICC",
                source="Color Profile",
                key="ICCProfile",
                value=f"{icc_name or 'Embedded'} ({len(icc_profile)} bytes)",
                action="preserve",
            )
        )
    if dpi:
        items.append(
            ProvenanceItem(
                category="DPI",
                source="Resolution",
                key="DPI",
                value=f"{dpi[0]:.1f} x {dpi[1]:.1f} DPI",
                action="preserve",
            )
        )

    return InspectionReport(
        path=path_str,
        filename=filename,
        format=fmt,
        width=width,
        height=height,
        color_mode=color_mode,
        has_alpha=has_alpha,
        file_size_bytes=len(raw),
        orientation=orientation,
        dpi=dpi,
        has_icc=bool(icc_profile),
        icc_name=icc_name,
        icc_size_bytes=len(icc_profile) if icc_profile else 0,
        icc_profile=icc_profile,
        items=items,
        warnings=warnings,
    )


def inspect_image_file(file_path: str | Path) -> InspectionReport:
    path = Path(file_path)
    raw = path.read_bytes()
    return inspect_image_bytes(raw, filename=path.name, path_str=str(path))
