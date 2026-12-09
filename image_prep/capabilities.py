"""Runtime capability detection for Core vs Enhanced processing engines."""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class EngineCapabilities:
    tier: str  # "enhanced" or "core"
    tier_label: str
    available: Dict[str, str] = field(default_factory=dict)
    missing_optional: List[str] = field(default_factory=list)
    forced_core: bool = False
    notice: str = ""

    @property
    def has_opencv(self) -> bool:
        return not self.forced_core and "opencv" in self.available

    @property
    def has_scipy(self) -> bool:
        return not self.forced_core and "scipy" in self.available

    @property
    def has_exifread(self) -> bool:
        return "exifread" in self.available

    @property
    def has_heif(self) -> bool:
        return "pillow_heif" in self.available

    def to_dict(self) -> dict:
        return {
            "tier": self.tier,
            "tier_label": self.tier_label,
            "available": dict(self.available),
            "missing_optional": list(self.missing_optional),
            "forced_core": self.forced_core,
            "notice": self.notice,
        }


def _probe_module(import_name: str) -> str | None:
    try:
        mod = importlib.import_module(import_name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return None


def detect_capabilities(force_core: bool | None = None) -> EngineCapabilities:
    if force_core is None:
        force_core = os.environ.get("IMAGE_PREP_CORE_ONLY", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }

    available: Dict[str, str] = {}
    missing_optional: List[str] = []

    for key, mod_name in (("pillow", "PIL"), ("numpy", "numpy")):
        ver = _probe_module(mod_name)
        if ver:
            available[key] = ver

    optional_probes = (
        ("opencv", "cv2", "opencv-python"),
        ("scipy", "scipy", "scipy"),
    )

    if not force_core:
        for key, mod_name, pkg_label in optional_probes:
            ver = _probe_module(mod_name)
            if ver:
                available[key] = ver
            else:
                missing_optional.append(pkg_label)
    else:
        missing_optional = [pkg_label for _, _, pkg_label in optional_probes]

    for key, mod_name in (("exifread", "exifread"), ("pillow_heif", "pillow_heif")):
        ver = _probe_module(mod_name)
        if ver:
            available[key] = ver

    has_enhanced = (not force_core) and ("opencv" in available) and ("scipy" in available)
    if has_enhanced:
        tier = "enhanced"
        tier_label = "Chế độ tăng cường (OpenCV + SciPy)"
        notice = (
            "Đang sử dụng bộ lọc bảo toàn biên (OpenCV) và biến đổi DCT-II / lấy mẫu lại chuẩn cao (SciPy)."
        )
    else:
        tier = "core"
        if force_core:
            tier_label = "Chế độ cơ bản (NumPy + Pillow — đã bật chế độ cơ bản)"
            notice = (
                "Đang chạy hoàn toàn bằng thành phần nhẹ (NumPy + Pillow). Mọi tính năng làm sạch metadata, "
                "điều chỉnh tín hiệu pixel thích ứng và kiểm định chất lượng vẫn hoạt động đầy đủ."
            )
        else:
            missing_str = ", ".join(missing_optional) if missing_optional else "OpenCV/SciPy"
            tier_label = f"Chế độ cơ bản (NumPy + Pillow — thiếu: {missing_str})"
            notice = (
                f"Máy chưa cài thành phần tăng cường ({missing_str}). Công cụ tự động chạy ở mức cơ bản "
                "bằng NumPy + Pillow mà không ảnh hưởng độ ổn định."
            )

    return EngineCapabilities(
        tier=tier,
        tier_label=tier_label,
        available=available,
        missing_optional=missing_optional,
        forced_core=bool(force_core),
        notice=notice,
    )
