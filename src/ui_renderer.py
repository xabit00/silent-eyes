"""
ui_renderer.py - Presentation-layer UI theme, typography, vector icons,
ROI-only translucent overlays, and cached sidebar renderer for Silent Eyes.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    _PIL_AVAILABLE = True
except ImportError:
    Image = None
    ImageDraw = None
    ImageFont = None
    _PIL_AVAILABLE = False

from src.config import BLINK_INTENTIONAL_MIN_S, BLINK_LONG_SPEAK_S


def _hex_bgr(hex_str: str) -> Tuple[int, int, int]:
    h = hex_str.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def _bgr_to_rgb(bgr: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (bgr[2], bgr[1], bgr[0])


# ── Unified Dark Assistive-Tech Palette (BGR) ─────────────────────────────────
BG_CANVAS         = _hex_bgr("#090D12")
BG_SIDEBAR        = _hex_bgr("#0D1117")
SURFACE_CARD      = _hex_bgr("#161B22")
SURFACE_ELEVATED  = _hex_bgr("#1C232D")
SURFACE_KEYCAP    = _hex_bgr("#212936")
BORDER_SUBTLE     = _hex_bgr("#2A3441")
DIVIDER_MUTED     = _hex_bgr("#303B4A")

TEXT_PRIMARY      = _hex_bgr("#F0F4F8")
TEXT_SECONDARY    = _hex_bgr("#94A3B8")
TEXT_MUTED        = _hex_bgr("#64748B")
TEXT_DARK         = _hex_bgr("#0B1218")

# Mode accents
ACCENT_KEYBOARD   = _hex_bgr("#22C55E")
TINT_KEYBOARD     = _hex_bgr("#10291C")
ACCENT_BLINK      = _hex_bgr("#06B6D4")
TINT_BLINK        = _hex_bgr("#0D2632")
ACCENT_PSL        = _hex_bgr("#A855F7")
TINT_PSL          = _hex_bgr("#221333")

# Semantic colors (amber for warnings/cooldowns, crimson red strictly for Emergency)
AMBER_WARN        = _hex_bgr("#F59E0B")
TINT_AMBER        = _hex_bgr("#2B200E")
CRIMSON_ALERT     = _hex_bgr("#EF4444")
TINT_CRIMSON      = _hex_bgr("#2A1316")
SHADOW_DARK       = _hex_bgr("#06080B")


def _mode_style(mode: str) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], str]:
    if mode == "blink":
        return ACCENT_BLINK, TINT_BLINK, "MODE: BLINK"
    if mode == "psl":
        return ACCENT_PSL, TINT_PSL, "MODE: PSL SIGN"
    return ACCENT_KEYBOARD, TINT_KEYBOARD, "MODE: KEYBOARD"


# ── Offline Font Cache (Pillow when available, OpenCV LINE_AA fallback) ───────
class _FontManager:
    def __init__(self) -> None:
        self.use_pil = False
        self.fonts: Dict[str, object] = {}
        if not _PIL_AVAILABLE:
            return

        win_fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
        reg_path = self._first_existing([
            os.path.join(win_fonts, "segoeui.ttf"),
            os.path.join(win_fonts, "arial.ttf"),
        ])
        semi_path = self._first_existing([
            os.path.join(win_fonts, "seguisb.ttf"),
            os.path.join(win_fonts, "segoeuib.ttf"),
            reg_path or "",
        ])
        bold_path = self._first_existing([
            os.path.join(win_fonts, "segoeuib.ttf"),
            semi_path or "",
        ])
        mono_path = self._first_existing([
            os.path.join(win_fonts, "consola.ttf"),
            os.path.join(win_fonts, "lucon.ttf"),
            semi_path or "",
        ])

        if not (reg_path and bold_path and mono_path):
            return

        try:
            self.fonts = {
                "title":     ImageFont.truetype(bold_path, 24),
                "subtitle":  ImageFont.truetype(semi_path, 11),
                "card_title": ImageFont.truetype(bold_path, 16),
                "card_sub":  ImageFont.truetype(reg_path, 13),
                "psl_title": ImageFont.truetype(bold_path, 14),
                "psl_sub":   ImageFont.truetype(reg_path, 12),
                "pill":      ImageFont.truetype(bold_path, 11),
                "keycap":    ImageFont.truetype(mono_path, 12),
                "key_label": ImageFont.truetype(semi_path, 12),
                "hud":       ImageFont.truetype(semi_path, 13),
                "hud_mono":  ImageFont.truetype(mono_path, 12),
                "em_title":  ImageFont.truetype(bold_path, 13),
                "em_sub":    ImageFont.truetype(reg_path, 12),
                "footer_h":  ImageFont.truetype(bold_path, 13),
                "footer_b":  ImageFont.truetype(reg_path, 12),
                "debug":     ImageFont.truetype(mono_path, 12),
            }
            self.use_pil = True
        except Exception:
            self.fonts = {}
            self.use_pil = False

    @staticmethod
    def _first_existing(paths: List[str]) -> Optional[str]:
        for p in paths:
            if p and os.path.exists(p):
                return p
        return None


_FONTS = _FontManager()

_CV_FONT_SPECS = {
    "title":      (cv2.FONT_HERSHEY_DUPLEX,  0.78, 2),
    "subtitle":   (cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1),
    "card_title": (cv2.FONT_HERSHEY_DUPLEX,  0.56, 1),
    "card_sub":   (cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1),
    "psl_title":  (cv2.FONT_HERSHEY_DUPLEX,  0.46, 1),
    "psl_sub":    (cv2.FONT_HERSHEY_SIMPLEX, 0.37, 1),
    "pill":       (cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1),
    "keycap":     (cv2.FONT_HERSHEY_SIMPLEX, 0.41, 1),
    "key_label":  (cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1),
    "hud":        (cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1),
    "hud_mono":   (cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1),
    "em_title":   (cv2.FONT_HERSHEY_DUPLEX,  0.43, 1),
    "em_sub":     (cv2.FONT_HERSHEY_SIMPLEX, 0.37, 1),
    "footer_h":   (cv2.FONT_HERSHEY_DUPLEX,  0.44, 1),
    "footer_b":   (cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1),
    "debug":      (cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1),
}

# Dummy 1x1 ImageDraw for exact Pillow text measurement without creating image buffers
_MEASURE_DRAW = ImageDraw.Draw(Image.new("RGB", (1, 1))) if _PIL_AVAILABLE else None


def measure_text(text: str, role: str) -> Tuple[int, int]:
    """Return (width, height) in pixels for exact centering and auto-fit truncation."""
    if _FONTS.use_pil and _MEASURE_DRAW is not None and role in _FONTS.fonts:
        bbox = _MEASURE_DRAW.textbbox((0, 0), text, font=_FONTS.fonts[role])
        return max(0, bbox[2] - bbox[0]), max(0, bbox[3] - bbox[1])
    font, scale, thick = _CV_FONT_SPECS.get(role, (cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1))
    (w, h), _ = cv2.getTextSize(text, font, scale, thick)
    return w, h


def fit_text_ellipsis(text: str, role: str, max_width: int) -> str:
    """Truncate text cleanly with '...' if it would exceed max_width."""
    if max_width <= 8 or not text:
        return ""
    w, _ = measure_text(text, role)
    if w <= max_width:
        return text
    ell = "..."
    ell_w, _ = measure_text(ell, role)
    if ell_w >= max_width:
        return ""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cand = text[:mid].rstrip() + ell
        cw, _ = measure_text(cand, role)
        if cw <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + ell


def _pil_text(draw, xy: Tuple[int, int], text: str, role: str, bgr_color: Tuple[int, int, int], anchor: str = "lt") -> None:
    draw.text(xy, text, font=_FONTS.fonts[role], fill=_bgr_to_rgb(bgr_color), anchor=anchor)


def draw_text_cv(img: np.ndarray, text: str, x: int, y_top: int, role: str,
                 bgr_color: Tuple[int, int, int], max_width: Optional[int] = None) -> None:
    """Draw single-line text onto BGR canvas (top-left anchored) with fallback."""
    if max_width is not None:
        text = fit_text_ellipsis(text, role, max_width)
    if not text:
        return
    if _FONTS.use_pil and role in _FONTS.fonts:
        _, h = measure_text(text, role)
        x1 = max(0, x - 2)
        y1 = max(0, y_top - 4)
        w, _ = measure_text(text, role)
        x2 = min(img.shape[1], x + w + 8)
        y2 = min(img.shape[0], y_top + h + 10)
        if x2 <= x1 or y2 <= y1:
            return
        roi_rgb = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(roi_rgb)
        d = ImageDraw.Draw(pil_img)
        d.text((x - x1, y_top - y1), text, font=_FONTS.fonts[role], fill=_bgr_to_rgb(bgr_color), anchor="lt")
        img[y1:y2, x1:x2] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        return

    font, scale, thick = _CV_FONT_SPECS.get(role, (cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1))
    (_, th), _ = cv2.getTextSize(text, font, scale, thick)
    cv2.putText(img, text, (x, y_top + th), font, scale, bgr_color, thick, cv2.LINE_AA)


# ── Lightweight OpenCV Rounded-Shape & ROI Translucency Helpers ───────────────
def _rounded_mask(w: int, h: int, r: int) -> np.ndarray:
    r = max(0, min(r, w // 2, h // 2))
    mask = np.zeros((h, w), dtype=np.uint8)
    if r == 0:
        mask[:] = 255
        return mask
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    cv2.circle(mask, (r, r), r, 255, -1, cv2.LINE_AA)
    cv2.circle(mask, (w - r - 1, r), r, 255, -1, cv2.LINE_AA)
    cv2.circle(mask, (r, h - r - 1), r, 255, -1, cv2.LINE_AA)
    cv2.circle(mask, (w - r - 1, h - r - 1), r, 255, -1, cv2.LINE_AA)
    return mask


def draw_rounded_rect(
    img: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    radius: int,
    fill_color: Optional[Tuple[int, int, int]] = None,
    border_color: Optional[Tuple[int, int, int]] = None,
    thickness: int = 1,
) -> None:
    """Fast rounded rectangle primitive (filled and/or outlined)."""
    x1, y1 = int(x1), int(y1)
    x2, y2 = int(x2), int(y2)
    if x2 <= x1 or y2 <= y1:
        return
    w, h = x2 - x1, y2 - y1
    r = max(0, min(radius, w // 2, h // 2))

    if fill_color is not None:
        if r <= 1:
            cv2.rectangle(img, (x1, y1), (x2, y2), fill_color, -1)
        else:
            cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), fill_color, -1)
            cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), fill_color, -1)
            cv2.circle(img, (x1 + r, y1 + r), r, fill_color, -1, cv2.LINE_AA)
            cv2.circle(img, (x2 - r, y1 + r), r, fill_color, -1, cv2.LINE_AA)
            cv2.circle(img, (x1 + r, y2 - r), r, fill_color, -1, cv2.LINE_AA)
            cv2.circle(img, (x2 - r, y2 - r), r, fill_color, -1, cv2.LINE_AA)

    if border_color is not None and thickness > 0:
        if r <= 1:
            cv2.rectangle(img, (x1, y1), (x2, y2), border_color, thickness, cv2.LINE_AA)
        else:
            cv2.line(img, (x1 + r, y1), (x2 - r, y1), border_color, thickness, cv2.LINE_AA)
            cv2.line(img, (x1 + r, y2), (x2 - r, y2), border_color, thickness, cv2.LINE_AA)
            cv2.line(img, (x1, y1 + r), (x1, y2 - r), border_color, thickness, cv2.LINE_AA)
            cv2.line(img, (x2, y1 + r), (x2, y2 - r), border_color, thickness, cv2.LINE_AA)
            cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, border_color, thickness, cv2.LINE_AA)
            cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, border_color, thickness, cv2.LINE_AA)
            cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, border_color, thickness, cv2.LINE_AA)
            cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, border_color, thickness, cv2.LINE_AA)


_OVERLAY_COLOR_CACHE: dict = {}


def draw_translucent_rounded_rect(
    img: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    radius: int,
    color: Tuple[int, int, int],
    alpha: float = 0.82,
    border_color: Optional[Tuple[int, int, int]] = None,
    border_thickness: int = 1,
) -> None:
    """Apply translucent dark overlay strictly inside the small ROI rectangle."""
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(img.shape[1], int(x2)), min(img.shape[0], int(y2))
    if x2 <= x1 or y2 <= y1:
        return

    roi = img[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    mask = _rounded_mask(w, h, radius)
    ov_key = (w, h, color)
    overlay = _OVERLAY_COLOR_CACHE.get(ov_key)
    if overlay is None:
        overlay = np.full((h, w, 3), color, dtype=np.uint8)
        if len(_OVERLAY_COLOR_CACHE) > 24:
            _OVERLAY_COLOR_CACHE.clear()
        _OVERLAY_COLOR_CACHE[ov_key] = overlay

    blended = cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0)
    roi[:] = blended

    if border_color is not None and border_thickness > 0:
        draw_rounded_rect(img, x1, y1, x2 - 1, y2 - 1, radius, None, border_color, border_thickness)


def draw_centered_pill(
    img: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    text: str,
    role: str,
    fill_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int],
    border_color: Optional[Tuple[int, int, int]] = None,
    radius: int = 7,
    pil_draw=None,
) -> None:
    """Draw a rounded pill and truly center text horizontally & vertically."""
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    max_w = max(8, (x2 - x1) - 10)
    fitted = fit_text_ellipsis(text, role, max_w)

    if pil_draw is not None and _FONTS.use_pil and role in _FONTS.fonts:
        pil_draw.rounded_rectangle(
            [x1, y1, x2, y2],
            radius=radius,
            fill=_bgr_to_rgb(fill_color),
            outline=_bgr_to_rgb(border_color) if border_color is not None else None,
            width=1,
        )
        if fitted:
            pil_draw.text((cx, cy), fitted, font=_FONTS.fonts[role], fill=_bgr_to_rgb(text_color), anchor="mm")
        return

    draw_rounded_rect(img, x1, y1, x2, y2, radius, fill_color, border_color, 1)
    if not fitted:
        return

    if _FONTS.use_pil and role in _FONTS.fonts:
        roi_rgb = cv2.cvtColor(img[y1:y2 + 1, x1:x2 + 1], cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(roi_rgb)
        d = ImageDraw.Draw(pil_img)
        d.text((cx - x1, cy - y1), fitted, font=_FONTS.fonts[role], fill=_bgr_to_rgb(text_color), anchor="mm")
        img[y1:y2 + 1, x1:x2 + 1] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    else:
        font, scale, thick = _CV_FONT_SPECS.get(role, (cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1))
        (tw, th), baseline = cv2.getTextSize(fitted, font, scale, thick)
        tx = int(cx - tw / 2)
        ty = int(cy + (th - baseline // 2) / 2)
        cv2.putText(img, fitted, (tx, ty), font, scale, text_color, thick, cv2.LINE_AA)


# ── Minimal Lightweight Vector Icons for Phrase Cards & Emergency ─────────────
def _draw_phrase_icon(img: np.ndarray, idx: int, cx: int, cy: int, color: Tuple[int, int, int]) -> None:
    """Draw clean anti-aliased vector icons: water drop, bowl, plus, check, cross."""
    if idx == 0:  # WATER drop
        pts = np.array([[cx, cy - 10], [cx - 7, cy + 1], [cx + 7, cy + 1]], np.int32)
        cv2.fillPoly(img, [pts], color, cv2.LINE_AA)
        cv2.circle(img, (cx, cy + 3), 7, color, -1, cv2.LINE_AA)
    elif idx == 1:  # FOOD bowl + steam
        cv2.ellipse(img, (cx, cy + 1), (9, 7), 0, 0, 180, color, 2, cv2.LINE_AA)
        cv2.line(img, (cx - 9, cy + 1), (cx + 9, cy + 1), color, 2, cv2.LINE_AA)
        cv2.line(img, (cx - 4, cy - 3), (cx - 4, cy - 7), color, 1, cv2.LINE_AA)
        cv2.line(img, (cx, cy - 4), (cx, cy - 9), color, 1, cv2.LINE_AA)
        cv2.line(img, (cx + 4, cy - 3), (cx + 4, cy - 7), color, 1, cv2.LINE_AA)
    elif idx == 2:  # ASSISTANCE medical cross
        cv2.line(img, (cx, cy - 8), (cx, cy + 8), color, 3, cv2.LINE_AA)
        cv2.line(img, (cx - 8, cy), (cx + 8, cy), color, 3, cv2.LINE_AA)
    elif idx == 3:  # YES checkmark
        cv2.line(img, (cx - 8, cy), (cx - 2, cy + 6), color, 2, cv2.LINE_AA)
        cv2.line(img, (cx - 2, cy + 6), (cx + 9, cy - 6), color, 2, cv2.LINE_AA)
    elif idx == 4:  # NO cross
        cv2.line(img, (cx - 6, cy - 6), (cx + 6, cy + 6), color, 2, cv2.LINE_AA)
        cv2.line(img, (cx + 6, cy - 6), (cx - 6, cy + 6), color, 2, cv2.LINE_AA)


def _draw_alert_triangle(img: np.ndarray, cx: int, cy: int, color: Tuple[int, int, int]) -> None:
    pts = np.array([[cx, cy - 9], [cx - 9, cy + 7], [cx + 9, cy + 7]], np.int32)
    cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy - 4), (cx, cy + 2), color, 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy + 5), 1, color, -1, cv2.LINE_AA)


def _draw_hud_brackets(
    img: np.ndarray,
    cx: int, cy: int, w: int, h: int,
    accent: Tuple[int, int, int],
    thickness: int = 2,
    arm: int = 26,
) -> None:
    """Clean shadow-backed rounded L-brackets crisp on both light walls and dark clothing."""
    x1, y1 = cx - w // 2, cy - h // 2
    x2, y2 = cx + w // 2, cy + h // 2
    r = 12

    for col, th in ((SHADOW_DARK, thickness + 2), (accent, thickness)):
        # Top-left
        cv2.line(img, (x1 + r, y1), (x1 + arm, y1), col, th, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y1 + arm), col, th, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, col, th, cv2.LINE_AA)
        # Top-right
        cv2.line(img, (x2 - r, y1), (x2 - arm, y1), col, th, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y1 + arm), col, th, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, col, th, cv2.LINE_AA)
        # Bottom-left
        cv2.line(img, (x1 + r, y2), (x1 + arm, y2), col, th, cv2.LINE_AA)
        cv2.line(img, (x1, y2 - r), (x1, y2 - arm), col, th, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, col, th, cv2.LINE_AA)
        # Bottom-right
        cv2.line(img, (x2 - r, y2), (x2 - arm, y2), col, th, cv2.LINE_AA)
        cv2.line(img, (x2, y2 - r), (x2, y2 - arm), col, th, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, col, th, cv2.LINE_AA)


# ── Cached Sidebar Renderer + Full Dashboard Composer ─────────────────────────
class DashboardRenderer:
    """
    Renders the Silent Eyes dashboard with a cached sidebar NumPy image so static
    frames incur near-zero CPU overhead and preserve high FPS.
    """

    def __init__(self, canvas_w: int, canvas_h: int, cam_w: int) -> None:
        self.canvas_w = canvas_w
        self.canvas_h = canvas_h
        self.cam_w = cam_w
        self.sb_w = canvas_w - cam_w
        self._canvas_buf = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
        self._sidebar_cache_key: Optional[tuple] = None
        self._sidebar_cache_img: Optional[np.ndarray] = None
        self._hud_cache_key: Optional[tuple] = None
        self._hud_cache_fg: Optional[np.ndarray] = None
        self._hud_cache_mask: Optional[np.ndarray] = None

    @staticmethod
    def _fill_frame_to_box(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        fh, fw = frame.shape[:2]
        scale = max(target_w / fw, target_h / fh)
        nw, nh = int(fw * scale), int(fh * scale)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        xs = (nw - target_w) // 2
        ys = (nh - target_h) // 2
        return resized[ys:ys + target_h, xs:xs + target_w]

    def _build_sidebar_state_key(
        self,
        mode: str,
        index: int,
        phrases: list,
        is_speaking: bool,
        anim_tick: int,
        last_spoken_phrase: str,
        em_active: bool,
        em_in_cd: bool,
        em_cd_rem: int,
        blink_result: Optional[dict],
        psl_debug: Optional[dict],
        debug_mode: bool,
    ) -> tuple:
        if mode == "blink" and blink_result:
            b_state = blink_result.get("state", "OPEN")
            b_dur = round(float(blink_result.get("closed_duration", 0.0)), 2)
            b_cd = round(float(blink_result.get("cooldown_remaining", 0.0)), 1)
            b_prog = round(float(blink_result.get("hold_progress", 0.0)), 2)
            b_spk = round(float(blink_result.get("speak_progress", 0.0)), 2)
            blink_key = (b_state, b_dur, b_cd, b_prog, b_spk)
        else:
            blink_key = None

        if mode == "psl" and psl_debug:
            psl_key = (
                psl_debug.get("winning_sign"),
                psl_debug.get("vote_count", 0),
                psl_debug.get("vote_required", 4),
            )
        else:
            psl_key = None

        return (
            self.sb_w,
            self.canvas_h,
            mode,
            index,
            tuple(phrases),
            is_speaking,
            anim_tick if is_speaking else 0,
            last_spoken_phrase if (is_speaking or mode == "psl") else "",
            em_active,
            em_in_cd,
            em_cd_rem,
            blink_key,
            psl_key,
            debug_mode,
        )

    def _render_sidebar(
        self,
        mode: str,
        index: int,
        phrases: list,
        phrase_actions: list,
        psl_signs_display: list,
        is_speaking: bool,
        now: float,
        last_spoken_phrase: str,
        em_enabled: bool,
        em_active: bool,
        em_status_text: str,
        em_in_cd: bool,
        em_cd_rem: int,
        em_cooldown_total: int,
        blink_result: Optional[dict],
        psl_debug: Optional[dict],
        debug_mode: bool,
    ) -> np.ndarray:
        """Render the entire right sidebar (440x720) onto its own NumPy buffer."""
        sb = np.full((self.canvas_h, self.sb_w, 3), BG_SIDEBAR, dtype=np.uint8)
        accent, tint_fill, _ = _mode_style(mode)

        pad_x = 20
        right_x = self.sb_w - 20
        inner_w = right_x - pad_x

        # Subtle mode-colored accent rule at very top of sidebar
        cv2.rectangle(sb, (0, 0), (self.sb_w, 3), accent, -1)

        # ── 1. Header ─────────────────────────────────────────────────────────
        # Top-right OFFLINE pill
        draw_rounded_rect(sb, right_x - 76, 18, right_x, 40, 7, SURFACE_ELEVATED, BORDER_SUBTLE, 1)
        cv2.circle(sb, (right_x - 64, 29), 3, ACCENT_KEYBOARD, -1, cv2.LINE_AA)

        # ── 2. Shortcut Strip (4 evenly spaced keycap pills) ──────────────────
        shortcuts = [("M", "Mode"), ("C", "Calib"), ("D", "Debug"), ("Q", "Exit")]
        sc_gap = 8
        sc_w = (inner_w - sc_gap * 3) // 4
        sc_y1, sc_y2 = 78, 108
        for idx_s, (k_txt, _) in enumerate(shortcuts):
            sx1 = pad_x + idx_s * (sc_w + sc_gap)
            sx2 = sx1 + sc_w
            is_dbg_pill = (k_txt == "D" and debug_mode)
            pill_bg = tint_fill if is_dbg_pill else SURFACE_CARD
            pill_bd = accent if is_dbg_pill else BORDER_SUBTLE
            draw_rounded_rect(sb, sx1, sc_y1, sx2, sc_y2, 7, pill_bg, pill_bd, 1)
            # Keycap chip inside pill
            draw_rounded_rect(sb, sx1 + 6, sc_y1 + 5, sx1 + 26, sc_y2 - 5, 5, SURFACE_KEYCAP, DIVIDER_MUTED, 1)

        # Subtle divider below header
        cv2.line(sb, (pad_x, 70), (right_x, 70), DIVIDER_MUTED, 1)

        # ── 3. Emergency Alert System Card ────────────────────────────────────
        em_y1, em_y2 = 116, 170
        em_bg = TINT_CRIMSON if em_active else SURFACE_CARD
        em_bd = CRIMSON_ALERT if em_active else (AMBER_WARN if em_in_cd else BORDER_SUBTLE)
        draw_rounded_rect(sb, pad_x, em_y1, right_x, em_y2, 9, em_bg, em_bd, 1)
        # Thin left red accent stripe
        draw_rounded_rect(sb, pad_x, em_y1, pad_x + 5, em_y2, 3, CRIMSON_ALERT, None, 0)
        _draw_alert_triangle(sb, pad_x + 24, em_y1 + 26, CRIMSON_ALERT if not em_in_cd else AMBER_WARN)

        if em_in_cd and em_cooldown_total > 0:
            cd_ratio = min(max(em_cd_rem / float(em_cooldown_total), 0.0), 1.0)
            bar_x1, bar_x2 = pad_x + 12, right_x - 12
            bar_y = em_y2 - 5
            cv2.rectangle(sb, (bar_x1, bar_y), (bar_x2, bar_y + 2), SURFACE_KEYCAP, -1)
            cv2.rectangle(sb, (bar_x1, bar_y), (bar_x1 + int((bar_x2 - bar_x1) * cd_ratio), bar_y + 2), AMBER_WARN, -1)

        # ── 4. Phrase Cards or PSL Cards ──────────────────────────────────────
        if mode == "psl":
            start_y, card_h, gap = 180, 44, 7
            for i, item in enumerate(psl_signs_display):
                cy1 = start_y + i * (card_h + gap)
                cy2 = cy1 + card_h
                is_active = is_speaking and (last_spoken_phrase == item["text"])
                if is_active:
                    draw_rounded_rect(sb, pad_x, cy1, right_x, cy2, 9, tint_fill, accent, 2)
                    draw_rounded_rect(sb, pad_x, cy1, pad_x + 5, cy2, 3, accent, None, 0)
                else:
                    draw_rounded_rect(sb, pad_x, cy1, right_x, cy2, 9, SURFACE_CARD, BORDER_SUBTLE, 1)
                    draw_rounded_rect(sb, right_x - 68, cy1 + 10, right_x - 10, cy2 - 10, 6, SURFACE_KEYCAP, BORDER_SUBTLE, 1)
        else:
            start_y, card_h, gap = 180, 72, 10
            hold_prog = float(blink_result.get("hold_progress", 0.0)) if (mode == "blink" and blink_result) else 0.0
            speak_prog = float(blink_result.get("speak_progress", 0.0)) if (mode == "blink" and blink_result) else 0.0
            closed_dur = float(blink_result.get("closed_duration", 0.0)) if (mode == "blink" and blink_result) else 0.0

            for i in range(len(phrases)):
                cy1 = start_y + i * (card_h + gap)
                cy2 = cy1 + card_h
                is_sel = (i == index)

                if is_sel:
                    draw_rounded_rect(sb, pad_x, cy1, right_x, cy2, 10, tint_fill, accent, 2)
                    draw_rounded_rect(sb, pad_x, cy1, pad_x + 5, cy2, 3, accent, None, 0)
                    icon_bg = SURFACE_ELEVATED
                    icon_col = accent
                else:
                    draw_rounded_rect(sb, pad_x, cy1, right_x, cy2, 10, SURFACE_CARD, BORDER_SUBTLE, 1)
                    icon_bg = SURFACE_ELEVATED
                    icon_col = TEXT_SECONDARY

                # Consistent left vector icon slot (x = pad_x + 14 .. pad_x + 50)
                draw_rounded_rect(sb, pad_x + 14, cy1 + 18, pad_x + 50, cy1 + 54, 8, icon_bg, BORDER_SUBTLE, 1)
                _draw_phrase_icon(sb, i, pad_x + 32, cy1 + 36, icon_col)

                # Thin bottom hold bar inside active card in Blink mode
                if is_sel and mode == "blink" and closed_dur > 0.02:
                    prog = speak_prog if closed_dur >= BLINK_INTENTIONAL_MIN_S else hold_prog
                    bar_x1, bar_x2 = pad_x + 12, right_x - 12
                    bar_y = cy2 - 5
                    cv2.rectangle(sb, (bar_x1, bar_y), (bar_x2, bar_y + 2), SURFACE_KEYCAP, -1)
                    cv2.rectangle(sb, (bar_x1, bar_y), (bar_x1 + int((bar_x2 - bar_x1) * min(prog, 1.0)), bar_y + 2), accent, -1)

        # ── 5. Footer Card (clear spacing below NO card & bottom edge) ────────
        fy1, fy2 = 596, 702
        draw_rounded_rect(sb, pad_x, fy1, right_x, fy2, 10, SURFACE_CARD, BORDER_SUBTLE, 1)

        if is_speaking:
            # Animated bars are drawn directly on `full` after blitting the cached sidebar
            pass
        elif mode == "blink":
            b_dur = float(blink_result.get("closed_duration", 0.0)) if blink_result else 0.0
            b_prog = float(blink_result.get("hold_progress", 0.0)) if blink_result else 0.0
            b_spk = float(blink_result.get("speak_progress", 0.0)) if blink_result else 0.0
            b_state = blink_result.get("state", "OPEN") if blink_result else "OPEN"
            prog = b_spk if b_dur >= BLINK_INTENTIONAL_MIN_S else b_prog
            if b_state in ("TRIGGERED", "WAIT_FOR_OPEN"):
                prog = 1.0
            bx1, bx2 = pad_x + 14, right_x - 14
            by1, by2 = fy1 + 44, fy1 + 56
            draw_rounded_rect(sb, bx1, by1, bx2, by2, 5, SURFACE_KEYCAP, None, 0)
            fill_w = int((bx2 - bx1) * min(max(prog, 0.0), 1.0))
            if fill_w > 2:
                fill_c = ACCENT_KEYBOARD if b_dur >= BLINK_INTENTIONAL_MIN_S else accent
                draw_rounded_rect(sb, bx1, by1, bx1 + fill_w, by2, 5, fill_c, None, 0)
        elif mode == "psl":
            votes = psl_debug.get("vote_count", 0) if psl_debug else 0
            req = max(1, psl_debug.get("vote_required", 4) if psl_debug else 4)
            prog = min(votes / float(req), 1.0)
            bx1, bx2 = pad_x + 14, right_x - 14
            by1, by2 = fy1 + 44, fy1 + 56
            draw_rounded_rect(sb, bx1, by1, bx2, by2, 5, SURFACE_KEYCAP, None, 0)
            fill_w = int((bx2 - bx1) * prog)
            if fill_w > 2:
                draw_rounded_rect(sb, bx1, by1, bx1 + fill_w, by2, 5, accent, None, 0)

        # Single-pass Pillow text rendering for the cached sidebar (or CV fallback)
        pil_img = None
        pil_draw = None
        if _FONTS.use_pil:
            pil_img = Image.fromarray(cv2.cvtColor(sb, cv2.COLOR_BGR2RGB))
            pil_draw = ImageDraw.Draw(pil_img)

        def put_t(x: int, y: int, txt: str, role: str, col: Tuple[int, int, int], max_w: Optional[int] = None) -> None:
            if max_w is not None:
                txt = fit_text_ellipsis(txt, role, max_w)
            if not txt:
                return
            if pil_draw is not None and role in _FONTS.fonts:
                _pil_text(pil_draw, (x, y), txt, role, col, anchor="lt")
            else:
                draw_text_cv(sb, txt, x, y, role, col)

        # Header text
        put_t(pad_x, 14, "SILENT EYES", "title", TEXT_PRIMARY, 260)
        put_t(pad_x, 44, "ASSISTIVE NEURAL AAC", "subtitle", TEXT_SECONDARY, 260)
        if pil_draw is not None:
            _pil_text(pil_draw, (right_x - 32, 29), "OFFLINE", "pill", TEXT_SECONDARY, anchor="mm")
        else:
            draw_centered_pill(sb, right_x - 56, 18, right_x, 40, "OFFLINE", "pill", SURFACE_ELEVATED, TEXT_SECONDARY, None, 0)

        # Shortcut strip labels
        for idx_s, (k_txt, label_txt) in enumerate(shortcuts):
            sx1 = pad_x + idx_s * (sc_w + sc_gap)
            is_dbg_pill = (k_txt == "D" and debug_mode)
            if pil_draw is not None:
                _pil_text(pil_draw, (sx1 + 16, sc_y1 + 15), k_txt, "keycap", TEXT_PRIMARY, anchor="mm")
                _pil_text(pil_draw, (sx1 + 32, sc_y1 + 8), label_txt, "key_label", accent if is_dbg_pill else TEXT_SECONDARY, anchor="lt")
            else:
                draw_text_cv(sb, k_txt, sx1 + 11, sc_y1 + 8, "keycap", TEXT_PRIMARY)
                draw_text_cv(sb, label_txt, sx1 + 32, sc_y1 + 9, "key_label", accent if is_dbg_pill else TEXT_SECONDARY)

        # Emergency card text & right-aligned status pill
        em_heading = "EMERGENCY TRIGGERED" if em_active else "EMERGENCY ALERT"
        em_head_col = CRIMSON_ALERT if em_active else TEXT_PRIMARY
        put_t(pad_x + 42, em_y1 + 9, em_heading, "em_title", em_head_col, 240)

        if em_active and em_status_text:
            em_line = em_status_text
        elif em_in_cd:
            em_line = f"Siren cooldown active ({em_cd_rem}s left)"
        else:
            em_line = "[9]  ·  Hold [F] 3s  ·  3 Blinks"
        put_t(pad_x + 42, em_y1 + 29, em_line, "em_sub", TEXT_SECONDARY, 255)

        if em_active:
            em_pill_txt, em_pill_bg, em_pill_fg, em_pill_bd = "ACTIVE", CRIMSON_ALERT, TEXT_PRIMARY, CRIMSON_ALERT
        elif em_in_cd:
            em_pill_txt, em_pill_bg, em_pill_fg, em_pill_bd = f"CD {em_cd_rem}s", TINT_AMBER, AMBER_WARN, AMBER_WARN
        elif not em_enabled:
            em_pill_txt, em_pill_bg, em_pill_fg, em_pill_bd = "OFF", SURFACE_KEYCAP, TEXT_MUTED, BORDER_SUBTLE
        else:
            em_pill_txt, em_pill_bg, em_pill_fg, em_pill_bd = "READY", TINT_KEYBOARD, ACCENT_KEYBOARD, ACCENT_KEYBOARD

        draw_centered_pill(
            sb, right_x - 84, em_y1 + 13, right_x - 12, em_y1 + 37,
            em_pill_txt, "pill", em_pill_bg, em_pill_fg, em_pill_bd, radius=7, pil_draw=pil_draw,
        )

        # Cards text
        if mode == "psl":
            start_y, card_h, gap = 180, 44, 7
            for i, item in enumerate(psl_signs_display):
                cy1 = start_y + i * (card_h + gap)
                is_active = is_speaking and (last_spoken_phrase == item["text"])
                put_t(pad_x + 16, cy1 + 6, item["action"], "psl_title", TEXT_PRIMARY, 285)
                sub_line = f'"{item["text"]}"' if is_active else item["sub"]
                put_t(pad_x + 16, cy1 + 24, sub_line, "psl_sub", TEXT_PRIMARY if is_active else TEXT_SECONDARY, 285)
                if is_active:
                    draw_centered_pill(
                        sb, right_x - 74, cy1 + 10, right_x - 10, cy1 + 34,
                        "SPOKEN", "pill", accent, TEXT_DARK, accent, radius=6, pil_draw=pil_draw,
                    )
                else:
                    if pil_draw is not None:
                        _pil_text(pil_draw, (right_x - 39, cy1 + 22), item["icon"], "pill", TEXT_SECONDARY, anchor="mm")
                    else:
                        draw_centered_pill(sb, right_x - 68, cy1 + 10, right_x - 10, cy1 + 34, item["icon"], "pill", SURFACE_KEYCAP, TEXT_SECONDARY, BORDER_SUBTLE, 6)
        else:
            start_y, card_h, gap = 180, 72, 10
            text_x = pad_x + 62  # Exact aligned x-axis for ALL card titles and subtitles
            for i, phrase in enumerate(phrases):
                cy1 = start_y + i * (card_h + gap)
                is_sel = (i == index)
                meta = phrase_actions[i] if i < len(phrase_actions) else {"action": f"PHRASE {i + 1}", "sub": phrase}
                put_t(text_x, cy1 + 13, meta["action"], "card_title", TEXT_PRIMARY, 240)
                put_t(text_x, cy1 + 39, f'"{meta["sub"]}"', "card_sub", TEXT_PRIMARY if is_sel else TEXT_SECONDARY, 250)

                if is_sel:
                    draw_centered_pill(
                        sb, right_x - 76, cy1 + 14, right_x - 14, cy1 + 38,
                        "ACTIVE", "pill", accent, TEXT_DARK, accent, radius=7, pil_draw=pil_draw,
                    )
                else:
                    draw_centered_pill(
                        sb, right_x - 42, cy1 + 22, right_x - 14, cy1 + 50,
                        str(i + 1), "keycap", SURFACE_KEYCAP, TEXT_SECONDARY, BORDER_SUBTLE, radius=7, pil_draw=pil_draw,
                    )

        # Footer text (auto-fitted, zero clipping)
        if is_speaking:
            put_t(pad_x + 14, fy1 + 12, "SPEAKING NOW", "footer_h", accent, 200)
            put_t(pad_x + 14, fy1 + 36, f'"{last_spoken_phrase}"', "footer_b", TEXT_PRIMARY, inner_w - 28)
        elif mode == "blink":
            b_state = blink_result.get("state", "OPEN") if blink_result else "OPEN"
            b_dur = float(blink_result.get("closed_duration", 0.0)) if blink_result else 0.0
            b_cd = float(blink_result.get("cooldown_remaining", 0.0)) if blink_result else 0.0
            ui_state = "BLINKING" if b_state == "CLOSING" else b_state
            put_t(pad_x + 14, fy1 + 14, f"BLINK FSM: {ui_state}", "footer_h", accent, 230)
            right_lbl = f"CD: {b_cd:.1f}s" if b_state == "COOLDOWN" else f"Hold: {b_dur:.2f}s"
            lbl_w, _ = measure_text(right_lbl, "hud_mono")
            put_t(right_x - 14 - lbl_w, fy1 + 15, right_lbl, "hud_mono", AMBER_WARN if b_state == "COOLDOWN" else TEXT_SECONDARY)
            put_t(
                pad_x + 14, fy1 + 70,
                f"~{BLINK_INTENTIONAL_MIN_S:.1f}s Blink: Next   |   ~{BLINK_LONG_SPEAK_S:.1f}s Hold / Enter: Speak",
                "footer_b", TEXT_SECONDARY, inner_w - 28,
            )
        elif mode == "psl":
            win_sign = psl_debug.get("winning_sign") if psl_debug else None
            votes = psl_debug.get("vote_count", 0) if psl_debug else 0
            req = psl_debug.get("vote_required", 4) if psl_debug else 4
            put_t(pad_x + 14, fy1 + 14, "PSL SIGN-TO-SPEECH", "footer_h", accent, 230)
            vote_lbl = f"{win_sign} {votes}/{req}" if win_sign else f"Votes {votes}/{req}"
            vw, _ = measure_text(vote_lbl, "hud_mono")
            put_t(right_x - 14 - vw, fy1 + 15, vote_lbl, "hud_mono", TEXT_SECONDARY)
            put_t(
                pad_x + 14, fy1 + 70,
                "Show 1 or 2 hand gesture   |   [D] Debug Overlay",
                "footer_b", TEXT_SECONDARY, inner_w - 28,
            )
        else:
            put_t(pad_x + 14, fy1 + 14, "KEYBOARD CONTROLS", "footer_h", accent, inner_w - 28)
            put_t(pad_x + 14, fy1 + 42, "1-5 Select   |   Arrows Move   |   Enter Speak", "footer_b", TEXT_PRIMARY, inner_w - 28)
            put_t(pad_x + 14, fy1 + 70, "Offline voice synthesis active (SAPI5)", "footer_b", TEXT_SECONDARY, inner_w - 28)

        if pil_img is not None:
            sb = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

        return sb

    def compose(
        self,
        frame: np.ndarray,
        phrases: list,
        phrase_actions: list,
        psl_signs_display: list,
        index: int,
        mode: str,
        blink_result: Optional[dict],
        speaking_until: float,
        last_spoken_phrase: str,
        emergency_status: Optional[dict] = None,
        emergency_triggered: bool = False,
        emergency_status_text: str = "",
        emergency_cooldown_total: int = 20,
        fps: float = 0.0,
        debug_mode: bool = False,
        psl_debug: Optional[dict] = None,
        system_warning: str = "",
    ) -> np.ndarray:
        """Compose the 1280x720 dashboard using display copy + cached sidebar."""
        full = self._canvas_buf
        now = time.monotonic()
        is_speaking = (now < speaking_until)
        accent, _, mode_pill_text = _mode_style(mode)

        # 1. Camera Viewport (Left 840x720) — drawn strictly on scaled display copy
        cam_tile = self._fill_frame_to_box(frame, self.cam_w, self.canvas_h)
        full[:, :self.cam_w] = cam_tile

        # Crisp shadow-backed center targeting reticle (260x260)
        _draw_hud_brackets(full, self.cam_w // 2, self.canvas_h // 2, 260, 260, accent=accent, thickness=2, arm=26)

        # Top HUD Bar (ROI-only translucent rounded bar)
        hx1, hy1, hx2, hy2 = 18, 16, self.cam_w - 18, 62
        draw_translucent_rounded_rect(full, hx1, hy1, hx2, hy2, 10, BG_SIDEBAR, alpha=0.82, border_color=BORDER_SUBTLE, border_thickness=1)

        # Left status dot & status text
        face_detected = blink_result.get("face_detected", False) if blink_result else False
        is_open = blink_result.get("eyes_open", True) if blink_result else True
        avg_ear = float(blink_result.get("avg_ear", 0.0)) if blink_result else 0.0
        close_thr = float(blink_result.get("close_threshold", 0.19)) if blink_result else 0.19
        open_thr = float(blink_result.get("open_threshold", 0.23)) if blink_result else 0.23
        fsm_state = blink_result.get("state", "OPEN") if blink_result else "OPEN"

        if mode == "blink":
            dot_col = accent if face_detected else CRIMSON_ALERT
            ui_state = "BLINKING" if fsm_state == "CLOSING" else fsm_state
            status_lbl = f"BLINK: {ui_state}" if face_detected else "NO FACE"
            center_hint = f"EAR {avg_ear:.2f} [C:{close_thr:.2f} O:{open_thr:.2f}]"
            hint_col = TEXT_PRIMARY if is_open else AMBER_WARN
        elif mode == "psl":
            h_cnt = psl_debug.get("hand_count", 0) if psl_debug else 0
            dot_col = accent
            status_lbl = f"PSL LIVE ({h_cnt}H)"
            center_hint = "Show 1 or 2 hand gesture"
            hint_col = TEXT_SECONDARY
        else:
            dot_col = accent
            status_lbl = "KEYBOARD LIVE"
            center_hint = "1-5 Select  ·  Enter Speak"
            hint_col = TEXT_SECONDARY

        cv2.circle(full, (hx1 + 18, (hy1 + hy2) // 2), 5, dot_col, -1, cv2.LINE_AA)

        # Right side of HUD bar: FPS pill + centered Mode pill + single-ROI HUD text
        mode_pw = 136
        mode_x2 = hx2 - 10
        mode_x1 = mode_x2 - mode_pw
        fps_pw = 66
        fps_x2 = mode_x1 - 8
        fps_x1 = fps_x2 - fps_pw

        draw_rounded_rect(full, fps_x1, hy1 + 10, fps_x2, hy2 - 10, 6, SURFACE_KEYCAP, BORDER_SUBTLE, 1)
        draw_rounded_rect(full, mode_x1, hy1 + 9, mode_x2, hy2 - 9, 7, accent, accent, 1)

        status_x = hx1 + 32
        hint_x = status_x + 158
        hint_max_w = max(40, fps_x1 - hint_x - 12)

        if _FONTS.use_pil:
            fps_int = int(round(fps))
            hud_key = (mode, status_lbl, center_hint, fps_int, hint_col)
            if hud_key != self._hud_cache_key or self._hud_cache_fg is None:
                fitted_status = fit_text_ellipsis(status_lbl, "hud", 150)
                fitted_hint = fit_text_ellipsis(center_hint, "hud_mono", hint_max_w)
                fps_txt = fit_text_ellipsis(f"{fps_int} FPS", "hud_mono", fps_pw - 10)
                mode_txt = fit_text_ellipsis(mode_pill_text, "pill", mode_pw - 10)
                hud_w, hud_h = hx2 - hx1, hy2 - hy1
                pil_hud = Image.new("RGBA", (hud_w, hud_h), (0, 0, 0, 0))
                dh = ImageDraw.Draw(pil_hud)
                mid_y = hud_h // 2
                if fitted_status:
                    dh.text((status_x - hx1, mid_y), fitted_status, font=_FONTS.fonts["hud"], fill=_bgr_to_rgb(TEXT_PRIMARY) + (255,), anchor="lm")
                if fitted_hint:
                    dh.text((hint_x - hx1, mid_y), fitted_hint, font=_FONTS.fonts["hud_mono"], fill=_bgr_to_rgb(hint_col) + (255,), anchor="lm")
                if fps_txt:
                    dh.text(((fps_x1 + fps_x2) // 2 - hx1, mid_y), fps_txt, font=_FONTS.fonts["hud_mono"], fill=_bgr_to_rgb(TEXT_SECONDARY) + (255,), anchor="mm")
                if mode_txt:
                    dh.text(((mode_x1 + mode_x2) // 2 - hx1, mid_y), mode_txt, font=_FONTS.fonts["pill"], fill=_bgr_to_rgb(TEXT_DARK) + (255,), anchor="mm")
                rgba = np.asarray(pil_hud)
                self._hud_cache_mask = rgba[:, :, 3] > 32
                self._hud_cache_fg = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
                self._hud_cache_key = hud_key

            roi_hud = full[hy1:hy2, hx1:hx2]
            roi_hud[self._hud_cache_mask] = self._hud_cache_fg[self._hud_cache_mask]
        else:
            fitted_status = fit_text_ellipsis(status_lbl, "hud", 150)
            fitted_hint = fit_text_ellipsis(center_hint, "hud_mono", hint_max_w)
            fps_txt = fit_text_ellipsis(f"{fps:.0f} FPS", "hud_mono", fps_pw - 10)
            mode_txt = fit_text_ellipsis(mode_pill_text, "pill", mode_pw - 10)
            draw_centered_pill(full, fps_x1, hy1 + 10, fps_x2, hy2 - 10, fps_txt, "hud_mono", SURFACE_KEYCAP, TEXT_SECONDARY, BORDER_SUBTLE, 6)
            draw_centered_pill(full, mode_x1, hy1 + 9, mode_x2, hy2 - 9, mode_txt, "pill", accent, TEXT_DARK, accent, 7)
            draw_text_cv(full, fitted_status, status_x, hy1 + 13, "hud", TEXT_PRIMARY)
            draw_text_cv(full, fitted_hint, hint_x, hy1 + 14, "hud_mono", hint_col)

        # Toggleable Debug Overlay ([D] key) — shared translucent style
        if debug_mode and mode == "blink" and blink_result is not None:
            raw_ear = float(blink_result.get("raw_ear", 0.0))
            closed_dur = float(blink_result.get("closed_duration", 0.0))
            cd_rem = float(blink_result.get("cooldown_remaining", 0.0))
            draw_translucent_rounded_rect(full, 18, 72, 470, 130, 9, BG_SIDEBAR, alpha=0.88, border_color=accent, border_thickness=1)
            draw_text_cv(full, f"DEBUG FSM={fsm_state}  RawEAR={raw_ear:.3f}  Smooth={avg_ear:.3f}", 30, 82, "debug", TEXT_PRIMARY, 430)
            draw_text_cv(full, f"Close={close_thr:.3f}  Open={open_thr:.3f}  Hold={closed_dur:.2f}s  CD={cd_rem:.2f}s", 30, 104, "debug", TEXT_SECONDARY, 430)

        elif debug_mode and mode == "psl" and psl_debug is not None:
            h_cnt = psl_debug.get("hand_count", 0)
            h_labels = ", ".join(psl_debug.get("handedness", [])) or "None"
            top_cands = psl_debug.get("top_candidates", [])
            votes = psl_debug.get("vote_count", 0)
            req_votes = psl_debug.get("vote_required", 4)
            cd_rem_psl = psl_debug.get("cooldown_remaining", 0.0)
            latched = psl_debug.get("latched_sign") or "-"
            hands_dbg = psl_debug.get("hands", [])

            box_h = 62 + max(1, len(hands_dbg)) * 22
            draw_translucent_rounded_rect(full, 18, 72, 620, 72 + box_h, 9, BG_SIDEBAR, alpha=0.90, border_color=accent, border_thickness=1)
            draw_text_cv(full, f"PSL DEBUG  Hands={h_cnt} [{h_labels}]  Vote={votes}/{req_votes}  Latch={latched}  CD={cd_rem_psl:.1f}s", 30, 82, "debug", TEXT_PRIMARY, 578)
            cand_str = "  |  ".join(f"{i + 1}.{n}:{s:.2f}" for i, (n, s) in enumerate(top_cands[:3]))
            draw_text_cv(full, f"Top 3: {cand_str or 'No match'}", 30, 104, "debug", accent, 578)
            y_row = 126
            if not hands_dbg:
                draw_text_cv(full, "Fingers: waiting for hand landmarks...", 30, y_row, "debug", TEXT_SECONDARY, 578)
            else:
                for hd in hands_dbg[:2]:
                    st, ang = hd["states"], hd["angles"]
                    line = (
                        f"{hd['hand']}: T={st['thumb']}({ang['thumb']:.0f}) "
                        f"I={st['index']}({ang['index']:.0f}) M={st['middle']}({ang['middle']:.0f}) "
                        f"R={st['ring']}({ang['ring']:.0f}) P={st['pinky']}({ang['pinky']:.0f})"
                    )
                    draw_text_cv(full, line, 30, y_row, "debug", TEXT_SECONDARY, 578)
                    y_row += 22

        # Bottom camera status chip (only existing state: active blink hold OR active TTS speaking)
        if mode == "blink" and fsm_state in ("CLOSING", "TRIGGERED", "WAIT_FOR_OPEN") and blink_result:
            closed_dur = float(blink_result.get("closed_duration", 0.0))
            hold_prog = float(blink_result.get("hold_progress", 0.0))
            speak_prog = float(blink_result.get("speak_progress", 0.0))
            bar_w = 360
            bx = (self.cam_w - bar_w) // 2
            by = self.canvas_h - 70
            pill_col = ACCENT_KEYBOARD if fsm_state in ("TRIGGERED", "WAIT_FOR_OPEN") else accent
            draw_translucent_rounded_rect(full, bx - 16, by - 20, bx + bar_w + 16, by + 34, 10, BG_SIDEBAR, alpha=0.88, border_color=pill_col, border_thickness=1)
            if fsm_state in ("TRIGGERED", "WAIT_FOR_OPEN"):
                msg, prog = "SPEAK TRIGGERED — OPEN EYES", 1.0
            elif closed_dur < BLINK_INTENTIONAL_MIN_S:
                msg, prog = f"BLINKING ({closed_dur:.2f}s) — HOLD {BLINK_INTENTIONAL_MIN_S:.2f}s FOR NEXT", hold_prog
            else:
                msg, prog = f"RELEASE = NEXT  |  KEEP HOLDING ({BLINK_LONG_SPEAK_S:.1f}s) = SPEAK", speak_prog
            draw_text_cv(full, msg, bx, by - 10, "pill", pill_col, bar_w)
            draw_rounded_rect(full, bx, by + 16, bx + bar_w, by + 24, 4, SURFACE_KEYCAP, None, 0)
            fill_w = int(bar_w * min(max(prog, 0.0), 1.0))
            if fill_w > 2:
                draw_rounded_rect(full, bx, by + 16, bx + fill_w, by + 24, 4, pill_col, None, 0)

        elif is_speaking and last_spoken_phrase:
            chip_w = 460
            cx1 = (self.cam_w - chip_w) // 2
            cy1 = self.canvas_h - 56
            draw_translucent_rounded_rect(full, cx1, cy1, cx1 + chip_w, cy1 + 36, 9, BG_SIDEBAR, alpha=0.86, border_color=accent, border_thickness=1)
            cv2.circle(full, (cx1 + 16, cy1 + 18), 4, accent, -1, cv2.LINE_AA)
            draw_text_cv(full, f'SPEAKING: "{last_spoken_phrase}"', cx1 + 28, cy1 + 10, "hud", TEXT_PRIMARY, chip_w - 40)

        if system_warning:
            warn_w = min(self.cam_w - 36, 620)
            wx1 = (self.cam_w - warn_w) // 2
            wy1 = 72 if not debug_mode else 142
            draw_translucent_rounded_rect(full, wx1, wy1, wx1 + warn_w, wy1 + 32, 8, (22, 24, 48), alpha=0.90, border_color=AMBER_WARN, border_thickness=1)
            draw_text_cv(full, system_warning, wx1 + 14, wy1 + 8, "hud", AMBER_WARN, warn_w - 28)

        # 2. Cached Right Sidebar (blitted at memory-copy speed when unchanged)
        em_enabled = bool(emergency_status.get("enabled", True)) if emergency_status else False
        em_in_cd = bool(emergency_status.get("in_cooldown", False)) if emergency_status else False
        em_cd_rem = int(emergency_status.get("cooldown_remaining", 0)) if emergency_status else 0
        anim_tick = 0

        cache_key = self._build_sidebar_state_key(
            mode, index, phrases, is_speaking, anim_tick, last_spoken_phrase,
            emergency_triggered, em_in_cd, em_cd_rem, blink_result, psl_debug, debug_mode,
        )
        if cache_key != self._sidebar_cache_key or self._sidebar_cache_img is None:
            self._sidebar_cache_img = self._render_sidebar(
                mode, index, phrases, phrase_actions, psl_signs_display,
                is_speaking, now, last_spoken_phrase, em_enabled, emergency_triggered,
                emergency_status_text, em_in_cd, em_cd_rem, emergency_cooldown_total,
                blink_result, psl_debug, debug_mode,
            )
            self._sidebar_cache_key = cache_key

        full[:, self.cam_w:] = self._sidebar_cache_img

        # Draw smooth full-FPS voice equalizer bars directly over the cached sidebar footer
        if is_speaking:
            bar_base_x = self.cam_w + 36
            bar_base_y = 688
            for b in range(12):
                bar_h = int(8 + 16 * abs(np.sin(now * 10.0 + b * 0.65)))
                bx = bar_base_x + b * 24
                cv2.line(full, (bx, bar_base_y), (bx, bar_base_y - bar_h), accent, 4, cv2.LINE_AA)

        # Crisp 2px vertical divider between camera viewport and sidebar
        cv2.line(full, (self.cam_w, 0), (self.cam_w, self.canvas_h), DIVIDER_MUTED, 2)
        return full

    def compose_calibration(
        self,
        raw_frame: np.ndarray,
        remaining: float,
        progress: float,
        ear: Optional[float],
        sample_count: int,
    ) -> np.ndarray:
        """Render the calibration view matching the unified dark theme and palette."""
        full = self._canvas_buf
        cam_tile = self._fill_frame_to_box(raw_frame, self.cam_w, self.canvas_h)
        full[:, :self.cam_w] = cam_tile

        _draw_hud_brackets(full, self.cam_w // 2, self.canvas_h // 2, 260, 260, accent=ACCENT_BLINK, thickness=2, arm=26)
        draw_translucent_rounded_rect(full, 18, 16, self.cam_w - 18, 62, 10, BG_SIDEBAR, alpha=0.82, border_color=BORDER_SUBTLE, border_thickness=1)
        cv2.circle(full, (36, 39), 5, ACCENT_BLINK, -1, cv2.LINE_AA)
        draw_text_cv(full, "CALIBRATING...", 50, 29, "hud", TEXT_PRIMARY, 180)
        draw_text_cv(full, "Keep eyes relaxed & look at camera", 220, 30, "hud_mono", TEXT_SECONDARY, 420)
        draw_centered_pill(full, self.cam_w - 164, 25, self.cam_w - 28, 53, "SETUP: BLINK", "pill", ACCENT_BLINK, TEXT_DARK, ACCENT_BLINK, 7)

        sb = np.full((self.canvas_h, self.sb_w, 3), BG_SIDEBAR, dtype=np.uint8)
        cv2.rectangle(sb, (0, 0), (self.sb_w, 3), ACCENT_BLINK, -1)
        pad_x, right_x = 20, self.sb_w - 20
        draw_text_cv(sb, "SILENT EYES", pad_x, 14, "title", TEXT_PRIMARY, 260)
        draw_text_cv(sb, "OPEN-EYE BASELINE CALIBRATION", pad_x, 44, "subtitle", TEXT_SECONDARY, 320)
        cv2.line(sb, (pad_x, 70), (right_x, 70), DIVIDER_MUTED, 1)

        draw_rounded_rect(sb, pad_x, 92, right_x, 224, 10, SURFACE_CARD, BORDER_SUBTLE, 1)
        draw_rounded_rect(sb, pad_x, 92, pad_x + 5, 224, 3, ACCENT_BLINK, None, 0)
        draw_text_cv(sb, "STEP 1 OF 1", pad_x + 18, 108, "pill", ACCENT_BLINK, 140)
        draw_text_cv(sb, "Calibrating Natural Eye Shape", pad_x + 18, 134, "card_title", TEXT_PRIMARY, 360)
        draw_text_cv(sb, "Keep eyes naturally open toward the camera.", pad_x + 18, 168, "card_sub", TEXT_SECONDARY, 360)
        draw_text_cv(sb, "Do not squint or force eyes wide open.", pad_x + 18, 192, "card_sub", TEXT_MUTED, 360)

        draw_rounded_rect(sb, pad_x, 244, right_x, 386, 10, SURFACE_CARD, BORDER_SUBTLE, 1)
        ear_str = f"Live Eye Ratio: {ear:.3f}" if ear is not None else "Detecting Eyes..."
        ear_col = ACCENT_KEYBOARD if ear is not None else AMBER_WARN
        draw_text_cv(sb, ear_str, pad_x + 18, 262, "card_title", ear_col, 340)
        draw_text_cv(sb, f"Samples Collected: {sample_count}", pad_x + 18, 296, "card_sub", TEXT_SECONDARY, 340)
        draw_text_cv(sb, f"Time Remaining: {remaining:.1f}s", pad_x + 18, 322, "hud_mono", ACCENT_BLINK, 340)

        bx1, bx2 = pad_x + 18, right_x - 18
        draw_rounded_rect(sb, bx1, 354, bx2, 368, 6, SURFACE_KEYCAP, None, 0)
        fw = int((bx2 - bx1) * min(max(progress, 0.0), 1.0))
        if fw > 2:
            draw_rounded_rect(sb, bx1, 354, bx1 + fw, 368, 6, ACCENT_BLINK, None, 0)

        full[:, self.cam_w:] = sb
        cv2.line(full, (self.cam_w, 0), (self.cam_w, self.canvas_h), DIVIDER_MUTED, 2)
        return full
