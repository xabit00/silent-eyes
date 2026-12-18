"""
psl_recognizer.py - Pakistani Sign Language recognition using MediaPipe Tasks API.
Uses palm-normalized, joint-angle geometric features, a disjoint scored matcher
for all 8 PSL signs, sliding-window majority stabilization, and latch/cooldown.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from src.config import (
    PSL_COOLDOWN_S,
    PSL_DETECTION_CONFIDENCE,
    PSL_MIN_MARGIN,
    PSL_MIN_SCORE,
    PSL_MIN_VOTE_FRAMES,
    PSL_PRESENCE_CONFIDENCE,
    PSL_SMOOTH_WINDOW_FRAMES,
    PSL_TRACKING_CONFIDENCE,
)
from src.logger import get_logger

logger = get_logger("psl_recognizer")


@dataclass
class PSLSign:
    """A single PSL sign definition."""
    name: str
    text: str
    description: str


class PSLRecognizer:
    """
    Rule-based geometric PSL recognizer with MediaPipe HandLandmarker (VIDEO mode).
    All state (sliding-window votes, latch, cooldown) lives strictly in RAM.
    """

    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17),
    ]

    LANDMARK_NAMES = [
        "wrist",
        "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
        "index_mcp", "index_pip", "index_dip", "index_tip",
        "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
        "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
        "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
    ]

    def __init__(
        self,
        confidence_threshold: float = PSL_MIN_SCORE,
        create_landmarker: bool = True,
        mirrored_input: bool = True,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.mirrored_input = mirrored_input
        self.available = False
        self._landmarker = None
        self._latest_result = None

        self._last_timestamp_ms = 0
        self._vote_window: deque[Optional[str]] = deque(maxlen=PSL_SMOOTH_WINDOW_FRAMES)
        self._latched_sign: Optional[str] = None
        self._no_hand_frames: int = 0
        self._last_recognized = ""
        self._last_recognized_time = 0.0
        self._cooldown = PSL_COOLDOWN_S

        self.signs = self._define_psl_signs()
        self._sign_by_name = {s.name: s for s in self.signs}
        self.last_debug_info: dict = self._empty_debug_info()

        if create_landmarker:
            model_path = self._get_model_path()
            if os.path.exists(model_path):
                try:
                    base_opts = mp_python.BaseOptions(model_asset_path=model_path)
                    opts = mp_vision.HandLandmarkerOptions(
                        base_options=base_opts,
                        running_mode=mp_vision.RunningMode.VIDEO,
                        num_hands=2,
                        min_hand_detection_confidence=PSL_DETECTION_CONFIDENCE,
                        min_hand_presence_confidence=PSL_PRESENCE_CONFIDENCE,
                        min_tracking_confidence=PSL_TRACKING_CONFIDENCE,
                    )
                    self._landmarker = mp_vision.HandLandmarker.create_from_options(opts)
                    self.available = True
                    logger.info(f"Geometric Recognizer initialized (VIDEO mode, 2 hands, {len(self.signs)} signs).")
                except Exception as exc:
                    logger.error(f"Could not initialize HandLandmarker: {exc}")
            else:
                logger.error(f"'hand_landmarker.task' not found at {model_path}.")
        else:
            self.available = True

    @staticmethod
    def _get_model_path() -> str:
        here = os.path.dirname(__file__)
        return os.path.join(here, "hand_landmarker.task")

    def _next_timestamp_ms(self) -> int:
        ts_ms = time.monotonic_ns() // 1_000_000
        if ts_ms <= self._last_timestamp_ms:
            ts_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts_ms
        return ts_ms

    def _define_psl_signs(self) -> List[PSLSign]:
        """All 8 defined PSL signs preserved cleanly."""
        return [
            PSLSign(name="YES", text="Yes", description="Thumbs Up"),
            PSLSign(name="NO", text="No", description="Index finger pointing up"),
            PSLSign(name="WATER", text="I need water", description="3 fingers extended (W sign)"),
            PSLSign(name="FOOD", text="I need food", description="Fingers pinched to thumb"),
            PSLSign(name="HELP", text="I need help", description="Fist resting on open palm"),
            PSLSign(name="THANK_YOU", text="Thank you", description="Flat open palm"),
            PSLSign(name="PAIN", text="I have pain", description="Both index tips touching"),
            PSLSign(name="PEACE", text="Yes, I agree", description="Two fingers V / Peace sign"),
        ]

    @staticmethod
    def _empty_debug_info() -> dict:
        return {
            "hand_count": 0,
            "handedness": [],
            "hands": [],
            "top_candidates": [],
            "winning_sign": None,
            "vote_count": 0,
            "vote_required": PSL_MIN_VOTE_FRAMES,
            "cooldown_remaining": 0.0,
            "latched_sign": None,
        }

    def reset_state(self) -> None:
        """Reset temporal vote buffer, latch, and debug state (RAM only)."""
        self._vote_window.clear()
        self._latched_sign = None
        self._no_hand_frames = 0
        self._latest_result = None
        self.last_debug_info = self._empty_debug_info()

    # ── Feature Extraction (Wrist-Centered, Palm-Normalized, Angle-Based) ────

    @staticmethod
    def _to_pts(landmarks) -> np.ndarray:
        """Convert 21 MediaPipe landmarks or (x,y,z) tuples into shape (21, 3)."""
        pts = np.zeros((21, 3), dtype=np.float32)
        for i in range(min(21, len(landmarks))):
            lm = landmarks[i]
            if hasattr(lm, "x"):
                pts[i] = (lm.x, lm.y, lm.z)
            else:
                pts[i] = (lm[0], lm[1], lm[2] if len(lm) > 2 else 0.0)
        return pts

    @staticmethod
    def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        """Angle at vertex b in degrees [0, 180] using 2D+scaled-Z vectors."""
        # Weight Z lightly because MediaPipe monocular depth estimates have higher variance
        scale_vec = np.array([1.0, 1.0, 0.35], dtype=np.float32)
        v1 = (a - b) * scale_vec
        v2 = (c - b) * scale_vec
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        return math.degrees(math.acos(cos_val))

    @staticmethod
    def _norm2d(v: np.ndarray) -> float:
        return float(math.hypot(float(v[0]), float(v[1])))

    def extract_hand_features(self, landmarks, handedness_label: str = "Unknown") -> dict:
        """
        Extract translation-, scale-, and tilt-tolerant hand features.
        - Origin shifted to wrist (landmark 0)
        - Distances normalized by palm_scale = norm2d(middle_mcp - wrist)
        - Finger states scored continuously [0..1] using PIP/DIP joint angles + curl ratio
        """
        raw_pts = self._to_pts(landmarks)
        wrist = raw_pts[0]
        rel = raw_pts - wrist  # Translation invariant

        palm_scale = self._norm2d(rel[9])  # wrist -> middle MCP
        if palm_scale < 1e-4:
            palm_scale = max(self._norm2d(rel[5]), self._norm2d(rel[17]), 1e-3)

        norm_pts = rel / palm_scale  # Scale invariant

        # Correct label when camera frame is horizontally mirrored
        display_hand = handedness_label
        if self.mirrored_input and handedness_label in ("Left", "Right"):
            display_hand = "Right" if handedness_label == "Left" else "Left"

        # Finger bend angles & continuous extension scores [0..1]
        finger_defs = {
            "index":  (5, 6, 7, 8),
            "middle": (9, 10, 11, 12),
            "ring":   (13, 14, 15, 16),
            "pinky":  (17, 18, 19, 20),
        }

        finger_scores: Dict[str, float] = {}
        finger_states: Dict[str, str] = {}
        finger_angles: Dict[str, float] = {}

        for fname, (mcp, pip, dip, tip) in finger_defs.items():
            pip_ang = self._angle_deg(norm_pts[mcp], norm_pts[pip], norm_pts[dip])
            dip_ang = self._angle_deg(norm_pts[pip], norm_pts[dip], norm_pts[tip])
            avg_ang = 0.65 * pip_ang + 0.35 * dip_ang

            # Angle score: <= 95 deg -> 0.0 (curled), >= 160 deg -> 1.0 (extended)
            ang_score = float(np.clip((avg_ang - 95.0) / 65.0, 0.0, 1.0))

            # Radial curl ratio fallback (handles foreshortened camera views cleanly)
            d_tip = self._norm2d(norm_pts[tip])
            d_pip = self._norm2d(norm_pts[pip])
            d_mcp = max(self._norm2d(norm_pts[mcp]), 0.3)
            radial_ratio = d_tip / max(d_pip, d_mcp)
            rad_score = float(np.clip((radial_ratio - 0.85) / 0.65, 0.0, 1.0))

            # Joint angle dominates (tilt-invariant), radial supports
            score = float(np.clip(0.75 * ang_score + 0.25 * rad_score, 0.0, 1.0))
            finger_scores[fname] = score
            finger_angles[fname] = round(avg_ang, 1)
            finger_states[fname] = "ext" if score >= 0.60 else ("half" if score >= 0.35 else "curl")

        # Thumb extension (angle + palm-normalized spread from index_mcp & pinky_mcp)
        # Note: normalized distances to index_mcp & pinky_mcp are symmetric across Left/Right hands!
        thumb_mcp_ang = self._angle_deg(norm_pts[1], norm_pts[2], norm_pts[3])
        thumb_ip_ang = self._angle_deg(norm_pts[2], norm_pts[3], norm_pts[4])
        thumb_ang = 0.5 * thumb_mcp_ang + 0.5 * thumb_ip_ang

        d_thumb_idx_mcp = self._norm2d(norm_pts[4] - norm_pts[5])
        d_thumb_pinky_mcp = self._norm2d(norm_pts[4] - norm_pts[17])
        d_thumb_mid_mcp = self._norm2d(norm_pts[4] - norm_pts[9])

        thumb_ang_score = float(np.clip((thumb_ang - 115.0) / 50.0, 0.0, 1.0))
        thumb_spread = max(d_thumb_idx_mcp / 0.75, d_thumb_mid_mcp / 0.95)
        thumb_spread_score = float(np.clip((thumb_spread - 0.55) / 0.65, 0.0, 1.0))
        thumb_score = float(np.clip(0.55 * thumb_ang_score + 0.45 * thumb_spread_score, 0.0, 1.0))

        # Handedness-aware palm normal sign (consistent across mirrored left & right hands)
        v_idx = norm_pts[5, :2]
        v_pnk = norm_pts[17, :2]
        palm_cross_z = float(v_idx[0] * v_pnk[1] - v_idx[1] * v_pnk[0])
        hand_sign = -1.0 if display_hand == "Left" else 1.0
        palm_facing_score = palm_cross_z * hand_sign

        finger_scores["thumb"] = thumb_score
        finger_angles["thumb"] = round(thumb_ang, 1)
        finger_states["thumb"] = "ext" if thumb_score >= 0.55 else ("half" if thumb_score >= 0.35 else "curl")

        # Normalized pairwise fingertip distances
        d_thumb_index = self._norm2d(norm_pts[4] - norm_pts[8])
        d_thumb_middle = self._norm2d(norm_pts[4] - norm_pts[12])
        d_thumb_ring = self._norm2d(norm_pts[4] - norm_pts[16])
        d_index_middle = self._norm2d(norm_pts[8] - norm_pts[12])

        # Thumb vertical orientation (normalized dy < 0 means thumb pointing up)
        thumb_up_dy = float((norm_pts[4][1] - norm_pts[2][1]))
        # Index pointing up orientation
        index_up_dy = float((norm_pts[8][1] - norm_pts[5][1]))

        return {
            "raw_pts": raw_pts,
            "norm_pts": norm_pts,
            "palm_scale": palm_scale,
            "handedness": display_hand,
            "palm_facing": palm_facing_score,
            "scores": finger_scores,
            "states": finger_states,
            "angles": finger_angles,
            "d_thumb_index": d_thumb_index,
            "d_thumb_middle": d_thumb_middle,
            "d_thumb_ring": d_thumb_ring,
            "d_thumb_pinky_mcp": d_thumb_pinky_mcp,
            "d_index_middle": d_index_middle,
            "thumb_up_dy": thumb_up_dy,
            "index_up_dy": index_up_dy,
            "palm_center_raw": raw_pts[9],
            "wrist_raw": raw_pts[0],
            "index_tip_raw": raw_pts[8],
        }

    # ── Disjoint Scored Matcher ──────────────────────────────────────────────

    @staticmethod
    def _curl_score(ext_score: float) -> float:
        return 1.0 - ext_score

    def _score_single_hand(self, hf: dict, two_hands_close: bool = False) -> Dict[str, float]:
        """Compute independent [0..1] confidence score for every single-hand sign."""
        sc = hf["scores"]
        t, idx, mid, rng, pnk = sc["thumb"], sc["index"], sc["middle"], sc["ring"], sc["pinky"]
        c_idx, c_mid, c_rng, c_pnk = 1.0 - idx, 1.0 - mid, 1.0 - rng, 1.0 - pnk

        scores: Dict[str, float] = {}

        # 1. YES (Thumbs Up): thumb extended upward + all 4 fingers curled
        up_bonus = float(np.clip((-hf["thumb_up_dy"] - 0.10) / 0.45, 0.0, 1.0))
        if t >= 0.45 and idx < 0.45 and mid < 0.45 and rng < 0.45 and pnk < 0.45 and up_bonus > 0.20:
            yes_score = 0.35 * t + 0.45 * min(c_idx, c_mid, c_rng, c_pnk) + 0.20 * up_bonus
        else:
            yes_score = 0.0
        scores["YES"] = float(np.clip(yes_score, 0.0, 1.0))

        # 2. NO (Index finger pointing up): index extended, middle/ring/pinky curled, not pinched to thumb
        idx_up = float(np.clip((-hf["index_up_dy"] - 0.15) / 0.65, 0.0, 1.0))
        not_pinch = 1.0 if hf["d_thumb_index"] > 0.50 else 0.0
        if idx >= 0.60 and mid < 0.40 and rng < 0.40 and pnk < 0.40 and not_pinch > 0:
            no_penalty = 0.35 if two_hands_close else 0.0
            no_score = max(0.0, 0.45 * idx + 0.35 * min(c_mid, c_rng, c_pnk) + 0.20 * idx_up - no_penalty)
        else:
            no_score = 0.0
        scores["NO"] = float(np.clip(no_score, 0.0, 1.0))

        # 3. PEACE (V sign): index + middle extended & separated, ring + pinky curled
        sep_score = float(np.clip((hf["d_index_middle"] - 0.16) / 0.30, 0.0, 1.0))
        if idx >= 0.60 and mid >= 0.60 and rng < 0.42 and pnk < 0.42:
            peace_score = 0.40 * min(idx, mid) + 0.40 * min(c_rng, c_pnk) + 0.20 * sep_score
        else:
            peace_score = 0.0
        scores["PEACE"] = float(np.clip(peace_score, 0.0, 1.0))

        # 4. WATER (W sign): index + middle + ring extended, pinky curled
        if idx >= 0.58 and mid >= 0.58 and rng >= 0.55 and pnk < 0.45:
            water_score = 0.55 * min(idx, mid, rng) + 0.45 * c_pnk
        else:
            water_score = 0.0
        scores["WATER"] = float(np.clip(water_score, 0.0, 1.0))

        # 5. THANK_YOU (Flat open palm): all 4 fingers extended AND not pinched
        if idx >= 0.60 and mid >= 0.60 and rng >= 0.60 and pnk >= 0.55 and hf["d_thumb_index"] > 0.48:
            # Penalize single-hand THANK_YOU when a nearby fist forms two-hand HELP
            ty_penalty = 0.35 if two_hands_close else 0.0
            ty_score = max(0.0, 0.75 * min(idx, mid, rng, pnk) + 0.25 * max(t, 0.4) - ty_penalty)
        else:
            ty_score = 0.0
        scores["THANK_YOU"] = float(np.clip(ty_score, 0.0, 1.0))

        # 6. FOOD (Fingers pinched to thumb): thumb-index & thumb-middle close, not flat palm/fist
        pinch_idx = float(np.clip((0.58 - hf["d_thumb_index"]) / 0.38, 0.0, 1.0))
        pinch_mid = float(np.clip((0.68 - hf["d_thumb_middle"]) / 0.42, 0.0, 1.0))
        not_flat_palm = not (idx >= 0.72 and mid >= 0.72 and rng >= 0.72 and pnk >= 0.72)
        not_tight_fist = (hf["angles"]["index"] > 95.0 or hf["angles"]["middle"] > 95.0)
        if hf["d_thumb_index"] < 0.52 and hf["d_thumb_middle"] < 0.62 and not_flat_palm and not_tight_fist:
            food_score = 0.50 * pinch_idx + 0.50 * pinch_mid
        else:
            food_score = 0.0
        scores["FOOD"] = float(np.clip(food_score, 0.0, 1.0))

        return scores

    def score_all_signs(self, hand_features: List[dict]) -> Dict[str, float]:
        """
        Score all 8 PSL signs disjointly across 1 or 2 hands.
        Two-handed signs (HELP, PAIN) are evaluated jointly and take natural priority
        over partial single-hand shapes when both hands interact.
        """
        combined: Dict[str, float] = {s.name: 0.0 for s in self.signs}
        if not hand_features:
            return combined

        two_hands_close = False
        if len(hand_features) >= 2:
            h0, h1 = hand_features[0], hand_features[1]
            avg_palm = max(0.5 * (h0["palm_scale"] + h1["palm_scale"]), 1e-3)

            # Normalized inter-hand distances
            tip_dist_norm = self._norm2d(h0["index_tip_raw"] - h1["index_tip_raw"]) / avg_palm
            palm_dist_norm = min(
                self._norm2d(h0["palm_center_raw"] - h1["palm_center_raw"]),
                self._norm2d(h0["wrist_raw"] - h1["palm_center_raw"]),
                self._norm2d(h1["wrist_raw"] - h0["palm_center_raw"]),
            ) / avg_palm
            two_hands_close = palm_dist_norm < 2.2 or tip_dist_norm < 1.2

            # A. PAIN: both index fingers extended, other 3 curled, index tips touching/near
            s0, s1 = h0["scores"], h1["scores"]
            h0_point = s0["index"] >= 0.52 and s0["middle"] < 0.45 and s0["ring"] < 0.45 and s0["pinky"] < 0.45
            h1_point = s1["index"] >= 0.52 and s1["middle"] < 0.45 and s1["ring"] < 0.45 and s1["pinky"] < 0.45
            if h0_point and h1_point and tip_dist_norm < 0.85:
                prox = float(np.clip((0.85 - tip_dist_norm) / 0.65, 0.0, 1.0))
                combined["PAIN"] = float(np.clip(0.55 * prox + 0.45 * min(s0["index"], s1["index"]), 0.0, 1.0))

            # B. HELP: one open flat palm + one closed fist nearby
            def _palm_quality(sc: dict) -> float:
                return min(sc["index"], sc["middle"], sc["ring"], sc["pinky"])

            def _fist_quality(sc: dict) -> float:
                return min(1.0 - sc["index"], 1.0 - sc["middle"], 1.0 - sc["ring"], 1.0 - sc["pinky"])

            q_0palm_1fist = min(_palm_quality(s0), _fist_quality(s1))
            q_1palm_0fist = min(_palm_quality(s1), _fist_quality(s0))
            best_help_shape = max(q_0palm_1fist, q_1palm_0fist)
            if best_help_shape >= 0.52 and palm_dist_norm < 2.3:
                prox = float(np.clip((2.3 - palm_dist_norm) / 1.3, 0.3, 1.0))
                combined["HELP"] = float(np.clip(0.75 * best_help_shape + 0.25 * prox, 0.0, 1.0))

        # Score single-hand signs for every detected hand and keep max confidence per sign
        for hf in hand_features:
            single_scores = self._score_single_hand(hf, two_hands_close=two_hands_close)
            for k, v in single_scores.items():
                if v > combined[k]:
                    combined[k] = v

        # Suppress partial 1-hand matches when a 2-hand sign clearly matches
        if combined["PAIN"] >= 0.65 or combined["HELP"] >= 0.65:
            combined["NO"] = min(combined["NO"], 0.35)
            combined["THANK_YOU"] = min(combined["THANK_YOU"], 0.35)

        return combined

    def process_hand_landmarks(
        self,
        hand_landmarks_list: list,
        handedness_list: Optional[list] = None,
        now: Optional[float] = None,
    ) -> Optional[str]:
        """
        Core geometric PSL classification + temporal majority stabilization + latch/cooldown.
        Separated from MediaPipe image inference so unit tests can test all 8 signs cleanly.
        """
        t = time.monotonic() if now is None else float(now)

        if not hand_landmarks_list:
            self._no_hand_frames += 1
            self._vote_window.append(None)
            if self._no_hand_frames >= 2:
                self._latched_sign = None
            cd_rem = max(0.0, self._cooldown - (t - self._last_recognized_time)) if self._last_recognized_time else 0.0
            self.last_debug_info = {
                **self._empty_debug_info(),
                "cooldown_remaining": cd_rem,
                "latched_sign": self._latched_sign,
            }
            return None

        self._no_hand_frames = 0

        hand_features: List[dict] = []
        handedness_labels: List[str] = []
        for idx, lm_list in enumerate(hand_landmarks_list):
            raw_label = "Unknown"
            if handedness_list and idx < len(handedness_list) and handedness_list[idx]:
                cat = handedness_list[idx][0]
                raw_label = cat.category_name if hasattr(cat, "category_name") else str(cat)
            hf = self.extract_hand_features(lm_list, raw_label)
            hand_features.append(hf)
            handedness_labels.append(hf["handedness"])

        all_scores = self.score_all_signs(hand_features)
        ranked = sorted(all_scores.items(), key=lambda kv: kv[1], reverse=True)
        top1_name, top1_score = ranked[0]
        top2_score = ranked[1][1] if len(ranked) > 1 else 0.0

        # Require score above threshold AND clear margin over runner-up
        candidate: Optional[str] = None
        if top1_score >= self.confidence_threshold and (
            (top1_score - top2_score) >= PSL_MIN_MARGIN or top1_score >= 0.85
        ):
            candidate = top1_name

        # Clear latch when user switches away from the previously spoken sign
        if self._latched_sign is not None and candidate != self._latched_sign:
            if candidate is None or all_scores.get(self._latched_sign, 0.0) < 0.45:
                self._latched_sign = None

        self._vote_window.append(candidate)

        # Sliding-window majority vote over last N frames
        non_null_votes = [v for v in self._vote_window if v is not None]
        winning_sign: Optional[str] = None
        vote_count = 0
        if non_null_votes:
            top_vote, count = Counter(non_null_votes).most_common(1)[0]
            vote_count = count
            if count >= PSL_MIN_VOTE_FRAMES:
                winning_sign = top_vote

        cd_rem = max(0.0, self._cooldown - (t - self._last_recognized_time)) if self._last_recognized_time else 0.0

        spoken_text: Optional[str] = None
        if winning_sign is not None and cd_rem <= 0.0 and winning_sign != self._latched_sign:
            sign_obj = self._sign_by_name[winning_sign]
            self._last_recognized = sign_obj.text
            self._last_recognized_time = t
            self._latched_sign = winning_sign
            self._vote_window.clear()
            spoken_text = sign_obj.text
            print(f"[PSL] Recognized: {sign_obj.name} ({all_scores[winning_sign]:.2f}) -> '{spoken_text}'")

        self.last_debug_info = {
            "hand_count": len(hand_features),
            "handedness": handedness_labels,
            "hands": [
                {
                    "hand": hf["handedness"],
                    "states": hf["states"],
                    "angles": hf["angles"],
                }
                for hf in hand_features
            ],
            "top_candidates": ranked[:3],
            "winning_sign": winning_sign or candidate,
            "vote_count": vote_count,
            "vote_required": PSL_MIN_VOTE_FRAMES,
            "cooldown_remaining": cd_rem,
            "latched_sign": self._latched_sign,
        }
        return spoken_text

    def recognize(self, frame, frame_rgb=None, now: Optional[float] = None) -> Optional[str]:
        """Run MediaPipe HandLandmarker (VIDEO mode) and classify all 8 PSL signs."""
        if not self.available or self._landmarker is None:
            return None

        src_rgb = frame_rgb if frame_rgb is not None else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = src_rgb.shape[:2]
        if w > 640:
            scale = 640.0 / w
            proc = cv2.resize(src_rgb, (640, int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            proc = src_rgb

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=proc)

        try:
            self._latest_result = self._landmarker.detect_for_video(
                mp_img, self._next_timestamp_ms()
            )
        except Exception as exc:
            logger.warning(f"HandLandmarker detect_for_video error: {exc}")
            self._latest_result = None
            return self.process_hand_landmarks([], None, now=now)

        if self._latest_result is None or not self._latest_result.hand_landmarks:
            return self.process_hand_landmarks([], None, now=now)

        return self.process_hand_landmarks(
            self._latest_result.hand_landmarks,
            self._latest_result.handedness,
            now=now,
        )

    def draw_landmarks(self, frame, result=None) -> np.ndarray:
        """Render both hand skeletons with mirrored handedness labels."""
        if result is None:
            result = self._latest_result

        if not result or not result.hand_landmarks:
            return frame

        h, w = frame.shape[:2]

        for hand_idx, hand_landmarks in enumerate(result.hand_landmarks):
            bone_color = (0, 220, 255) if hand_idx == 0 else (0, 255, 140)
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

            for p1_idx, p2_idx in self.HAND_CONNECTIONS:
                if p1_idx < len(pts) and p2_idx < len(pts):
                    cv2.line(frame, pts[p1_idx], pts[p2_idx], bone_color, 2, cv2.LINE_AA)

            for i, (px, py) in enumerate(pts):
                if i in (4, 8, 12, 16, 20):
                    cv2.circle(frame, (px, py), 6, (0, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (px, py), 7, (20, 20, 20), 1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, (px, py), 4, (0, 200, 255), -1, cv2.LINE_AA)

            if pts:
                wrist_x, wrist_y = pts[0]
                label = f"HAND {hand_idx + 1}"
                if result.handedness and hand_idx < len(result.handedness):
                    raw_h = result.handedness[hand_idx][0].category_name
                    if self.mirrored_input and raw_h in ("Left", "Right"):
                        raw_h = "Right" if raw_h == "Left" else "Left"
                    label = f"{raw_h.upper()} HAND"
                cv2.rectangle(frame, (wrist_x - 36, max(10, wrist_y + 12)),
                              (wrist_x + 64, max(36, wrist_y + 38)), (20, 22, 28), -1)
                cv2.putText(frame, label, (wrist_x - 30, max(28, wrist_y + 30)),
                            cv2.FONT_HERSHEY_DUPLEX, 0.40, bone_color, 1, cv2.LINE_AA)

        return frame

    def get_available_signs(self) -> List[str]:
        return [s.name for s in self.signs]

    def shutdown(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception as exc:
                logger.warning(f"Error closing HandLandmarker: {exc}")
            self._landmarker = None
        logger.info("PSL Recognizer shut down.")


def create_psl_recognizer(confidence_threshold: float = PSL_MIN_SCORE) -> PSLRecognizer:
    return PSLRecognizer(confidence_threshold=confidence_threshold)


if __name__ == "__main__":
    recognizer = create_psl_recognizer()
    print("Available signs:", recognizer.get_available_signs())
    recognizer.shutdown()
