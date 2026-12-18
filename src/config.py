"""Configuration constants for Silent Eyes."""

# Preset phrases presented to the user
PHRASES = [
    "I am thirsty, please give me water.",
    "I am hungry, please give me food.",
    "I need help, please come here.",
    "Yes, that is correct.",
    "No, that is not correct."
]

# Legacy constants preserved for compatibility
EAR_THRESHOLD = 0.20
BLINK_HOLD_SECONDS = 0.50

# Blink state machine & calibration constants (all state kept in RAM only)
BLINK_CALIBRATION_SECONDS = 1.2
BLINK_EAR_SMOOTH_WINDOW = 3
BLINK_CLOSE_RATIO = 0.72           # close_threshold = open_baseline * 0.72
BLINK_OPEN_RATIO = 0.84            # open_threshold  = open_baseline * 0.84 (hysteresis)
BLINK_MIN_NATURAL_S = 0.06         # < 60ms is noise
BLINK_MAX_NATURAL_S = 0.35         # 60ms-350ms natural quick blink (ignored for navigation)
BLINK_INTENTIONAL_MIN_S = 0.48     # 0.48s-1.15s hold + reopen -> advance to next phrase
BLINK_LONG_SPEAK_S = 1.20          # >= 1.20s hold -> speak current phrase once
BLINK_COOLDOWN_S = 0.20            # short anti-bounce cooldown after eyes reopen

# PSL recognition constants (all state kept in RAM only)
PSL_DETECTION_CONFIDENCE = 0.55
PSL_PRESENCE_CONFIDENCE = 0.55
PSL_TRACKING_CONFIDENCE = 0.55
PSL_SMOOTH_WINDOW_FRAMES = 6       # sliding window length for majority vote
PSL_MIN_VOTE_FRAMES = 4            # minimum matching frames in window (~0.35-0.45s)
PSL_MIN_SCORE = 0.60               # minimum disjoint matcher confidence
PSL_MIN_MARGIN = 0.08              # minimum gap over runner-up unless high confidence
PSL_COOLDOWN_S = 1.30              # cooldown between spoken PSL phrases
