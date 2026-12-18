"""
Simple Local Emergency Alert - Pure stdlib, in-memory high-urgency alarm.
Generates alternating two-tone 3-beep WAV bursts in RAM (no disk files) and
plays non-blocking on a single daemon thread via winsound.PlaySound(SND_MEMORY)
with rapid high-frequency winsound.Beep fallback.
"""

from array import array
import io
import math
import os
import sys
import threading
import time
import wave

from src.logger import get_logger

logger = get_logger("emergency")

# ── Tunable Emergency Alarm Constants ─────────────────────────────────────────
ALARM_FREQ_LOW = 1450        # Hz: sharp resonant low-band frequency for laptop speakers
ALARM_FREQ_HIGH = 2150       # Hz: piercing high-band frequency for urgency
ALARM_PULSE_MS = 130         # ms: duration of each rapid beep pulse (120-150ms)
ALARM_GAP_MS = 35            # ms: short silence between pulses inside a 3-beep burst
ALARM_GROUP_PAUSE_MS = 175   # ms: brief pause between 3-beep bursts
ALARM_DURATION_SEC = 4.8     # seconds: total target alarm duration
ALARM_VOLUME = 0.88          # normalized peak amplitude (0.0 - 1.0)
ALARM_SAMPLE_RATE = 44100    # Hz: standard CD-quality PCM rate
ALARM_FADE_MS = 4            # ms: short fade-in/out per pulse to avoid clicks


def _synthesize_pulse_pcm(
    freq_hz: float,
    duration_ms: int,
    volume: float,
    sample_rate: int = ALARM_SAMPLE_RATE,
    fade_ms: int = ALARM_FADE_MS,
) -> bytes:
    """Build one harmonic-enriched soft-clipped PCM pulse in memory."""
    num_samples = max(1, int(sample_rate * duration_ms / 1000.0))
    fade_samples = max(1, min(num_samples // 3, int(sample_rate * fade_ms / 1000.0)))
    max_amp = 32767.0 * max(0.0, min(1.0, volume))
    norm_tanh = math.tanh(1.45)

    samples = array("h")
    two_pi_f = 2.0 * math.pi * freq_hz

    for i in range(num_samples):
        t = i / sample_rate
        # Blend fundamental with 2nd and 3rd harmonics for loud clarity on small speakers
        raw = (
            0.70 * math.sin(two_pi_f * t)
            + 0.22 * math.sin(2.0 * two_pi_f * t)
            + 0.12 * math.sin(3.0 * two_pi_f * t)
        )
        shaped = math.tanh(1.45 * raw) / norm_tanh

        if i < fade_samples:
            env = i / fade_samples
        elif i >= num_samples - fade_samples:
            env = (num_samples - 1 - i) / fade_samples
        else:
            env = 1.0

        val = int(max(-32767, min(32767, shaped * env * max_amp)))
        samples.append(val)

    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def _pcm_to_wav_bytes(pcm_data: bytes, sample_rate: int = ALARM_SAMPLE_RATE) -> bytes:
    """Wrap raw 16-bit mono PCM bytes into an in-memory RIFF/WAV buffer."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


def _build_alarm_burst_wavs() -> tuple[bytes, bytes]:
    """
    Generate alternating 3-beep hi-lo urgent WAV bursts strictly in RAM.
    Short bursts allow clean immediate interruption on shutdown/reset.
    """
    low_pcm = _synthesize_pulse_pcm(ALARM_FREQ_LOW, ALARM_PULSE_MS, ALARM_VOLUME)
    high_pcm = _synthesize_pulse_pcm(ALARM_FREQ_HIGH, ALARM_PULSE_MS, ALARM_VOLUME)
    gap_bytes = b"\x00\x00" * max(1, int(ALARM_SAMPLE_RATE * ALARM_GAP_MS / 1000.0))

    burst_a = _pcm_to_wav_bytes(low_pcm + gap_bytes + high_pcm + gap_bytes + low_pcm)
    burst_b = _pcm_to_wav_bytes(high_pcm + gap_bytes + low_pcm + gap_bytes + high_pcm)
    return burst_a, burst_b


class SimpleEmergencyAlert:
    """Local-only emergency alert with sharp in-memory urgent alarm."""

    def __init__(
        self,
        cooldown_seconds: int = 20,
        on_triggered=None,
        on_cooldown_change=None,
    ):
        self.cooldown_seconds = int(cooldown_seconds)
        self.on_triggered = on_triggered
        self.on_cooldown_change = on_cooldown_change

        self.enabled = True
        self._last_alert_time = -float(self.cooldown_seconds)
        self._cooldown_remaining = 0
        self._cooldown_timer = None
        self._lock = threading.Lock()
        self._alarm_lock = threading.Lock()
        self._alarm_stop_event = threading.Event()
        self._shutdown_event = threading.Event()
        self._alarm_thread = None

        # Pre-compute alternating WAV bursts once in RAM at startup (zero disk I/O)
        self._burst_wav_a, self._burst_wav_b = _build_alarm_burst_wavs()

        # Blink tracking for triple-blink
        self.blink_times = []
        self.blink_window = 2.0  # seconds
        self.required_blinks = 3

        # Long press tracking for 'F' key
        self.f_key_down_time = None
        self.long_press_threshold = 3.0  # seconds

        logger.info("SimpleEmergencyAlert initialized (in-memory urgent WAV alarm)")

    # ============================================
    # TRIGGER METHODS
    # ============================================

    def trigger_key_emergency(self) -> bool:
        """Trigger via emergency key (9)."""
        return self._trigger("key_emergency")

    def trigger_long_press(self, key_down: bool) -> bool:
        """Handle long press of speak key (f)."""
        now = time.monotonic()
        if key_down:
            with self._lock:
                self.f_key_down_time = now
            return False

        should_trigger = False
        with self._lock:
            if self.f_key_down_time is not None:
                duration = now - self.f_key_down_time
                self.f_key_down_time = None
                should_trigger = duration >= self.long_press_threshold
        return self._trigger("long_press") if should_trigger else False

    def trigger_blink(self) -> bool:
        """Record a blink and check for triple-blink pattern."""
        now = time.monotonic()
        with self._lock:
            cutoff = now - self.blink_window
            self.blink_times = [t for t in self.blink_times if t > cutoff]
            self.blink_times.append(now)

            triggered = len(self.blink_times) >= self.required_blinks
            if triggered:
                self.blink_times.clear()
        return self._trigger("triple_blink") if triggered else False

    def get_blink_count(self) -> int:
        """Get current blink count in window."""
        now = time.monotonic()
        cutoff = now - self.blink_window
        with self._lock:
            return len([t for t in self.blink_times if t > cutoff])

    def get_long_press_duration(self) -> float:
        """Get current long press duration."""
        now = time.monotonic()
        with self._lock:
            if self.f_key_down_time is None:
                return 0.0
            return now - self.f_key_down_time

    def _trigger(self, trigger_type: str) -> bool:
        """Core trigger logic with 20-second cooldown check."""
        now = time.monotonic()
        with self._lock:
            if not self.enabled:
                logger.info("Emergency alerts disabled")
                return False

            elapsed = now - self._last_alert_time
            if elapsed < self.cooldown_seconds:
                remaining = int(self.cooldown_seconds - elapsed)
                logger.info(f"Cooldown active: {remaining}s remaining")
                return False

            self._last_alert_time = now
            self._cooldown_remaining = self.cooldown_seconds

        logger.warning(f"EMERGENCY TRIGGERED: {trigger_type}")

        if self.on_triggered:
            try:
                self.on_triggered(trigger_type)
            except Exception as e:
                logger.error(f"on_triggered callback error: {e}")

        # Play urgent alarm in dedicated daemon thread (never blocks UI/camera)
        self._start_alarm_playback()
        self._start_cooldown()
        return True

    def _start_alarm_playback(self) -> None:
        """Prevent overlapping alarms and start background playback."""
        self.stop_alarm()
        self._alarm_stop_event.clear()
        self._alarm_thread = threading.Thread(
            target=self._play_emergency_beep,
            name="SilentEyes-EmergencyAlarm",
            daemon=True,
        )
        self._alarm_thread.start()

    def stop_alarm(self) -> None:
        """Immediately stop any ongoing alarm playback."""
        self._alarm_stop_event.set()
        if os.name == "nt":
            try:
                import winsound
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception as exc:
                logger.debug(f"PlaySound purge note: {exc}")
        if self._alarm_thread is not None and self._alarm_thread.is_alive():
            if threading.current_thread() is not self._alarm_thread:
                self._alarm_thread.join(timeout=0.6)

    def _play_emergency_beep(self):
        """
        Play alternating 3-beep hi-lo urgent WAV bursts from memory on Windows,
        with clean fallback to rapid high-frequency winsound.Beep pulses.
        """
        with self._alarm_lock:
            deadline = time.monotonic() + ALARM_DURATION_SEC
            if os.name == "nt":
                import winsound
                use_playsound = True
                toggle = False

                while time.monotonic() < deadline and not self._alarm_stop_event.is_set():
                    if use_playsound:
                        try:
                            wav_bytes = self._burst_wav_b if toggle else self._burst_wav_a
                            # PlaySound(SND_MEMORY) is synchronous on this worker thread
                            winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
                            toggle = not toggle
                            if self._alarm_stop_event.wait(ALARM_GROUP_PAUSE_MS / 1000.0):
                                return
                            continue
                        except Exception as exc:
                            logger.warning(f"PlaySound failed, switching to Beep fallback: {exc}")
                            use_playsound = False

                    # Rapid high-frequency Beep fallback
                    try:
                        seq = (
                            (ALARM_FREQ_HIGH, ALARM_FREQ_LOW, ALARM_FREQ_HIGH)
                            if toggle
                            else (ALARM_FREQ_LOW, ALARM_FREQ_HIGH, ALARM_FREQ_LOW)
                        )
                        for freq in seq:
                            if self._alarm_stop_event.is_set():
                                return
                            winsound.Beep(freq, ALARM_PULSE_MS)
                            if self._alarm_stop_event.wait(ALARM_GAP_MS / 1000.0):
                                return
                        toggle = not toggle
                        if self._alarm_stop_event.wait(ALARM_GROUP_PAUSE_MS / 1000.0):
                            return
                    except Exception as exc:
                        logger.error(f"Emergency beep failed: {exc}")
                        return
                logger.info("Local emergency alarm finished")
            else:
                while time.monotonic() < deadline and not self._alarm_stop_event.is_set():
                    sys.stdout.write("\a")
                    sys.stdout.flush()
                    if self._alarm_stop_event.wait(0.1):
                        return

    # ============================================
    # COOLDOWN
    # ============================================

    def _start_cooldown(self):
        if self.on_cooldown_change:
            try:
                self.on_cooldown_change(self.get_cooldown_remaining())
            except Exception as exc:
                logger.debug(f"on_cooldown_change error: {exc}")

        def countdown():
            while not self._shutdown_event.is_set():
                if self._shutdown_event.wait(1.0):
                    break
                with self._lock:
                    if self._cooldown_remaining <= 0:
                        break
                    self._cooldown_remaining -= 1
                    rem = self._cooldown_remaining
                if self.on_cooldown_change:
                    try:
                        self.on_cooldown_change(rem)
                    except Exception as exc:
                        logger.debug(f"on_cooldown_change error: {exc}")
                if rem <= 0:
                    break

        self._cooldown_timer = threading.Thread(
            target=countdown, name="SilentEyes-CooldownTimer", daemon=True
        )
        self._cooldown_timer.start()

    def get_cooldown_remaining(self) -> int:
        with self._lock:
            return max(0, self._cooldown_remaining)

    def is_in_cooldown(self) -> bool:
        with self._lock:
            return self._cooldown_remaining > 0

    # ============================================
    # CONTROL
    # ============================================

    def set_enabled(self, enabled: bool):
        with self._lock:
            self.enabled = enabled

    def get_status(self) -> dict:
        now = time.monotonic()
        with self._lock:
            cutoff = now - self.blink_window
            blink_count = len([t for t in self.blink_times if t > cutoff])
            long_dur = (now - self.f_key_down_time) if self.f_key_down_time is not None else 0.0
            return {
                "enabled": self.enabled,
                "in_cooldown": self._cooldown_remaining > 0,
                "cooldown_remaining": max(0, self._cooldown_remaining),
                "blink_count": blink_count,
                "long_press_duration": long_dur,
            }

    def shutdown(self):
        self._shutdown_event.set()
        self.stop_alarm()
        if self._cooldown_timer and self._cooldown_timer.is_alive():
            self._cooldown_timer.join(timeout=0.5)
        logger.info("SimpleEmergencyAlert shut down cleanly.")


def create_simple_alert(config_path: str = None, **callbacks) -> SimpleEmergencyAlert:
    """Factory function."""
    return SimpleEmergencyAlert(**callbacks)


if __name__ == "__main__":
    alert = create_simple_alert(
        on_triggered=lambda t: print(f"Triggered: {t}"),
        on_cooldown_change=lambda r: print(f"Cooldown: {r}s"),
    )

    print("Testing urgent emergency alarm (2s preview)...")
    alert.trigger_key_emergency()
    time.sleep(2.0)
    print("Stopping alarm cleanly...")
    alert.shutdown()
    print("Done")
