# Silent Eyes (Neuro-Silent AAC)

## About
**Silent Eyes** is a 100% offline Windows assistive Augmentative and Alternative Communication (AAC) desktop application built for non-verbal users. Designed around speed, reliability, and privacy, it enables hands-free and low-effort communication through calibrated eye blinks, Pakistani Sign Language (PSL) hand gestures, or keyboard shortcuts—paired with non-blocking Windows SAPI5 voice output and an in-memory urgent emergency alert system.

---

## Key Features

- **Three Seamless Input Modes (`[M]` to switch)**
  - **Blink Mode:** Edge-triggered finite-state machine (`OPEN → CLOSING → TRIGGERED → WAIT_FOR_OPEN → COOLDOWN`) with 1.2s automatic open-eye baseline calibration (`[C]` to recalibrate), hysteresis thresholds, 3-frame EAR smoothing, and a 0.25s face-loss grace window.
    - Intentional blink (`~0.48s – 1.19s`): Advance to the next phrase
    - Long blink (`≥ 1.20s`) or **`Enter`**: Speak the active phrase
  - **PSL Mode:** Real-time 1-hand and 2-hand Pakistani Sign Language recognition using MediaPipe `HandLandmarker` (`VIDEO` mode), palm-normalized joint-angle geometry, 6-frame majority-vote stabilization, and latch/cooldown protection.
  - **Keyboard Mode:** Instant direct control (`1–5` select, `↑`/`↓` navigate, `Enter` speak).
- **5 Core AAC Phrases**
  1. **WATER** — *"I am thirsty, please give me water."*
  2. **FOOD** — *"I am hungry, please give me food."*
  3. **ASSISTANCE** — *"I need help, please come here."*
  4. **YES** — *"Yes, that is correct."*
  5. **NO** — *"No, that is not correct."*
- **8 Supported PSL Signs**
  - `Yes` (Thumbs Up, 1 Hand)
  - `No` (Index Finger Pointing Up, 1 Hand)
  - `I need water` (3 Fingers Extended / W Sign, 1 Hand)
  - `I need food` (Pinch Fingers to Thumb, 1 Hand)
  - `I need help` (Fist Resting on Flat Palm, 2 Hands)
  - `I have pain` (Point Both Index Tips Together, 2 Hands)
  - `Thank you` (Open Flat Palm to Camera, 1 Hand)
  - `Yes, I agree` (Two Fingers V / Peace Sign, 1 Hand)
- **Emergency Alert System (20-second cooldown)**
  - Trigger via **`9`**, holding **`F`** for **3 seconds**, or **triple quick blink** within 2 seconds.
  - Synthesizes alternating high-frequency (`1450 Hz` / `2150 Hz`) 3-beep WAV bursts strictly in RAM and plays them asynchronously via `winsound.PlaySound(..., SND_MEMORY)` with `winsound.Beep` fallback.
- **High-FPS Multi-Threaded Architecture**
  - Dedicated background threads for camera capture (`ThreadedCamera`), MediaPipe inference (`DetectionWorker` with latest-only frame slot), Windows SAPI5 TTS (`TTS`), and emergency alarm/cooldown.
  - State-cached 1280×720 dark dashboard (`DashboardRenderer`) with toggleable live debug overlay (`[D]`) and rotating file logging (`logs/silent_eyes.log`).
- **100% Offline & Privacy-First**
  - Zero internet calls, zero cloud APIs, and zero persistent user data on disk.

---

## Project Structure

```text
neuro-silent-project/
├── run.bat                         # Double-click Windows launcher
├── requirements.txt                # Pinned Python dependencies
├── README.md
├── src/
│   ├── app.py                      # Entry point, ThreadedCamera, DetectionWorker, main UI loop
│   ├── config.py                   # Phrases, blink FSM/calibration & PSL thresholds
│   ├── logger.py                   # Rotating file + console logger (logs/silent_eyes.log)
│   ├── ui_renderer.py              # 1280×720 cached dashboard & overlay renderer
│   ├── blink_detector/
│   │   ├── blink_detector.py       # MediaPipe FaceLandmarker + EAR calibration & FSM
│   │   └── face_landmarker.task    # Offline MediaPipe face model
│   ├── psl_recognizer/
│   │   ├── psl_recognizer.py       # MediaPipe HandLandmarker + 8-sign geometric classifier
│   │   └── hand_landmarker.task    # Offline MediaPipe hand model
│   ├── input_methods/
│   │   ├── base.py                 # InputMethod abstract base class
│   │   ├── blink_input.py          # Blink mode adapter
│   │   └── psl_input.py            # PSL mode adapter
│   ├── speech/
│   │   └── tts.py                  # Non-blocking SAPI5 TTS worker (pyttsx3 + COM init)
│   └── emergency/
│       └── simple_alert.py         # In-memory WAV emergency alarm + 20s cooldown
└── tests/
    └── test_silent_eyes.py         # Unit tests for Blink FSM, Emergency cooldown, TTS & UI
```

---

## Setup & Installation (Windows 10 / 11)

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/xabit00/silent-eyes.git
   cd silent-eyes
   ```
2. **Create a Python 3.13 virtual environment & install dependencies:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **Launch the application:**
   - Double-click **`run.bat`**, or run from PowerShell:
     ```powershell
     .\venv\Scripts\python.exe -m src.app
     ```
   - Choose your starting mode (`blink`, `keyboard`, or `psl`) and camera source (`1` for integrated webcam, `2` for IP/DroidCam phone stream).

---

## Controls Reference

| Key | Action |
|---|---|
| **`M`** | Cycle modes (`Keyboard` → `Blink` → `PSL`) |
| **`C`** | Recalibrate open-eye EAR baseline (in Blink mode) |
| **`D`** | Toggle live debug overlay (EAR/FSM or PSL hand/angle scores) |
| **`1` – `5`** | Select phrase directly |
| **`↑` / `↓`** | Move selection up / down |
| **`Enter`** | Speak selected phrase |
| **`9`** or hold **`F`** (3s) | Trigger Emergency Alert (20s cooldown) |
| **`Q`** or window **`X`** | Exit cleanly (releases camera, workers & audio) |

---

## Running Tests

```powershell
.\venv\Scripts\python.exe -m unittest tests\test_silent_eyes.py -v
```

---

## Troubleshooting

- **Application logs:** Check `logs/silent_eyes.log` for timestamped diagnostics across all worker threads.
- **Camera disconnected or busy:** The dashboard remains open, displays a reconnect banner, and keeps retrying in the background. Press **`M`** anytime to use Keyboard mode.
- **No spoken audio:** Confirm Windows SAPI5 voices and your default audio playback device are enabled in Windows Sound Settings.
- **Blink detection too sensitive or hard to trigger:** Press **`C`** in Blink mode and look naturally at the camera for 1.2 seconds to recalibrate your open-eye EAR baseline.
