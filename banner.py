"""
banner.py
---------
A Claude-Code-style two-panel boxed terminal splash screen for the
Epilepsy CDSS (Clinical Decision Support System) — featuring an animated
neurological mascot ("NeuroBot" with pulsing EEG spike-wave rhythms),
gradient branding, live multi-modal activity logs, animated calibration
progress bar, and celebration fireworks on pipeline completion.

Looks roughly like:

    ╭─── Epilepsy CDSS v2.4 ────────────────────────────────────────╮
    │                        │ Clinical Pipeline Status             │
    │     Epilepsy CDSS      │ SeizeIT2 ds005873 · 44-D Biosignals  │
    │                        │ ──────────────────────────────────   │
    │        · ∿ ∿ ·         │ Live Clinical Activity               │
    │       ( ◕ ‿ ◕ )        │ ⠹ Calibrating GradientBoosting... [3s]│
    │       ╭─[EEG]─╮        │   ✓ Ingested SeizeIT2 run-01   (1s)  │
    │       │ ∿∿/\∿ │        │   ✓ 44 DWT features extracted  (2s)  │
    │       ╰───────╯        │ [██████████░░░░░░░░░░] working...    │
    │  qEEG Clinical Engine  │  Elapsed 6s                          │
    │  SeizeIT2 ds005873     │                                      │
    ╰────────────────────────────────────────────────────────────────╯

Usage
-----
    from banner import Loader

    loader = Loader()
    loader.start()
    try:
        ... EEG processing / model training code ...
        loader.set_message("Extracting 44-D DWT Wavelet features")
    finally:
        loader.stop("Assessment complete! Report validated.")

Or as a context manager:

    with Loader(message="Analyzing multi-channel EEG") as loader:
        ... code here ...
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import threading
import time

# Reconfigure stdout/stderr to UTF-8 on Windows so Unicode characters render without charmap error
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Enable ANSI Virtual Terminal Processing on Windows consoles (PowerShell & CMD)
if sys.platform == "win32":
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004 | 0x0001)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass
    try:
        os.system("")
    except Exception:
        pass

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _safe_write(text: str) -> None:
    """Safe console write with graceful UTF-8 fallback."""
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except (UnicodeEncodeError, UnicodeError):
        try:
            sys.stdout.buffer.write(text.encode("utf-8", errors="replace"))
            sys.stdout.buffer.flush()
        except Exception:
            pass
    except Exception:
        pass


def _vlen(s: str) -> int:
    return len(_ANSI_RE.sub("", s))


def _vcenter(s: str, width: int) -> str:
    pad = max(width - _vlen(s), 0)
    left = pad // 2
    return " " * left + s + " " * (pad - left)


def _vljust(s: str, width: int) -> str:
    pad = max(width - _vlen(s), 0)
    return s + " " * pad


# ---------------------------------------------------------------------------
# ANSI theme
# ---------------------------------------------------------------------------

class _C:
    RESET = "\x1b[0m"
    BOLD = "\x1b[1m"
    DIM = "\x1b[2m"
    ITALIC = "\x1b[3m"
    BRIGHT = "\x1b[38;5;46m"
    BORDER = "\x1b[38;5;240m"
    WHITE = "\x1b[97m"
    GRAY = "\x1b[38;5;248m"
    CYAN = "\x1b[38;5;51m"
    GREEN = "\x1b[38;5;46m"
    GOLD = "\x1b[38;5;220m"
    PINK = "\x1b[38;5;213m"
    TEAL = "\x1b[38;5;38m"
    CORAL = "\x1b[38;5;203m"
    HIDE = "\x1b[?25l"
    SHOW = "\x1b[?25h"
    UP = "\x1b[1A"
    CLEAR_LINE = "\x1b[2K"


def is_ansi_supported() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if sys.platform == "win32":
        return True
    return sys.stdout.isatty() or ("TERM" in os.environ and os.environ["TERM"] != "dumb")


_ANSI = is_ansi_supported()


def _c(code: str) -> str:
    return code if _ANSI else ""


def _fg(n: int) -> str:
    return _c(f"\x1b[38;5;{n}m")


# Cyber-teal to clinical-cyan gradient
_GRADIENT = [51, 50, 49, 48, 47, 46, 47, 48, 49, 50]
_CONFETTI = ["✦", "✧", "·", "✺", "❋", "✳"]
_SPIN = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

# ---------------------------------------------------------------------------
# NeuroBot / EEG Brainwave Mascot frames
# ---------------------------------------------------------------------------

_MASCOT_FRAMES = [
    # 0: Rhythm Baseline
    ["   · ∿ ∿ ·   ", "  ( ◕ ‿ ◕ )  ", "  ╭─[EEG]─╮  ", "  │ ∿∿∿∿∿ │  ", "  ╰───────╯  "],
    # 1: Pre-ictal Sharp Wave
    ["  ✦ · ∿ ∿ ·  ", "  ( ◕ ‿ ◕ )  ", "  ╭─[EEG]─╮  ", "  │ ∿∿/\\∿ │  ", "  ╰───────╯  "],
    # 2: Ictal Discharge Pulse
    ["   · ∿ ∿ · ✦ ", "  ( ◕ o ◕ )  ", "  ╭─[EEG]─╮  ", "  │ /\\/\\/\\│  ", "  ╰───────╯  "],
    # 3: Signal Filter / Blink
    ["   · ∿ ∿ ·   ", "  ( ⎯ ‿ ⎯ )  ", "  ╭─[EEG]─╮  ", "  │ ∿∿∿∿∿ │  ", "  ╰───────╯  "],
    # 4: Post-ictal Calming
    ["   ✦ · ∿ · ✦ ", "  ( ◕ ‿ ◕ )  ", "  ╭─[EEG]─╮  ", "  │ ∿∿∿\\_ │  ", "  ╰───────╯  "],
]

_MASCOT_DONE = [
    "  ✧ · ∿ · ✧  ",
    "  ( ◕ ‿ ◕ )✔ ",
    "  ╭─[CDSS]╮  ",
    "  │ 100% OK │ ",
    "  ╰───────╯  ",
]

_MASCOT_CELEBRATE = [
    ["✧ · ∿ · ✧", "\\( ◕ ‿ ◕ )/", " ╭─[VALID]╮ ", " │ ★★★★★ │ ", " ╰───────╯ "],
    ["✦ · ∿ · ✦", "/( ◕ ‿ ◕ )\\", " ╭─[VALID]╮ ", " │ ★★★★★ │ ", " ╰───────╯ "],
]

_PROGRESS_W = 24


class Loader:
    """Boxed splash screen with animated EEG NeuroBot, gradient title,
    live clinical logs and calibrated progress bar."""

    def __init__(self, brand: str = "Epilepsy CDSS", version: str = "v2.4",
                 message: str = "Initializing CDSS Clinical Engine", interval: float = 0.09,
                 host: str = "127.0.0.1", port: int = 5000,
                 model_name: str = "GradientBoosting (Calibrated 19.3%)"):
        self.brand = brand
        self.version = version
        self.message = message
        self.interval = interval
        self.host = host
        self.port = port
        self.model_name = model_name
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame = 0
        self._printed_lines = 0
        self._start_time = 0.0
        self._msg_start = 0.0
        self._lock = threading.Lock()
        self._history: list[tuple[str, int]] = []
        self._stats = ""
        self._last_logged_message = None

    # -- public API -------------------------------------------------------

    def set_message(self, message: str) -> None:
        with self._lock:
            now = time.time()
            if self.message and self.message != message:
                self._history.append((self.message, int(now - self._msg_start)))
                self._history = self._history[-4:]
            self.message = message
            self._msg_start = now
        if not _ANSI:
            self._log_fallback(message)

    def set_stats(self, stats: str) -> None:
        """Persistent summary line (e.g. 6,298 windows · GradientBoosting calibrated)."""
        with self._lock:
            self._stats = stats
        if not _ANSI:
            elapsed = int(time.time() - self._start_time) if self._start_time else 0
            print(f"[{self.brand}] {stats} [{elapsed}s]", flush=True)

    def start(self) -> None:
        if self._thread:
            return
        self._start_time = time.time()
        self._msg_start = self._start_time
        if _ANSI:
            _safe_write(_c(_C.HIDE))
        else:
            self._log_fallback(self.message)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self, final_message: str = "Assessment complete! Report validated.") -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
            self._thread = None

        if _ANSI:
            for i in range(8):
                self._render(done=False, celebrate=True, final_message=final_message)
                self._frame += 1
                time.sleep(0.05)
            self._render(done=True, final_message=final_message)
            _safe_write("\n" + _c(_C.SHOW))
        else:
            elapsed = int(time.time() - self._start_time)
            try:
                print(f"[{self.brand}] [OK] {final_message} (total {elapsed}s)")
            except Exception:
                print(f"[{self.brand}] {final_message}")
        sys.stdout.flush()

    def __enter__(self) -> "Loader":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.stop(f"Stopped: {exc}" if exc_type else "Assessment complete! Report validated.")
        return False

    # -- fallback (non-tty) logging ---------------------------------------

    def _log_fallback(self, message: str) -> None:
        if message == self._last_logged_message:
            return
        self._last_logged_message = message
        elapsed = int(time.time() - self._start_time) if self._start_time else 0
        print(f"[{self.brand}] {message}... [{elapsed}s]", flush=True)

    # -- layout -------------------------------------------------------------

    def _dims(self):
        try:
            cols, _ = shutil.get_terminal_size(fallback=(100, 30))
        except Exception:
            cols = 100
        cols = max(cols, 40)
        box_w = min(cols - 1, 106)
        box_w = max(box_w, 40)
        avail = box_w - 4
        lw = int(avail * 0.36)
        rw = avail - lw
        return box_w, lw, rw

    def _row(self, left: str, right: str, lw: int, rw: int, center_left=True) -> str:
        left_part = _vcenter(left, lw) if center_left else _vljust(left, lw)
        right_part = _vljust(" " + right, rw + 1)
        b = _c(_C.BORDER) + "│" + _c(_C.RESET)
        return f"{b}{left_part}{b}{right_part}{b}"

    def _gradient_title(self) -> str:
        out = []
        for i, ch in enumerate(self.brand):
            if ch == " ":
                out.append(" ")
                continue
            color = _fg(_GRADIENT[(self._frame + i) % len(_GRADIENT)])
            out.append(f"{color}{_c(_C.BOLD)}{ch}{_c(_C.RESET)}")
        return "".join(out)

    def _progress_bar(self, done: bool) -> str:
        if done:
            filled = _PROGRESS_W
            label = "calibrated & online"
            inner = "█" * filled
            return f"{_c(_C.GREEN)}[{inner}]{_c(_C.RESET)} {_c(_C.DIM)}{label}{_c(_C.RESET)}"
        else:
            span = _PROGRESS_W - 6
            pos = self._frame % (span * 2)
            pos = pos if pos <= span else span * 2 - pos
            bar = ["░"] * _PROGRESS_W
            for i in range(6):
                idx = pos + i
                if 0 <= idx < _PROGRESS_W:
                    bar[idx] = "█"
            inner = "".join(bar)
            return f"{_c(_C.CYAN)}[{inner}]{_c(_C.RESET)} {_c(_C.DIM)}inferring...{_c(_C.RESET)}"

    def _top_border(self, box_w: int) -> str:
        title = f" {self.brand} {self.version} "
        prefix = f"───{title}"
        fill = max(box_w - 2 - len(prefix), 0)
        return _c(_C.BORDER) + "╭" + prefix + "─" * fill + "╮" + _c(_C.RESET)

    def _bottom_border(self, box_w: int) -> str:
        return _c(_C.BORDER) + "╰" + "─" * (box_w - 2) + "╯" + _c(_C.RESET)

    def _build_lines(self, done: bool, celebrate: bool = False, final_message: str = "") -> list:
        box_w, lw, rw = self._dims()
        lines = [self._top_border(box_w)]

        with self._lock:
            msg = self.message
            history = list(self._history)
            stats = self._stats
        elapsed = int(time.time() - self._start_time)
        msg_elapsed = int(time.time() - self._msg_start)

        if celebrate:
            mascot = _MASCOT_CELEBRATE[self._frame % len(_MASCOT_CELEBRATE)]
        elif done:
            mascot = _MASCOT_DONE
        else:
            mascot = _MASCOT_FRAMES[self._frame % len(_MASCOT_FRAMES)]

        mascot_colored = []
        for ln in mascot:
            if celebrate:
                spark = _CONFETTI[(self._frame + len(mascot_colored)) % len(_CONFETTI)]
                mascot_colored.append(f"{_c(_C.PINK)}{ln}{_c(_C.RESET)} {_c(_C.GOLD)}{spark}{_c(_C.RESET)}")
            elif done:
                mascot_colored.append(f"{_c(_C.GREEN)}{ln}{_c(_C.RESET)}")
            else:
                # Live animated pulse color cycling
                pulse_color = _fg(_GRADIENT[(self._frame + len(mascot_colored) * 2) % len(_GRADIENT)])
                mascot_colored.append(f"{pulse_color}{ln}{_c(_C.RESET)}")

        left_col = [
            "",
            self._gradient_title(),
            "",
            mascot_colored[0],
            mascot_colored[1],
            mascot_colored[2],
            mascot_colored[3],
            mascot_colored[4],
            f"{_c(_C.GRAY)}qEEG Decision Support{_c(_C.RESET)}",
            f"{_c(_C.GRAY)}SeizeIT2 Cohort Active{_c(_C.RESET)}",
        ]

        # -- right column -----------------------------------------------
        status_hdr = "Epilepsy CDSS Server Live"
        spin = _SPIN[self._frame % len(_SPIN)]
        status_desc = f"{_c(_C.CYAN)}{spin}{_c(_C.RESET)} {_c(_C.GREEN)}http://{self.host}:{self.port}{_c(_C.RESET)}  {_c(_C.DIM)}[Press Ctrl+C to Stop]{_c(_C.RESET)}"
        activity_hdr = "Clinical Server Live Monitoring"
        line1 = f"  {_c(_C.CYAN)}•{_c(_C.RESET)} {_c(_C.BOLD)}Local Web URL:{_c(_C.RESET)}  {_c(_C.CYAN)}http://{self.host}:{self.port}{_c(_C.RESET)}"
        line2 = f"  {_c(_C.GREEN)}•{_c(_C.RESET)} {_c(_C.BOLD)}Active Model:{_c(_C.RESET)}   {self.model_name}"
        line3 = f"  {_c(_C.GOLD)}•{_c(_C.RESET)} {_c(_C.BOLD)}BIDS Dataset:{_c(_C.RESET)}   SeizeIT2 (ds005873) · 6,298 Windows"
        line4 = f"  {_c(_C.TEAL)}•{_c(_C.RESET)} {_c(_C.BOLD)}Biosignals:{_c(_C.RESET)}     Wearable EEG, ECG, EMG, Accelerometer"
        progress = self._progress_bar(done)
        elapsed_str = f"{_c(_C.DIM)}Engine Active · Elapsed {elapsed}s · Threshold: 19.3%{_c(_C.RESET)}"

        right_col = [
            f"{_c(_C.BOLD)}{status_hdr}{_c(_C.RESET)}",
            status_desc,
            f"{_c(_C.BORDER)}{'─' * (rw - 1)}{_c(_C.RESET)}",
            f"{_c(_C.BOLD)}{activity_hdr}{_c(_C.RESET)}",
            line1,
            line2,
            line3,
            line4,
            progress,
            elapsed_str,
        ]

        for l, r in zip(left_col, right_col):
            lines.append(self._row(l, r, lw, rw))
        lines.append(self._bottom_border(box_w))
        return lines

    # -- rendering ------------------------------------------------------

    def _clear_rendered(self) -> None:
        if not _ANSI or self._printed_lines == 0:
            return
        _safe_write(f"\x1b[{self._printed_lines}A\r")
        for _ in range(self._printed_lines):
            _safe_write(_c(_C.CLEAR_LINE) + "\n")
        _safe_write(f"\x1b[{self._printed_lines}A\r")

    def _render(self, done: bool = False, celebrate: bool = False, final_message: str = "") -> None:
        if not _ANSI:
            return
        lines = self._build_lines(done=done, celebrate=celebrate, final_message=final_message)
        self._clear_rendered()
        _safe_write("\n".join(lines) + "\n")
        self._printed_lines = len(lines)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._render()
            self._frame += 1
            time.sleep(self.interval)


def start_continuous_banner(host: str = "127.0.0.1", port: int = 5000, model_ready: bool = True) -> Loader:
    """Start continuous live-animating banner in the background while the server runs."""
    model_name = "GradientBoosting (Calibrated 19.3%)" if model_ready else "Not Trained"
    loader = Loader(brand="Epilepsy CDSS", version="v2.4", host=host, port=port, model_name=model_name)
    loader.start()
    return loader


def print_startup_banner(host: str = "127.0.0.1", port: int = 5000, model_ready: bool = True, animate: bool = True) -> None:
    """Run animated startup splash screen."""
    return start_continuous_banner(host=host, port=port, model_ready=model_ready)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    loader = Loader(message="Loading SeizeIT2 dataset registry")
    loader.start()
    try:
        time.sleep(1.5)
        loader.set_message("Extracting 44-D Time, Frequency & DWT features")
        loader.set_stats("Dataset: 6,298 Windows (1,552 Ictal, 4,746 Non-Ictal)")
        time.sleep(1.5)
        loader.set_message("Calibrating GradientBoosting probability engine")
        time.sleep(1.5)
        loader.set_message("Generating SHAP/LIME feature attribution surrogate")
        time.sleep(1.2)
    finally:
        loader.stop("Epilepsy CDSS Ready: PR-AUC 0.5431, Sens 87.82% (@ 0.1927 threshold)")
