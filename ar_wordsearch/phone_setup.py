"""Desktop setup dialog for an Android phone camera over Wi-Fi.

The phone runs a standard MJPEG camera app (IP Webcam or DroidCam); the PC opens
the stream URL with OpenCV.  No phone-side SDK or extra Python dependency is
required.
"""

from __future__ import annotations

import base64
import queue
import socket
import threading
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

DEFAULT_IP_WEBCAM_PORT = 8080
DROIDCAM_PORT = 4747
DEFAULT_PATH = "video"
OPEN_TIMEOUT_MS = 5000
READ_TIMEOUT_MS = 5000


@dataclass(frozen=True)
class ProbeResult:
    ok: bool
    message: str
    frame: Optional[np.ndarray] = None
    width: int = 0
    height: int = 0


def discover_local_ip() -> str:
    """Return this PC's LAN address without sending traffic."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("8.8.8.8", 80))
            return str(sock.getsockname()[0])
        finally:
            sock.close()
    except OSError:
        try:
            return str(socket.gethostbyname(socket.gethostname()))
        except OSError:
            return "unknown"


def normalize_phone_url(value: str) -> str:
    """Accept a full URL, an IP, or IP:port and produce the MJPEG URL."""
    text = value.strip()
    if not text:
        raise ValueError("phone address is empty")
    lower = text.lower()
    if lower.startswith(("http://", "https://", "rtsp://", "rtmp://")):
        return text
    host = text
    port = DEFAULT_IP_WEBCAM_PORT
    if text.startswith("["):
        close = text.find("]")
        if close < 0:
            raise ValueError("invalid IPv6 phone address")
        host = text[1:close]
        rest = text[close + 1 :]
        if rest:
            if not rest.startswith(":") or not rest[1:].isdigit():
                raise ValueError("phone port must be a number")
            port = int(rest[1:])
    elif text.count(":") > 1:
        # A bare IPv6 address; keep it as the host.
        host = text
    elif ":" in text:
        maybe_host, maybe_port = text.rsplit(":", 1)
        if not maybe_port.isdigit():
            raise ValueError("phone port must be a number")
        host, port = maybe_host, int(maybe_port)
    if not host.strip():
        raise ValueError("phone IP is empty")
    if not 1 <= port <= 65535:
        raise ValueError("phone port must be between 1 and 65535")
    host = host.strip()
    shown_host = f"[{host}]" if ":" in host else host
    path = DEFAULT_PATH
    return f"http://{shown_host}:{port}/{path}"


def probe_stream(url: str, *, attempts: int = 5) -> ProbeResult:
    """Open the stream and capture a frame for preview/validation."""
    cap = None
    try:
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            OPEN_TIMEOUT_MS,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            READ_TIMEOUT_MS,
        ]
        try:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
        except cv2.error as exc:
            return ProbeResult(False, f"Connection error: {exc}")
        if not cap.isOpened():
            return ProbeResult(False, "Could not open the stream. Check the URL, Wi-Fi and firewall.")
        frame = None
        for _ in range(max(1, attempts)):
            ok, candidate = cap.read()
            if ok and candidate is not None:
                frame = candidate
                break
        if frame is None:
            return ProbeResult(False, "Stream opened but no frame arrived. Is the phone server running?")
        h, w = frame.shape[:2]
        return ProbeResult(True, f"Connected: {w}x{h}", frame, w, h)
    except Exception as exc:  # OpenCV/network errors are reported in the dialog.
        return ProbeResult(False, f"Connection error: {exc}")
    finally:
        if cap is not None:
            cap.release()


def _preview_photo(frame: np.ndarray, max_w: int = 520, max_h: int = 320):
    import tkinter as tk

    h, w = frame.shape[:2]
    scale = min(max_w / max(1, w), max_h / max(1, h), 1.0)
    preview = cv2.resize(
        frame, (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    ok, buf = cv2.imencode(".png", preview)
    if not ok:
        return None
    return tk.PhotoImage(data=base64.b64encode(buf.tobytes()).decode("ascii"))


def run_phone_setup(initial_url: str = "") -> Optional[str]:
    """Show the setup dialog and return the accepted stream URL, or None."""
    import tkinter as tk

    root = tk.Tk()
    root.title("Connect Android Phone Camera")
    root.geometry("760x720")
    root.minsize(680, 600)
    root.configure(bg="#0b0f16")
    result: dict[str, Optional[str]] = {"url": None}

    def label(text, size=10, color="#cfe0f5", **kwargs):
        return tk.Label(
            root, text=text, font=("Segoe UI", size), fg=color, bg="#0b0f16",
            justify="left", anchor="w", **kwargs
        )

    def set_status(text: str, color: str = "#93a1b5") -> None:
        status.configure(text=text, fg=color)

    label("Android phone camera", 18, "#ffffff").pack(fill="x", padx=18, pady=(14, 2))
    label(
        "Use IP Webcam or DroidCam on the phone. Connect both devices to the same "
        "Wi-Fi, start the server, then enter the phone IP or stream URL below.",
        10,
        wraplength=690,
    ).pack(fill="x", padx=18, pady=(0, 8))

    instructions = (
        "1. Install IP Webcam (or DroidCam) on the phone.\n"
        "2. Join the same Wi-Fi network as this PC.\n"
        f"3. Start the server; IP Webcam shows http://<phone-ip>:{DEFAULT_IP_WEBCAM_PORT}.\n"
        "4. Enter that IP or the full URL, then press Test & Preview.\n"
        "5. Allow Python through Windows Firewall if prompted."
    )
    tk.Label(
        root, text=instructions, font=("Consolas", 9), fg="#b8c7db", bg="#151d2a",
        justify="left", anchor="w", padx=12, pady=9, wraplength=660,
    ).pack(fill="x", padx=18, pady=(0, 10))

    row = tk.Frame(root, bg="#0b0f16")
    row.pack(fill="x", padx=18)
    tk.Label(
        row, text="Phone IP / URL:", font=("Segoe UI", 10), fg="#cfe0f5", bg="#0b0f16"
    ).pack(side="left")
    url_var = tk.StringVar(
        value=initial_url
        or f"http://192.168.1.100:{DEFAULT_IP_WEBCAM_PORT}/{DEFAULT_PATH}"
    )
    entry = tk.Entry(
        row, textvariable=url_var, font=("Consolas", 10), bg="#111827",
        fg="#ffffff", insertbackground="#ffffff", relief="flat"
    )
    entry.pack(side="left", fill="x", expand=True, padx=(8, 0), ipady=5)

    local_ip = discover_local_ip()
    label(
        f"PC LAN address: {local_ip}   ·   IP Webcam: "
        f"http://<phone-ip>:{DEFAULT_IP_WEBCAM_PORT}/{DEFAULT_PATH}   ·   "
        f"DroidCam: http://<phone-ip>:{DROIDCAM_PORT}/{DEFAULT_PATH}",
        9,
        "#8291a6",
        wraplength=690,
    ).pack(fill="x", padx=18, pady=(8, 2))

    status = tk.Label(
        root, text="Not connected", font=("Segoe UI", 10), fg="#93a1b5",
        bg="#0b0f16", anchor="w"
    )
    buttons = tk.Frame(root, bg="#0b0f16")
    buttons.pack(side="bottom", fill="x", padx=18, pady=12)
    status.pack(side="bottom", fill="x", padx=18, pady=(0, 6))

    preview = tk.Label(
        root, text="Preview will appear here", font=("Segoe UI", 10),
        fg="#8291a6", bg="#111827", width=68, height=8
    )
    preview.pack(fill="both", expand=True, padx=18, pady=(10, 6))
    probe_results: queue.Queue[ProbeResult] = queue.Queue()

    def poll_probe() -> None:
        try:
            probe = probe_results.get_nowait()
        except queue.Empty:
            root.after(100, poll_probe)
            return
        test_button.configure(state="normal", text="Test & Preview")
        if probe.ok and probe.frame is not None:
            photo = _preview_photo(probe.frame)
            if photo is not None:
                preview.configure(image=photo, text="", width=0, height=0)
                preview.image = photo
            set_status(probe.message, "#6ee7a8")
        else:
            set_status(probe.message, "#ff8b8b")

    def do_test() -> None:
        if str(test_button.cget("state")) == "disabled":
            return
        try:
            url = normalize_phone_url(url_var.get())
        except ValueError as exc:
            set_status(str(exc), "#ff8b8b")
            return
        url_var.set(url)
        test_button.configure(state="disabled", text="Connecting…")
        set_status("Connecting to the phone stream…", "#f6c26b")

        def worker() -> None:
            probe_results.put(probe_stream(url))

        threading.Thread(target=worker, daemon=True).start()
        root.after(100, poll_probe)

    def do_use() -> None:
        try:
            result["url"] = normalize_phone_url(url_var.get())
        except ValueError as exc:
            set_status(str(exc), "#ff8b8b")
            return
        root.destroy()

    test_button = tk.Button(
        buttons, text="Test & Preview", command=do_test, bg="#1f6feb", fg="#ffffff",
        activebackground="#2b7fff", activeforeground="#ffffff", relief="flat",
        padx=16, pady=7, font=("Segoe UI", 10, "bold")
    )
    test_button.pack(side="left")
    tk.Button(
        buttons, text="Use This Camera", command=do_use, bg="#238636", fg="#ffffff",
        activebackground="#2ea043", activeforeground="#ffffff", relief="flat",
        padx=16, pady=7, font=("Segoe UI", 10, "bold")
    ).pack(side="left", padx=8)
    tk.Button(
        buttons, text="Cancel", command=root.destroy, bg="#30363d", fg="#ffffff",
        activebackground="#484f58", activeforeground="#ffffff", relief="flat",
        padx=16, pady=7, font=("Segoe UI", 10)
    ).pack(side="right")

    entry.bind("<Return>", lambda _event: do_test())
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
    return result["url"]


__all__ = [
    "DEFAULT_IP_WEBCAM_PORT",
    "DROIDCAM_PORT",
    "ProbeResult",
    "discover_local_ip",
    "normalize_phone_url",
    "probe_stream",
    "run_phone_setup",
]
