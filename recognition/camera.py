"""Webcam capture and face analysis on background threads, so the UI never blocks.

Capture thread : reads frames at the camera's rate, hands the newest one to the analysis thread
                 and to the preview (capped at UI_FPS). No frame is copied: the preview wraps
                 the same numpy buffer.
Analysis thread: runs the model + the screen's handler on the NEWEST frame only (a single-slot
                 mailbox, so no backlog can build up), at most every ANALYSIS_INTERVAL_*_S, and
                 skips the model entirely for an unchanged empty scene.
"""
import sys
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

import config


def open_default_camera():
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(config.CAMERA_INDEX, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    return cap


class _LatestFrame:
    """Single-slot mailbox: the analyser always works on the newest frame, never a backlog."""

    def __init__(self):
        self._cond = threading.Condition()
        self._frame, self._seq = None, 0

    def publish(self, frame):
        with self._cond:
            self._frame, self._seq = frame, self._seq + 1
            self._cond.notify_all()

    def wait_newer(self, seq, timeout):
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > seq, timeout):
                return None
            return self._frame, self._seq


class _CaptureThread(QThread):
    frame = Signal(object)                           # BGR numpy array (never modified after read)
    failed = Signal(str)

    def __init__(self, factory, mailbox):
        super().__init__()
        self._factory, self._mailbox = factory, mailbox

    def run(self):
        cap, last_emit = None, 0.0
        try:
            cap = self._factory()
            if not cap.isOpened():
                self.failed.emit("No camera available. Connect a webcam, close other "
                                 "programs that use it, then try again.")
                return
            while not self.isInterruptionRequested():
                ok, bgr = cap.read()
                if not ok:
                    self.failed.emit("The camera stopped delivering images.")
                    return
                self._mailbox.publish(bgr)
                now = time.monotonic()
                if now - last_emit >= 1 / config.UI_FPS:
                    last_emit = now
                    self.frame.emit(bgr)
        except Exception as e:                      # thread boundary: report, don't swallow
            self.failed.emit(f"Camera error: {e}")
        finally:
            if cap is not None:
                cap.release()


def _is_event(out) -> bool:
    return bool(getattr(out, "voice", None) or getattr(out, "decision", None)
                or getattr(out, "sample_taken", False))


class _AnalysisThread(QThread):
    result = Signal(object)                          # whatever the handler returned
    failed = Signal(str)

    def __init__(self, engine, mailbox, handler):
        super().__init__()
        self._engine, self._mailbox, self._handler = engine, mailbox, handler

    def run(self):
        seq, prev_small, had_face, last_out = 0, None, False, None
        while not self.isInterruptionRequested():
            item = self._mailbox.wait_newer(seq, 0.1)
            if item is None:
                continue
            frame, seq = item
            started = time.monotonic()
            try:
                small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)
                unchanged = (not had_face and prev_small is not None
                             and float(np.abs(small - prev_small).mean()) < config.IDLE_FRAME_DIFF)
                prev_small = small
                faces = [] if unchanged else self._engine.analyze(frame)
                had_face = bool(faces)
                out = self._handler(frame, faces)
            except Exception as e:                  # thread boundary: report, don't swallow
                self.failed.emit(f"Face analysis error: {e}")
                return
            if out != last_out or _is_event(out):   # no redundant UI updates
                self.result.emit(out)
            last_out = out
            wait = (config.ANALYSIS_INTERVAL_ACTIVE_S if had_face else config.ANALYSIS_INTERVAL_IDLE_S) \
                - (time.monotonic() - started)
            end = time.monotonic() + max(0.0, wait)
            while time.monotonic() < end and not self.isInterruptionRequested():
                self.msleep(10)


class CameraSession(QObject):
    """One live camera + analysis pipeline. Only one may exist at a time."""

    frame_ready = Signal(object)
    analysis_ready = Signal(object)
    failed = Signal(str)

    _in_use = threading.Lock()

    def __init__(self, engine, capture_factory, handler, parent=None):
        super().__init__(parent)
        mailbox = _LatestFrame()
        self._capture = _CaptureThread(capture_factory, mailbox)
        self._analysis = _AnalysisThread(engine, mailbox, handler)
        # Everything from the worker threads goes through these methods (queued into the GUI
        # thread). stop() flips _running synchronously, so anything still queued when a session
        # stops is dropped here and can never reach the next session's handlers.
        self._capture.frame.connect(lambda f: self._forward(self.frame_ready, f))
        self._analysis.result.connect(lambda o: self._forward(self.analysis_ready, o))
        self._capture.failed.connect(lambda msg: self._forward(self.failed, msg))
        self._analysis.failed.connect(lambda msg: self._forward(self.failed, msg))
        self._running = False

    def _forward(self, signal, *args):
        if self._running:
            signal.emit(*args)

    def start(self):
        if not CameraSession._in_use.acquire(blocking=False):
            raise RuntimeError("The camera is already in use by another CAMPUS ID screen.")
        self._running = True
        self._capture.start()
        self._analysis.start()

    def stop(self):
        """Stop both threads, release the webcam, free the single-camera slot. Idempotent."""
        if not self._running:
            return
        self._running = False
        for t in (self._capture, self._analysis):
            t.requestInterruption()
        for t in (self._capture, self._analysis):
            t.wait()
        CameraSession._in_use.release()
