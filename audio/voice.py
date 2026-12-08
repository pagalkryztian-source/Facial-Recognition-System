"""Central voice-line manager: maps application events to the real recordings.

One player, never overlapping. A louder (higher-priority) event replaces what is playing, a
quieter one is dropped, and each event has a cooldown so nothing repeats every frame. Playback is
asynchronous (Qt), so neither the camera nor the interface waits for audio.
"""
import time
from collections import deque
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, QUrl, Signal

import config


class QtPlayer(QObject):
    """One reused QMediaPlayer + QAudioOutput; a file is loaded only when it is played."""

    finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        self._QMediaPlayer = QMediaPlayer
        self._player, self._out = QMediaPlayer(self), QAudioOutput(self)
        self._player.setAudioOutput(self._out)
        self._player.mediaStatusChanged.connect(self._status)
        self._player.errorOccurred.connect(lambda *_: self.finished.emit())
        self._watchdog = QTimer(self, singleShot=True, interval=6000)   # a recording can't hang playback
        self._watchdog.timeout.connect(self.stop)

    def _status(self, status):
        if status == self._QMediaPlayer.MediaStatus.EndOfMedia:
            self._watchdog.stop()
            self.finished.emit()

    def play_file(self, path: Path):
        self._player.setSource(QUrl.fromLocalFile(str(path)))
        self._player.play()
        self._watchdog.start()

    def stop(self):
        self._watchdog.stop()
        self._player.stop()
        self.finished.emit()


class VoiceLines(QObject):
    def __init__(self, player=None, clock=time.monotonic, directory=config.VOICE_DIR,
                 files=config.VOICE_FILES, rules=config.VOICE_RULES, parent=None):
        super().__init__(parent)
        self._clock, self._rules = clock, rules
        self.available = {e: directory / n for e, n in files.items() if (directory / n).is_file()}
        self.missing = {e: n for e, n in files.items() if e not in self.available}
        self._player = player if player is not None else QtPlayer(self)
        self._player.finished.connect(self._finished)
        self._busy_priority = 0
        self._queue: deque[str] = deque()
        self._last: dict[str, float] = {}

    @property
    def busy(self) -> bool:
        return self._busy_priority > 0

    def play(self, event: str) -> bool:
        """Request a voice line. Returns True if it started; False if dropped or unavailable."""
        path = self.available.get(event)
        if path is None:
            return False                                    # no recording: the screen shows the text
        priority, cooldown = self._rules.get(event, (1, 5.0))
        now = self._clock()
        if now - self._last.get(event, -1e9) < cooldown:
            return False
        if self.busy:
            if priority <= self._busy_priority:
                return False                                # never talk over something as important
            self._queue.clear()
            self._player.stop()                             # replace it
        self._start(event, path, priority, now)
        return True

    def play_sequence(self, events) -> bool:
        """Play several lines one after another (e.g. the registration instructions)."""
        events = [e for e in events if e in self.available]
        if not events or not self.play(events[0]):
            return False
        self._queue.extend(events[1:])
        return True

    def stop(self):
        self._queue.clear()
        if self.busy:
            self._player.stop()

    def _start(self, event, path, priority, now):
        self._busy_priority = priority
        self._last[event] = now
        self._player.play_file(path)

    def _finished(self):
        self._busy_priority = 0
        if self._queue:
            event = self._queue.popleft()
            self._start(event, self.available[event], self._rules.get(event, (1, 5.0))[0], self._clock())
