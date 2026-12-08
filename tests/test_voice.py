import re
from pathlib import Path

import pytest

import config
from audio.voice import VoiceLines
from tests.support import FakePlayer


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def voice(qapp):
    clock, player = Clock(), FakePlayer()
    v = VoiceLines(player=player, clock=clock)
    v.clock, v.fake = clock, player
    return v


def test_every_mapped_recording_really_exists_in_the_voice_line_folder(qapp):
    on_disk = {p.name for p in config.VOICE_DIR.glob("*.mp3")}
    assert set(config.VOICE_FILES.values()) <= on_disk, set(config.VOICE_FILES.values()) - on_disk
    v = VoiceLines(player=FakePlayer())
    assert not v.missing and set(v.available) == set(config.VOICE_FILES)


def test_every_voice_event_the_workflow_can_request_is_mapped():
    src = (Path(config.BASE_DIR) / "recognition" / "workflow.py").read_text()
    requested = set(re.findall(r'voice="(\w+)"', src))
    assert requested and requested <= set(config.VOICE_FILES), requested - set(config.VOICE_FILES)


def test_events_without_a_recording_are_silent_not_errors(voice):
    for event in ("turn_left", "turn_right", "look_straight", "registration_success", "nonsense"):
        assert voice.play(event) is False
    assert voice.fake.played == []


def test_lines_never_overlap(voice):
    assert voice.play("hold_still")
    assert not voice.play("hold_still")                       # same line again while playing
    assert not voice.play("hold_still")
    assert voice.fake.played == ["Please Hold Still.mp3"]
    assert voice.play("verified")                             # more important: replaces it
    assert voice.fake.stops == 1 and voice.fake.played[-1] == "Welcome Back.mp3"
    assert not voice.play("unknown")                          # less important than what is playing
    assert not voice.play("hold_still")
    assert voice.fake.played == ["Please Hold Still.mp3", "Welcome Back.mp3"]


def test_cooldown_stops_a_line_repeating_every_frame(voice):
    assert voice.play("unknown")
    voice.fake.finish()
    voice.clock.t += 2
    assert not voice.play("unknown")                          # finished, but inside its cooldown
    voice.clock.t += config.VOICE_RULES["unknown"][1]
    assert voice.play("unknown")
    assert voice.fake.played == ["Please Try Again.mp3"] * 2


def test_registration_instructions_play_one_after_the_other(voice):
    assert voice.play_sequence(["remove_glasses", "remove_hat"])
    assert voice.fake.played == ["Please Remove Your Glasses.mp3"]
    voice.fake.finish()
    assert voice.fake.played == ["Please Remove Your Glasses.mp3", "Please Remove Your Hat.mp3"]
    voice.fake.finish()
    assert not voice.busy


def test_an_important_event_cancels_the_rest_of_a_sequence(voice):
    voice.play_sequence(["remove_glasses", "remove_hat"])
    assert voice.play("verified")
    voice.fake.finish()
    assert voice.fake.played == ["Please Remove Your Glasses.mp3", "Welcome Back.mp3"]


def test_stop_silences_and_clears_the_queue(voice):
    voice.play_sequence(["remove_glasses", "remove_hat"])
    voice.stop()
    assert not voice.busy and voice.fake.played == ["Please Remove Your Glasses.mp3"]


def test_the_real_qt_player_decodes_and_finishes_a_recording(qapp):
    """Uses QMediaPlayer for real (no sound card is needed to decode)."""
    from tests.conftest import wait_until
    from audio.voice import QtPlayer
    player, done = QtPlayer(), []
    player.finished.connect(lambda: done.append(1))
    player.play_file(config.VOICE_DIR / "Welcome Back.mp3")
    wait_until(lambda: done, 10, "the recording to finish")
