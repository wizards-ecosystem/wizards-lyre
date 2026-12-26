import io
import math
import wave

import pytest

from scripts import live_stack_check as live


def pcm(width, level, frames=48_000):
    with io.BytesIO() as stream:
        with wave.open(stream, "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(width)
            wav.setframerate(48_000)

            def sample(x):
                value = x + 128 if width == 1 else x
                return value.to_bytes(width, "little", signed=width != 1)

            wav.writeframes((sample(level) + sample(-level)) * frames)
        return stream.getvalue()


class Recording:
    def __init__(self, payload):
        self.payload = payload

    def get_bytes(self, _path):
        return self.payload


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_live_check_rejects_silent_pcm_and_accepts_measured_audio(width):
    def check(data):
        live.Run(Recording(data), "fixture", None).check_audio("take", 1, [])

    with pytest.raises(live.CheckFailed, match="silence"):
        check(pcm(width, 0))
    audible = pcm(width, 1 << (8 * width - 2))
    check(audible)
    duration, rms, rate = live.wav_stats(audible)
    assert (duration, rate) == (1.0, 48_000)
    assert math.isclose(rms, 0.5)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_live_check_refuses_truncated_pcm_payload(width):
    with pytest.raises(live.CheckFailed, match="truncated"):
        live.wav_stats(pcm(width, 1, frames=4)[: -width * 2])


def test_live_check_refuses_quiet_24bit_pcm():
    with pytest.raises(live.CheckFailed, match="effectively silent"):
        live.Run(Recording(pcm(3, 1)), "fixture", None).check_audio("take", 1, [])
