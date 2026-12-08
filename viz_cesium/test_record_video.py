"""Tests for viz_cesium/record_video.py: frames in, MP4 out."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_video import Recording, ffmpeg_command  # noqa: E402


def test_ffmpeg_reads_raw_rgba_frames_of_the_given_size():
    command = ffmpeg_command("ffmpeg", 30, 64, 48, Path("clip.mp4"), 18)
    assert command[command.index("-f") + 1] == "rawvideo"
    assert command[command.index("-pix_fmt") + 1] == "rgba"
    assert command[command.index("-s") + 1] == "64x48"
    assert command[-1] == "clip.mp4"


def test_recording_writes_a_playable_mp4(tmp_path):
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    out = tmp_path / "clip.mp4"
    recording = Recording(imageio_ffmpeg.get_ffmpeg_exe(), out, crf=30)
    width, height = 64, 48
    recording.start(n_frames=3, fps=30, width=width, height=height)
    for j in range(3):
        recording.frame(j, bytes([40 * j, 0, 0, 255]) * (width * height))
    recording.done()
    assert recording.finished
    assert out.stat().st_size > 0


def test_a_resent_frame_is_written_once_and_a_short_one_is_refused(tmp_path):
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    recording = Recording(imageio_ffmpeg.get_ffmpeg_exe(), tmp_path / "clip.mp4", crf=30)
    width, height = 64, 48
    frame = bytes([0, 0, 0, 255]) * (width * height)
    recording.start(n_frames=2, fps=30, width=width, height=height)
    assert not recording.frame(0, frame[:-4])  # cut short: the page resends it
    assert recording.frame(0, frame)
    assert recording.frame(0, frame)  # resent after a lost reply: accepted, not written again
    assert not recording.frame(2, frame)  # skips frame 1
    assert recording.next_frame == 1
    assert recording.frame(1, frame)
    recording.done()
    assert recording.finished
