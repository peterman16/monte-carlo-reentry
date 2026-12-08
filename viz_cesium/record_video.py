"""Record the Cesium page as an MP4: both views side by side with the header, 1920x1080.

Self-contained and optional, like the rest of viz_cesium/. It serves viz_cesium/web/
and waits for a browser to open the printed URL. The page then steps through
the animation one frame at a time, waits for imagery and terrain to load, and
posts each frame's raw pixels here. They go straight into ffmpeg; nothing is saved
on disk but the video.

Needs the imageio-ffmpeg package (it bundles ffmpeg) and an exported
web/sweep_data.js. Run from the project root, then open the URL it prints:
    python viz_cesium/record_video.py                   the second half, 30 fps, 20x speed
    python viz_cesium/record_video.py --from 0 --fps 60  the whole flight
Keep the browser tab visible while it records: background tabs are throttled.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent / "web"
OUT_PATH = Path(__file__).resolve().parent / "out" / "breakup_sweep.mp4"
PROGRESS_EVERY = 30  # frames between progress lines


def ffmpeg_command(ffmpeg: str, fps: float, width: int, height: int, out: Path, crf: int) -> list[str]:
    """ffmpeg reading raw RGBA frames on stdin, writing an H.264 MP4 that plays everywhere."""
    return [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}",
            "-framerate", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out)]


class Recording:
    """The ffmpeg process fed by the page, and when it started."""

    def __init__(self, ffmpeg: str, out: Path, crf: int):
        self.ffmpeg, self.out, self.crf = ffmpeg, out, crf
        self.process: subprocess.Popen | None = None
        self.n_frames = 0
        self.frame_bytes = 0
        self.next_frame = 0  # a retried frame that already arrived is not written twice
        self.wall_start = 0.0
        self.finished = False

    def start(self, n_frames: int, fps: float, width: int, height: int) -> None:
        self.out.parent.mkdir(parents=True, exist_ok=True)
        if self.process is not None:  # the page was reloaded mid-recording: start over
            self.process.kill()
            self.process.wait()
        self.process = subprocess.Popen(ffmpeg_command(self.ffmpeg, fps, width, height, self.out, self.crf),
                                        stdin=subprocess.PIPE)
        self.n_frames, self.wall_start = n_frames, time.perf_counter()
        self.frame_bytes, self.next_frame = width * height * 4, 0
        print(f"Recording {n_frames} frames at {fps:g} fps ({n_frames / fps:.0f} s of video)", flush=True)

    def frame(self, j: int, rgba: bytes) -> bool:
        """Write frame j; False if it arrived cut short or out of order, so the page sends it again."""
        if j < self.next_frame:
            return True
        if j > self.next_frame or len(rgba) != self.frame_bytes:
            return False
        self.process.stdin.write(rgba)
        self.next_frame += 1
        if (j + 1) % PROGRESS_EVERY == 0 or j + 1 == self.n_frames:
            dt_wall = time.perf_counter() - self.wall_start
            print(f"  frame {j + 1}/{self.n_frames} ({dt_wall:.0f} s)", flush=True)
        return True

    def done(self) -> None:
        self.process.stdin.close()
        self.process.wait()
        size = self.out.stat().st_size / 1e6
        print(f"Wrote {self.out} ({size:.1f} MB, {time.perf_counter() - self.wall_start:.0f} s)", flush=True)
        self.finished = True


class Handler(SimpleHTTPRequestHandler):
    recording: Recording  # set on a subclass by make_handler

    def do_POST(self) -> None:  # noqa: N802 (http.server's name)
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path == "/record/start":
            settings = json.loads(body)
            self.recording.start(int(settings["n_frames"]), float(settings["fps"]), int(settings["width"]),
                                 int(settings["height"]))
        elif self.path.startswith("/record/frame/"):
            if not self.recording.frame(int(self.path.rsplit("/", 1)[1]), body):
                self.send_error(400, "frame cut short or out of order")
                return
        elif self.path == "/record/done":
            self.recording.done()
        else:
            self.send_error(404)
            return
        self.send_response(204)
        self.end_headers()

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")  # always the latest app.js and data
        super().end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002 (http.server's name)
        pass  # one line per frame would bury the progress


def make_handler(recording: Recording):
    return partial(type("RecordingHandler", (Handler,), {"recording": recording}), directory=str(WEB_DIR))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="from_fraction", type=float, default=0.5,
                        help="where in the animation to start, 0 to 1 (default 0.5: the second half)")
    parser.add_argument("--fps", type=float, default=30, help="video frame rate (default 30)")
    parser.add_argument("--speed", type=float, default=20,
                        help="simulated seconds per video second (default 20, as on the page)")
    parser.add_argument("--hold", type=float, default=3,
                        help="video seconds kept after the breakup, when nothing moves any more (default 3)")
    parser.add_argument("--crf", type=int, default=18, help="H.264 quality, lower is better (default 18)")
    parser.add_argument("--port", type=int, default=8770, help="local port (default 8770)")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help=f"output (default {OUT_PATH})")
    args = parser.parse_args(argv)

    if not (WEB_DIR / "sweep_data.js").exists():
        print("No web/sweep_data.js: run viz_cesium/export_sweep.py first")
        return 1
    try:
        import imageio_ffmpeg
    except ImportError:
        print("Needs imageio-ffmpeg: python -m pip install imageio-ffmpeg")
        return 1
    recording = Recording(imageio_ffmpeg.get_ffmpeg_exe(), args.out, args.crf)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(recording))
    print(f"Open http://localhost:{args.port}/?record={args.from_fraction:g}&fps={args.fps:g}&speed={args.speed:g}&hold={args.hold:g}"
          " and keep the tab visible", flush=True)
    server.timeout = 1.0
    while not recording.finished:
        server.handle_request()
    server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
