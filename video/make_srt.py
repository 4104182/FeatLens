"""Build featlens_explainer.srt from the per-scene caption logs written during rendering.

    python video/make_srt.py OUT.srt Scene:duration [Scene:duration ...]

Scenes are listed in playback order with their video durations (seconds), which become the
time offsets of each scene's captions in the joined video.
"""

import json
import math


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant not allowed: {value}")
import sys
from pathlib import Path

LOG = Path(__file__).resolve().parent / "renders" / "captions"


def ts(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main():
    out, specs = Path(sys.argv[1]), sys.argv[2:]
    offset, n, lines = 0.0, 0, []
    for spec in specs:
        scene, dur = spec.rsplit(":", 1)
        if not scene or "/" in scene or "\\" in scene or scene in {".", ".."} or ".." in scene:
            raise ValueError(f"Invalid scene name: {scene!r}")
        dur_val = float(dur)
        if not math.isfinite(dur_val) or dur_val < 0:
            raise ValueError(f"Invalid duration for scene {scene!r}: {dur!r}")
        caption_path = (LOG / f"{scene}.json").resolve()
        if caption_path.parent != LOG.resolve():
            raise ValueError(f"Invalid scene name: {scene!r}")
        for start, end, text in json.loads(
            caption_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        ):
            n += 1
            lines += [str(n), f"{ts(offset + start)} --> {ts(offset + end)}", text, ""]
        offset += dur_val
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out} ({n} subtitles)")


if __name__ == "__main__":
    main()
