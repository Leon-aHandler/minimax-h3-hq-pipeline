"""Frame-exact CPU decoding for native H3 edits. Bounds are zero-based, end exclusive."""
from __future__ import annotations

import subprocess
from pathlib import Path


def decode_rgb(ff, source: Path, start: int, stop: int, size: tuple[int, int], flags=0):
    """Stream RGB frames without extending a trimmed clip back to its original PTS."""
    if not 0 <= start < stop:
        raise ValueError(f"Invalid range [{start}, {stop})")
    frame_bytes = size[0] * size[1] * 3
    # trim retains input timestamps. CFR conversion can otherwise pad the cut with
    # copies of its first frame, overflowing the fixed-size reader on Windows.
    vf = f"trim=start_frame={start}:end_frame={stop},setpts=PTS-STARTPTS"
    command = [*ff, "-i", str(source), "-map", "0:v:0", "-an", "-vf", vf,
               "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-threads", "1",
               "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, creationflags=flags) as decoder:
        for index in range(start, stop):
            raw = decoder.stdout.read(frame_bytes)
            if len(raw) != frame_bytes:
                raise RuntimeError(f"{source}: short RGB frame {index}, {len(raw)} of {frame_bytes} bytes")
            yield index, raw
        # Consume to EOF before closing the pipe. Never accept extra data as success.
        if decoder.stdout.read(1):
            while decoder.stdout.read(65536):
                pass
            raise RuntimeError(f"{source}: excess RGB output after frame {stop - 1}")
    if decoder.returncode:
        raise subprocess.CalledProcessError(decoder.returncode, command)
