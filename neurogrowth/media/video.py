from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .system import find_ffmpeg

FPS = 30
W, H = 1080, 1920
SUB_STYLE = ("FontName=Segoe UI Semibold,FontSize=12,PrimaryColour=&H00FFFFFF,OutlineColour=&H00201208,"
             "BackColour=&H99201208,BorderStyle=4,Outline=1,Shadow=0,Alignment=2,MarginV=30")


class VideoError(RuntimeError):
    pass


@dataclass
class Scene:
    duration: float
    image: Path | None = None
    frames_dir: Path | None = None


def _run(args: list[str], cwd: Path | None = None) -> None:
    exe = find_ffmpeg()
    if not exe:
        raise VideoError("ffmpeg not found")
    r = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", *args], cwd=cwd, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise VideoError(f"ffmpeg failed: {r.stderr[-800:]}")


def probe(path: Path) -> dict[str, Any]:
    exe = find_ffmpeg("ffprobe")
    if not exe:
        raise VideoError("ffprobe not found")
    r = subprocess.run([exe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise VideoError(f"ffprobe failed: {r.stderr[-300:]}")
    data = json.loads(r.stdout)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"), {})
    a = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    return {"duration": float(data["format"].get("duration", 0)), "width": v.get("width"), "height": v.get("height"),
            "video_codec": v.get("codec_name"), "has_audio": a is not None, "audio_codec": a and a.get("codec_name"),
            "size_bytes": int(data["format"].get("size", 0))}


def render_scene(scene: Scene, out: Path, fade: float = 0.3) -> None:
    d = max(scene.duration, 0.8)
    fades = f"fade=t=in:st=0:d={fade},fade=t=out:st={d - fade:.3f}:d={fade}"
    enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS), "-an"]
    if scene.image is not None:
        n = int(d * FPS)
        zoom = (f"scale={W * 2}:{H * 2},zoompan=z='min(1+0.0006*on,1.12)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                f":d={n}:s={W}x{H}:fps={FPS}")
        _run(["-loop", "1", "-i", str(scene.image), "-vf", f"{zoom},{fades}", "-t", f"{d:.3f}", *enc, str(out)])
    elif scene.frames_dir is not None:
        _run(["-framerate", str(FPS), "-i", str(scene.frames_dir / "frame_%05d.png"),
              "-vf", f"scale={W}:{H},tpad=stop_mode=clone:stop_duration={d:.3f},{fades}", "-t", f"{d:.3f}", *enc, str(out)])
    else:
        raise VideoError("scene has no visual")


def assemble(scenes: list[Scene], narration: Path, srt_text: str | None, out: Path, work: Path) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    clips = []
    for i, sc in enumerate(scenes):
        clip = work / f"scene_{i:02d}.mp4"
        render_scene(sc, clip)
        clips.append(clip)
    (work / "concat.txt").write_text("".join(f"file '{c.name}'\n" for c in clips), encoding="utf-8")
    _run(["-f", "concat", "-safe", "0", "-i", "concat.txt", "-c", "copy", "video_only.mp4"], cwd=work)
    vf = []
    if srt_text:
        (work / "subs.srt").write_text(srt_text, encoding="utf-8")
        vf = ["-vf", f"subtitles=subs.srt:force_style='{SUB_STYLE}'"]
    shutil.copy(narration, work / "narration.wav")
    _run(["-i", "video_only.mp4", "-i", "narration.wav", *vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
          "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", "final.mp4"],
         cwd=work)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(work / "final.mp4"), out)
    return probe(out)
