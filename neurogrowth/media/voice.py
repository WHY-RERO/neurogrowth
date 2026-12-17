from __future__ import annotations

import re
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_voice_cache: dict[str, Any] = {}
_whisper_cache: dict[tuple, Any] = {}
_lock = threading.Lock()


class VoiceError(RuntimeError):
    pass


def clean_for_speech(text: str) -> str:
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[*_`>•▶■◆→]", " ", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF☀-➿️]", "", text)
    return re.sub(r"\s+", " ", text).strip()


PRONOUNCE_TR = {
    "Nmap": "En-map", "nmap": "en-map", "Python": "Paytın", "SSH": "es es eyç", "CVE": "si vi i", "SQL": "es kü el",
    "API": "ey pi ay", "DDoS": "di dos", "VPN": "vi pi en", "Wi-Fi": "vay fay", "Linux": "Linuks", "GitHub": "Git hab",
    "AI": "ey ay", "OSINT": "o sint", "XSS": "eks es es", "IoT": "ay o ti", "2FA": "iki adımlı doğrulama",
}


def speech_text(text: str, lang: str = "tr") -> str:
    out = clean_for_speech(text)
    if lang == "tr":
        for term, say in PRONOUNCE_TR.items():
            out = re.sub(rf"(?<!\w){re.escape(term)}(?!\w)", say, out)
    return out


def _norm(tok: str) -> str:
    return re.sub(r"[^\wçğıöşü]", "", tok.lower())


def align_script_words(script: str, heard: list["Word"]) -> list["Word"]:
    import difflib
    script_tokens = clean_for_speech(script).split()
    if not heard or not script_tokens:
        return heard
    sm = difflib.SequenceMatcher(a=[_norm(t) for t in script_tokens], b=[_norm(w.text) for w in heard], autojunk=False)
    out: list[Word] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            out += [Word(script_tokens[i1 + k], heard[j1 + k].start, heard[j1 + k].end) for k in range(i2 - i1)]
        elif i2 > i1:
            if j2 > j1:
                start, end = heard[j1].start, heard[j2 - 1].end
            else:
                start = out[-1].end if out else heard[0].start
                end = heard[j1].start if j1 < len(heard) else start + 0.3 * (i2 - i1)
            step = max(end - start, 0.05 * (i2 - i1)) / (i2 - i1)
            out += [Word(script_tokens[i1 + k], start + k * step, start + (k + 1) * step) for k in range(i2 - i1)]
    return out


def wav_duration(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def synthesize(text: str, out_path: Path, voice_dir: Path, voice: str) -> float:
    model = Path(voice_dir) / f"{voice}.onnx"
    if not model.exists():
        raise VoiceError(f"Piper voice {voice} not found in {voice_dir}")
    from piper import PiperVoice
    with _lock:
        v = _voice_cache.get(str(model)) or PiperVoice.load(str(model))
        _voice_cache[str(model)] = v
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as wf:
            v.synthesize_wav(speech_text(text, "tr" if voice.startswith("tr_") else "en"), wf)
    return wav_duration(out_path)


def concat_wavs(parts: list[tuple[Path, float]], out_path: Path) -> float:
    params = None
    frames = []
    for path, pad in parts:
        with wave.open(str(path)) as w:
            params = params or w.getparams()
            frames.append(w.readframes(w.getnframes()))
            frames.append(b"\x00" * int(pad * w.getframerate()) * w.getsampwidth() * w.getnchannels())
    if params is None:
        raise VoiceError("no audio parts")
    with wave.open(str(out_path), "wb") as w:
        w.setparams(params)
        for fr in frames:
            w.writeframes(fr)
    return wav_duration(out_path)


@dataclass
class Word:
    text: str
    start: float
    end: float


def load_audio_16k(path: Path):
    import subprocess

    import numpy as np

    from .system import find_ffmpeg
    exe = find_ffmpeg()
    if not exe:
        raise VoiceError("ffmpeg not found")
    r = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-i", str(path), "-f", "f32le", "-ac", "1",
                        "-ar", "16000", "-"], capture_output=True)
    if r.returncode != 0:
        raise VoiceError(f"audio decode failed: {r.stderr[-300:]!r}")
    return np.frombuffer(r.stdout, dtype=np.float32)


def transcribe(path: Path, model_name: str = "small", device: str = "cpu", language: str | None = "tr") -> list[Word]:
    from faster_whisper import WhisperModel
    key = (model_name, device)
    with _lock:
        m = _whisper_cache.get(key)
        if m is None:
            m = WhisperModel(model_name, device=device, compute_type="int8" if device == "cpu" else "float16")
            _whisper_cache[key] = m
    segments, _ = m.transcribe(load_audio_16k(path), language=language, word_timestamps=True, vad_filter=False)
    return [Word(w.word.strip(), float(w.start), float(w.end)) for s in segments for w in (s.words or []) if w.word.strip()]


def _ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def words_to_srt(words: list[Word], max_words: int = 5, max_chars: int = 28) -> str:
    cues, cur = [], []
    for w in words:
        if cur and (len(cur) >= max_words or len(" ".join(x.text for x in cur + [w])) > max_chars
                    or re.search(r"[.!?…]$", cur[-1].text)):
            cues.append(cur)
            cur = []
        cur.append(w)
    if cur:
        cues.append(cur)
    out = []
    for i, c in enumerate(cues, 1):
        out.append(f"{i}\n{_ts(c[0].start)} --> {_ts(max(c[-1].end, c[0].start + 0.3))}\n{' '.join(x.text for x in c)}\n")
    return "\n".join(out)
