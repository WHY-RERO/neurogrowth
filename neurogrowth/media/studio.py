from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from ..storage.db import Database
from . import compose, video, voice
from .comfy import ComfyClient, ComfyError, STYLES, build_prompt
from .system import gpu_has_room

TERMINAL_LINES = {
    "kali_linux": ["# Yalnızca izinli hedefler! scanme.nmap.org, Nmap ekibinin test sunucusudur",
                   "nmap -sV scanme.nmap.org"],
    "penetration_testing": ["# Kapsam ve yazılı izin olmadan tarama yapma", "nmap -sV -p 22,80,443 scanme.nmap.org"],
    "security_tools": ["# Açık portları kendi makinende kontrol et", "ss -tulpn"],
    "linux": ["# SSH ayarlarını gözden geçir", "sudo grep -E 'PermitRootLogin|PasswordAuthentication' /etc/ssh/sshd_config",
              "sudo ufw status verbose"],
    "python": ["# Kendi bilgisayarında açık port kontrolü", "python3 -c \"import socket; s=socket.socket(); "
               "print(s.connect_ex(('127.0.0.1', 22)))\""],
    "vulnerabilities": ["# Önce güncelle: en etkili savunma", "sudo apt update && apt list --upgradable"],
    "malware_analysis": ["# Şüpheli dosyanın özetini al, çalıştırma!", "sha256sum supheli_dosya.bin"],
}
CTA = "Kaydet, paylaş ve daha fazlası için takip et."
MIN_S, MAX_S = 15.0, 58.0


def key_phrase(text: str, max_words: int = 6) -> str:
    first = re.split(r"[,;:.!?](?=\s|$)", text.strip(), maxsplit=1)[0]
    words = first.split()
    if len(words) < 3:
        words = re.sub(r"[,;:]", "", text).split()
    return " ".join(words[:max_words]) + ("…" if len(words) > max_words else "")



_TIMESTAMP = r"\(?\[?\s*\d{1,2}(?::\d{2})?\s*[-–—]\s*\d{1,2}(?::\d{2})?\s*(?:sn|saniye|s|sec)?\.?\s*\]?\)?\s*[:\-–—]?\s*"
_DIRECTION = re.compile(r"\b(ekranda|ekrana|görsel(?:de|i)?|kamera|arka ?planda|altyaz[ıi]|metin olarak|"
                        r"belirir|görünür|gösterilir|on screen|appears|cut to|b-roll)\b", re.IGNORECASE)


def clean_beat(text: str) -> str:
    t = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text)
    t = re.sub(rf"^\s*{_TIMESTAMP}", "", t.strip(), flags=re.IGNORECASE)
    t = re.sub(r"^\s*(?:(?:slayt|slide|sahne|scene|ad[ıi]m|step)\s*\d+|\d+[.)])\s*[-–—:.)]?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^\s*(?:anlat[ıi]c[ıi]|ses|seslendirme|voice ?over|vo|narrator|hook|kapan[ıi]ş|cta)\s*:\s*", "", t,
               flags=re.IGNORECASE)
    sentences = [x for x in re.split(r"(?<=[.!?…])\s+", t.strip()) if x]
    kept = [x for x in sentences if not _DIRECTION.search(x)]
    return re.sub(r"\s{2,}", " ", " ".join(kept)).strip()


def clean_beats(beats: list[str] | None) -> list[str]:
    return [c for c in (clean_beat(b) for b in (beats or []) if b) if c]


def split_beat(text: str) -> tuple[str, list[str]]:
    t = re.sub(r"^\s*(?:(?:slayt|slide|ad[ıi]m|step|sahne|scene)\s*\d+|\d+[.)])\s*[-–—:.)]?\s*", "", text.strip(),
               flags=re.IGNORECASE)
    head, sep, body = t.partition(": ")
    if not sep or len(head.split()) > 8:
        if len(t.split()) <= 10 and len(re.findall(r"[.!?…](?=\s|$)", t)) <= 1:
            return t, []
        head, body = key_phrase(t), t
    sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", body.strip()) if x.strip()]
    return head.strip(" -–—"), sentences[:3]


class MediaStudio:
    def __init__(self, settings: Any, db: Database, comfy: ComfyClient | None = None):
        self.settings = settings
        self.db = db
        self.voice_dir = Path(settings.tools_dir) / "piper-voices"
        self.comfy = comfy or ComfyClient(settings.comfy_url, Path(settings.tools_dir), settings.comfy_checkpoint,
                                          steps=settings.comfy_steps)
        self.comfy_failures: list[str] = []
        self._seed_key: Any = "default"
        self.handle = "@neurogrowth"

    def _record(self, kind: str, path: Path, post_id: int | None, job_id: int | None = None, **kw: Any) -> int:
        img_w = img_h = None
        if kind in ("image", "slide", "cover"):
            with Image.open(path) as im:
                img_w, img_h = im.size
        return self.db.insert("media_assets", created_at=time.time(), post_id=post_id, job_id=job_id, kind=kind,
                              path=str(path), width=kw.pop("width", img_w), height=kw.pop("height", img_h),
                              duration_s=kw.pop("duration_s", None), model=kw.pop("model", None),
                              prompt=kw.pop("prompt", None), params_json=kw.pop("params", {}), meta_json=kw)

    def _seed(self, *parts: Any) -> int:
        return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)

    def comfy_usable(self) -> bool:
        s = self.settings
        ckpt = Path(s.tools_dir) / "models" / "checkpoints" / s.comfy_checkpoint
        return self.comfy.installed and ckpt.exists() and (self.comfy.alive() or gpu_has_room(s.gpu_min_free_mb))

    def background(self, topic: str, style: str, aspect: str, seed: int, extra: str = "") -> tuple[Image.Image, dict]:
        prompt = build_prompt(topic, style, extra)
        if self.comfy_usable():
            try:
                self.comfy.ensure_running()
                img = self.comfy.txt2img(prompt, aspect, seed=seed)
                return img, {"model": self.settings.comfy_checkpoint, "prompt": prompt, "seed": seed, "engine": "comfyui"}
            except (ComfyError, OSError) as exc:
                self.comfy_failures.append(str(exc)[:300])
                self.db.log("warning", "media", f"ComfyUI unavailable, procedural background used: {exc}")
        w, h = compose.SIZES[aspect]
        return (compose.procedural_background(w, h, seed, style),
                {"model": "procedural", "prompt": None, "seed": seed, "engine": "pillow"})

    def variation(self, image: Image.Image, topic: str, style: str, seed: int) -> tuple[Image.Image, dict]:
        prompt = build_prompt(topic, style)
        if self.comfy_usable():
            try:
                self.comfy.ensure_running()
                return self.comfy.img2img(image, prompt, seed=seed), {"model": self.settings.comfy_checkpoint,
                                                                      "prompt": prompt, "seed": seed, "engine": "comfyui-img2img"}
            except (ComfyError, OSError) as exc:
                self.comfy_failures.append(str(exc)[:300])
        return ImageOps.mirror(image), {"model": "pillow-mirror", "prompt": None, "seed": seed, "engine": "pillow"}

    @staticmethod
    def style_for(plan: dict[str, Any]) -> str:
        if plan.get("visual_style") in STYLES:
            return plan["visual_style"]
        names = sorted(STYLES)
        return names[int(hashlib.md5(str(plan.get("topic")).encode()).hexdigest(), 16) % len(names)]

    def voice_for(self, plan: dict[str, Any]) -> str:
        return self.settings.tts_voice_en if plan.get("language") == "en" else self.settings.tts_voice_tr

    def produce(self, post: dict[str, Any], job_id: int | None = None) -> dict[str, Any]:
        plan = post["plan"]
        content = dict(plan.get("content") or {})
        content["script_beats"] = clean_beats(content.get("script_beats"))
        self._seed_key = post["id"] if post.get("id") is not None else f"job{job_id}"
        out_dir = Path(self.settings.media_dir) / (f"post_{post['id']}" if post.get("id") is not None else f"job_{job_id}")
        out_dir.mkdir(parents=True, exist_ok=True)
        style = self.style_for(plan)
        mt = post["media_type"]
        if mt == "REELS":
            result = self.make_reel(post["id"], plan, content, style, out_dir, job_id)
        elif mt == "CAROUSEL":
            result = self.make_carousel(post["id"], plan, content, style, out_dir, job_id)
        else:
            result = self.make_single(post["id"], plan, content, style, out_dir, "9:16" if mt == "STORIES" else "4:5", job_id)
        result.update({"visual_style": style, "media_type": mt, "produced_at": time.time()})
        return result

    def make_single(self, post_id, plan, content, style, out_dir: Path, aspect: str, job_id=None) -> dict[str, Any]:
        bg, meta = self.background(plan["topic"], style, aspect, self._seed(self._seed_key, "single"))
        beats = content.get("script_beats") or []
        img = compose.slide(bg, content.get("title") or plan["topic"], beats[1:4], 1, 1, size=aspect, handle=self.handle) if aspect == "4:5" \
            else compose.cover(bg, content.get("hook_line") or content.get("title", ""), content.get("title", ""), "9:16", handle=self.handle)
        path = out_dir / f"image_{aspect.replace(':', 'x')}.png"
        img.save(path)
        self._record("image", path, post_id, job_id, model=meta["model"], prompt=meta["prompt"], params=meta, aspect=aspect)
        return {"kind": "image", "files": [str(path)], "background": meta}

    def make_carousel(self, post_id, plan, content, style, out_dir: Path, job_id=None) -> dict[str, Any]:
        bg, meta = self.background(plan["topic"], style, "4:5", self._seed(self._seed_key, "carousel"))
        beats = [b for b in (content.get("script_beats") or []) if b][:5]
        slides = [compose.cover(bg, content.get("title") or plan["topic"], content.get("hook_line", ""), "4:5", handle=self.handle)]
        total = len(beats) + 2
        for i, beat in enumerate(beats, 2):
            alt = bg if i % 2 == 0 else ImageOps.mirror(bg)
            heading, pts = split_beat(beat)
            slides.append(compose.slide(alt, heading, pts, i, total, handle=self.handle))
        slides.append(compose.slide(bg, "Bu içerik işine yaradı mı?", [CTA, "Yalnızca izinli sistemlerde uygula."],
                                    total, total, handle=self.handle))
        files = []
        for i, im in enumerate(slides, 1):
            p = out_dir / f"slide_{i:02d}.png"
            im.save(p)
            self._record("slide", p, post_id, job_id, model=meta["model"], prompt=meta["prompt"], params=meta, index=i)
            files.append(str(p))
        return {"kind": "carousel", "files": files, "background": meta}

    def make_reel(self, post_id, plan, content, style, out_dir: Path, job_id=None) -> dict[str, Any]:
        voice_name = self.voice_for(plan)
        beats = [b for b in (content.get("script_beats") or []) if b]
        hook = content.get("hook_line") or (beats[0] if beats else plan["topic"])
        body = [b for b in beats if b != hook][:5]
        bg_a, meta_a = self.background(plan["topic"], style, "9:16", self._seed(self._seed_key, "reel-a"))
        bg_b, meta_b = self.variation(bg_a, plan["topic"], style, self._seed(self._seed_key, "reel-b"))
        work = Path(tempfile.mkdtemp(prefix=f"reel_{self._seed_key}_"))
        try:
            scene_specs: list[dict[str, Any]] = [{"say": hook, "img": compose.cover(bg_a, hook, content.get("title", ""), "9:16", handle=self.handle)}]
            for i, beat in enumerate(body):
                short = key_phrase(beat)
                scene_specs.append({"say": beat, "img": compose.cover(bg_b if i % 2 else bg_a, short, "", "9:16", handle=self.handle)})
            if plan["topic"] in TERMINAL_LINES:
                scene_specs.insert(min(2, len(scene_specs)), {"say": "Terminalde bu komutu inceleyelim. Yalnızca izinli "
                                                              "sistemlerde dene.", "terminal": TERMINAL_LINES[plan["topic"]]})
            scene_specs.append({"say": CTA, "img": compose.cover(bg_a, "Kaydet • Paylaş • Takip et", content.get("title", ""), "9:16", handle=self.handle)})

            parts, total = [], 0.0
            for i, sp in enumerate(scene_specs):
                wav = work / f"say_{i:02d}.wav"
                dur = voice.synthesize(sp["say"], wav, self.voice_dir, voice_name)
                sp["wav"], sp["dur"] = wav, dur + 0.35
                total += sp["dur"]
            while total > MAX_S and len(scene_specs) > 3:
                drop = scene_specs.pop(len(scene_specs) // 2)
                total -= drop["dur"]
            if total < MIN_S:
                scene_specs[-1]["dur"] += MIN_S - total
                total = MIN_S
            parts = [(sp["wav"], sp["dur"] - voice.wav_duration(sp["wav"])) for sp in scene_specs]
            narration = work / "narration.wav"
            voice.concat_wavs(parts, narration)

            scenes = []
            for i, sp in enumerate(scene_specs):
                if "terminal" in sp:
                    fdir = work / f"term_{i:02d}"
                    fdir.mkdir()
                    for k, frame in enumerate(compose.terminal_frames(sp["terminal"], "9:16", title="kali@lab: ~",
                                                                         duration_s=sp["dur"])):
                        frame.save(fdir / f"frame_{k:05d}.png")
                    scenes.append(video.Scene(duration=sp["dur"], frames_dir=fdir))
                else:
                    p = work / f"still_{i:02d}.png"
                    sp["img"].save(p)
                    scenes.append(video.Scene(duration=sp["dur"], image=p))

            sub_source = f"whisper:{self.settings.whisper_model}"
            try:
                heard = voice.transcribe(narration, self.settings.whisper_model, self.settings.whisper_device,
                                         language="en" if plan.get("language") == "en" else "tr")
                script = " ".join(sp["say"] for sp in scene_specs)
                srt = voice.words_to_srt(voice.align_script_words(script, heard))
            except Exception as exc:
                self.db.log("warning", "media", f"Whisper unavailable, script-timed subtitles used: {exc}")
                srt, t = [], 0.0
                for i, sp in enumerate(scene_specs, 1):
                    srt.append(f"{i}\n{voice._ts(t)} --> {voice._ts(t + sp['dur'] - 0.3)}\n{voice.clean_for_speech(sp['say'])[:80]}\n")
                    t += sp["dur"]
                srt, sub_source = "\n".join(srt), "script_timing"

            final = out_dir / "reel.mp4"
            info = video.assemble(scenes, narration, srt, final, work / "assemble")
            cover_path = out_dir / "cover.png"
            scene_specs[0]["img"].save(cover_path)
            srt_path = out_dir / "reel.srt"
            srt_path.write_text(srt, encoding="utf-8")
            shutil.copy(narration, out_dir / "narration.wav")
            self._record("cover", cover_path, post_id, job_id, model=meta_a["model"], prompt=meta_a["prompt"], params=meta_a)
            self._record("subtitle", srt_path, post_id, job_id, model=sub_source)
            self._record("audio", out_dir / "narration.wav", post_id, job_id, model=f"piper:{voice_name}",
                         duration_s=voice.wav_duration(out_dir / "narration.wav"))
            self._record("video", final, post_id, job_id, model="ffmpeg", width=info["width"], height=info["height"],
                         duration_s=info["duration"], params={"backgrounds": [meta_a, meta_b], "scenes": len(scenes)},
                         voice=voice_name, subtitles=sub_source)
            return {"kind": "reel", "files": [str(final), str(cover_path), str(srt_path)], "video": info,
                    "voice": f"piper:{voice_name}", "subtitles": sub_source, "background": meta_a,
                    "duration_s": info["duration"], "scenes": len(scenes)}
        finally:
            shutil.rmtree(work, ignore_errors=True)


def summarize_assets(db: Database, post_id: int) -> list[dict[str, Any]]:
    return db.all("SELECT id, kind, path, width, height, duration_s, model, prompt, created_at FROM media_assets "
                  "WHERE post_id=? ORDER BY id", (post_id,))


def as_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
