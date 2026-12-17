from __future__ import annotations

import io
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

GEN_SIZES = {"1:1": (1024, 1024), "4:5": (896, 1152), "9:16": (768, 1344)}
NEGATIVE = ("text, letters, words, watermark, logo, signature, blurry, lowres, jpeg artifacts, deformed, "
            "ugly, nsfw, person face closeup")
STYLES = {
    "cyber_neon": "dark navy cyberpunk technology background, glowing cyan and violet neon circuitry, depth of field, "
                  "cinematic lighting, highly detailed, 8k",
    "blueprint": "technical blueprint style illustration, white and cyan lines on deep blue, isometric network "
                 "diagram, clean, minimal",
    "minimal_tech": "minimal flat vector illustration, soft gradient, modern tech, clean composition, lots of "
                    "negative space",
    "isometric": "isometric 3d render of servers and network devices, soft studio lighting, pastel cyan and "
                 "purple palette, high detail",
}
TOPIC_SUBJECTS = {
    "ethical_hacking": "a shield with a padlock protecting a laptop",
    "kali_linux": "a glowing terminal window on a dark desk with abstract network lines",
    "penetration_testing": "a network map with highlighted entry points",
    "python": "abstract python snake made of code glyphs",
    "linux": "penguin silhouette made of circuit lines next to a terminal",
    "ai_security": "a neural network brain inside a protective shield",
    "vulnerabilities": "a cracked digital lock with warning light",
    "attack_analysis": "security operations center screens with world map and threat arcs",
    "malware_analysis": "a quarantined glowing virus particle under a microscope lens, digital",
    "security_tools": "a toolbox of glowing digital instruments",
    "security_news": "breaking news style digital globe with data streams",
}


class ComfyError(RuntimeError):
    pass


def build_prompt(topic: str, style: str, extra: str = "") -> str:
    subject = TOPIC_SUBJECTS.get(topic, "abstract cybersecurity concept")
    return f"{subject}, {extra + ', ' if extra else ''}{STYLES.get(style, STYLES['cyber_neon'])}"


def txt2img_workflow(prompt: str, negative: str, ckpt: str, width: int, height: int, seed: int, steps: int) -> dict:
    return {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["4", 1]}},
        "3": {"class_type": "KSampler", "inputs": {"seed": seed, "steps": steps, "cfg": 6.5, "sampler_name": "dpmpp_2m",
                                                   "scheduler": "karras", "denoise": 1.0, "model": ["4", 0],
                                                   "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "neurogrowth", "images": ["8", 0]}},
    }


def img2img_workflow(prompt: str, negative: str, ckpt: str, image_name: str, seed: int, steps: int,
                     denoise: float) -> dict:
    wf = txt2img_workflow(prompt, negative, ckpt, 8, 8, seed, steps)
    wf["10"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
    wf["11"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["4", 2]}}
    wf["3"]["inputs"].update({"latent_image": ["11", 0], "denoise": denoise})
    del wf["5"]
    return wf


class ComfyClient:
    def __init__(self, base_url: str, tools_dir: Path, checkpoint: str, steps: int = 25,
                 http: httpx.Client | None = None):
        self.base = base_url.rstrip("/")
        self.tools = Path(tools_dir)
        self.checkpoint = checkpoint
        self.steps = steps
        self.http = http or httpx.Client(timeout=30)
        self._proc: subprocess.Popen | None = None

    @property
    def installed(self) -> bool:
        return (self.tools / "ComfyUI" / "main.py").exists()

    def alive(self) -> bool:
        try:
            return self.http.get(f"{self.base}/system_stats", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False

    def system_stats(self) -> dict[str, Any] | None:
        try:
            return self.http.get(f"{self.base}/system_stats", timeout=5).json()
        except (httpx.HTTPError, ValueError):
            return None

    def _write_model_paths(self) -> None:
        cfg = self.tools / "ComfyUI" / "extra_model_paths.yaml"
        models = (self.tools / "models").as_posix()
        cfg.write_text(f"neurogrowth:\n    base_path: {models}\n    checkpoints: checkpoints\n    loras: loras\n",
                       encoding="utf-8")

    def ensure_running(self, wait_s: float = 240) -> None:
        if self.alive():
            return
        if not self.installed:
            raise ComfyError("ComfyUI is not installed in the tools folder")
        self._write_model_paths()
        root = self.tools / "ComfyUI"
        py = root / ".venv" / "Scripts" / "python.exe"
        port = self.base.rsplit(":", 1)[-1]
        log = open(self.tools / "comfyui.log", "ab")
        self._proc = subprocess.Popen([str(py), "main.py", "--listen", "127.0.0.1", "--port", port,
                                       "--disable-auto-launch"], cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        deadline = time.time() + wait_s
        while time.time() < deadline:
            if self.alive():
                return
            if self._proc.poll() is not None:
                raise ComfyError(f"ComfyUI exited with code {self._proc.returncode}; see comfyui.log")
            time.sleep(2)
        raise ComfyError("ComfyUI did not start in time")

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()

    def _run(self, workflow: dict, timeout_s: float = 600) -> Image.Image:
        r = self.http.post(f"{self.base}/prompt", json={"prompt": workflow, "client_id": uuid.uuid4().hex})
        if r.status_code != 200:
            raise ComfyError(f"ComfyUI rejected workflow: {r.text[:300]}")
        pid = r.json()["prompt_id"]
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            hist = self.http.get(f"{self.base}/history/{pid}").json()
            if pid in hist:
                entry = hist[pid]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise ComfyError(f"ComfyUI error: {str(status.get('messages'))[:300]}")
                for out in entry.get("outputs", {}).values():
                    for im in out.get("images", []):
                        data = self.http.get(f"{self.base}/view", params={"filename": im["filename"],
                                             "subfolder": im.get("subfolder", ""), "type": im.get("type", "output")}).content
                        return Image.open(io.BytesIO(data)).convert("RGB")
                raise ComfyError("ComfyUI finished without an image")
            time.sleep(1.0)
        raise ComfyError("ComfyUI generation timed out")

    def txt2img(self, prompt: str, aspect: str = "1:1", seed: int = 0, negative: str = NEGATIVE) -> Image.Image:
        w, h = GEN_SIZES[aspect]
        return self._run(txt2img_workflow(prompt, negative, self.checkpoint, w, h, seed, self.steps))

    def img2img(self, image: Image.Image, prompt: str, seed: int = 0, denoise: float = 0.55,
                negative: str = NEGATIVE) -> Image.Image:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        name = f"ng_{uuid.uuid4().hex[:10]}.png"
        r = self.http.post(f"{self.base}/upload/image", files={"image": (name, buf.getvalue(), "image/png")},
                           data={"overwrite": "true"})
        if r.status_code != 200:
            raise ComfyError(f"upload failed: {r.text[:200]}")
        return self._run(img2img_workflow(prompt, negative, self.checkpoint, r.json()["name"], seed, self.steps, denoise))
