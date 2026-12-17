import json

import pytest
from PIL import Image

from neurogrowth.agents.media import QualityAgent, ReviewAgent
from neurogrowth.media import compose, voice
from neurogrowth.media.comfy import img2img_workflow, txt2img_workflow
from neurogrowth.media.studio import MediaStudio, key_phrase
from neurogrowth.media.system import find_ffmpeg

CONTENT = {"title": "Nmap ile güvenli port taraması", "hook_line": "Ağındaki açık kapıları biliyor musun?",
           "script_beats": ["Ağındaki açık kapıları biliyor musun?",
                            "Nmap, bir ağdaki açık portları ve servisleri bulan ücretsiz bir araçtır.",
                            "Sadece kendi sistemlerinde ya da yazılı iznin olan hedeflerde kullan.",
                            "Gereksiz açık portları kapatmak saldırı yüzeyini küçültür."],
           "technical_claims": ["Nmap açık kaynaklıdır", "-sV servis sürümlerini tespit eder"]}


@pytest.mark.parametrize("aspect", ["1:1", "4:5", "9:16"])
def test_compose_outputs_instagram_sizes(aspect):
    bg = compose.procedural_background(640, 640, seed=1)
    assert compose.cover(bg, "Başlık", "alt başlık", aspect).size == compose.SIZES[aspect]
    assert compose.slide(bg, "Başlık", ["bir", "iki"], 1, 3, size=aspect).size == compose.SIZES[aspect]


def test_procedural_background_is_deterministic():
    a = compose.procedural_background(200, 300, seed=5).tobytes()
    assert a == compose.procedural_background(200, 300, seed=5).tobytes()
    assert a != compose.procedural_background(200, 300, seed=6).tobytes()


def test_terminal_animation_finishes_typing_within_scene():
    lines = ["# Yalnızca izinli hedefler! scanme.nmap.org, Nmap ekibinin test sunucusudur", "nmap -sV scanme.nmap.org"]
    frames = list(compose.terminal_frames(lines, size="9:16", fps=10, duration_s=3.0))
    assert len(frames) == 30


def test_subtitles_never_cross_a_sentence():
    words = [voice.Word(t, i * 0.4, i * 0.4 + 0.35) for i, t in enumerate("biliyor musun? Nmap bir araç.".split())]
    cues = [c.split("\n")[2] for c in voice.words_to_srt(words).strip().split("\n\n")]
    assert cues == ["biliyor musun?", "Nmap bir araç."]


def test_alignment_keeps_script_spelling_with_heard_timing():
    heard = [voice.Word("En-map", 0.0, 0.5), voice.Word("harika", 0.5, 1.0)]
    out = voice.align_script_words("Nmap harika", heard)
    assert [w.text for w in out] == ["Nmap", "harika"] and out[1].start == 0.5


def test_speech_text_strips_hashtags_and_fixes_pronunciation():
    assert voice.speech_text("Nmap öğren #siberguvenlik https://x.org 🔥") == "En-map öğren"


def test_key_phrase_is_short_and_keeps_domains():
    assert key_phrase("scanme.nmap.org sunucusunu tara, sonra sonuçları incele") == "scanme.nmap.org sunucusunu tara"
    assert len(key_phrase("bir iki üç dört beş altı yedi sekiz").split()) == 6


def test_comfy_workflows_are_wired():
    wf = txt2img_workflow("p", "n", "m.safetensors", 896, 1152, 1, 20)
    assert wf["3"]["inputs"]["latent_image"] == ["5", 0] and wf["5"]["inputs"]["height"] == 1152
    i2i = img2img_workflow("p", "n", "m.safetensors", "x.png", 1, 20, 0.5)
    assert "5" not in i2i and i2i["3"]["inputs"]["latent_image"] == ["11", 0] and i2i["3"]["inputs"]["denoise"] == 0.5


def _post(rt, caption, media_type="IMAGE"):
    plan = {"topic": "linux", "media_type": media_type, "content": CONTENT}
    return rt.db.insert("posts", created_at=0, status="draft", media_type=media_type, topic="linux", plan_json=plan,
                        caption=caption, script="")


def test_review_rejects_unsafe_text_and_asks_owner(rt):
    pid = _post(rt, "Instagram hack yöntemi: birinin telefonuna sız")
    assert ReviewAgent(rt).review_content({"post_id": pid})["approved"] is False
    assert rt.db.one("SELECT status FROM posts WHERE id=?", (pid,))["status"] == "rejected"
    assert rt.db.scalar("SELECT COUNT(*) FROM approvals WHERE action='content_flagged'") == 1


def test_review_passes_safe_text_to_publish(rt):
    pid = _post(rt, "Linux güncellemelerini düzenli yap. Yalnızca izinli sistemlerde dene.")
    assert ReviewAgent(rt).review_content({"post_id": pid})["approved"] is True
    assert rt.db.scalar("SELECT COUNT(*) FROM tasks WHERE agent='account' AND kind='publish'") == 1


def test_quality_agent_measures_files(tmp_path):
    good = tmp_path / "good.png"
    compose.slide(compose.procedural_background(400, 500, 1), "Başlık", ["a"], 1, 1).save(good)
    flat = tmp_path / "flat.png"
    Image.new("RGB", (1080, 1350), (10, 10, 10)).save(flat)
    assert QualityAgent.check_image(good, (1080, 1350)) == []
    assert any("düz renk" in i for i in QualityAgent.check_image(flat, (1080, 1350)))
    assert any("boyut" in i for i in QualityAgent.check_image(good, (1080, 1920)))


def _studio(settings, rt):
    st = MediaStudio(settings, rt.db)
    st.comfy_usable = lambda: False
    return st


def test_carousel_files_are_recorded(settings, rt):
    r = _studio(settings, rt).produce({"id": None, "media_type": "CAROUSEL",
                                       "plan": {"topic": "linux", "content": CONTENT}}, job_id=1)
    assert len(r["files"]) == len(CONTENT["script_beats"]) + 2
    assert all(Image.open(f).size == (1080, 1350) for f in r["files"])
    rows = rt.db.all("SELECT kind, model FROM media_assets WHERE job_id=1")
    assert len(rows) == len(r["files"]) and {x["model"] for x in rows} == {"procedural"}


needs_tools = pytest.mark.skipif(
    not find_ffmpeg() or not (__import__("neurogrowth.config", fromlist=["Settings"]).Settings().tools_dir
                              / "piper-voices" / "tr_TR-dfki-medium.onnx").exists(),
    reason="FFmpeg / Piper voice not installed")


@needs_tools
def test_real_reel_render(settings, rt):
    from neurogrowth.config import Settings
    settings.tools_dir = Settings().tools_dir
    st = _studio(settings, rt)
    r = st.produce({"id": None, "media_type": "REELS", "plan": {"topic": "kali_linux", "language": "tr",
                                                              "content": CONTENT}}, job_id=2)
    v = r["video"]
    assert (v["width"], v["height"]) == (1080, 1920) and v["has_audio"] and 15 <= v["duration"] <= 60
    assert QualityAgent.check_video(r["files"][0]) == []
    srt = open(r["files"][2], encoding="utf-8").read()
    assert "Nmap" in srt
    assert json.loads(json.dumps(r, default=str))["kind"] == "reel"


def test_split_beat_keeps_heading_and_points_from_same_beat():
    from neurogrowth.media.studio import split_beat
    head, pts = split_beat("Slayt 2 - İmaj İndirme: Resmi siteden indirin. SHA256 özetini doğrulayın.")
    assert head == "İmaj İndirme"
    assert pts == ["Resmi siteden indirin.", "SHA256 özetini doğrulayın."]
    head, pts = split_beat("Nmap, bir ağdaki açık portları bulur ve servisleri listeler. Sadece izinli sistemlerde kullan.")
    assert len(head.split()) <= 6 and pts[1] == "Sadece izinli sistemlerde kullan."
    assert split_beat("Kali Linux nedir ve neden önemli?") == ("Kali Linux nedir ve neden önemli?", [])


def test_clean_beat_drops_stage_directions_not_narration():
    from neurogrowth.media.studio import clean_beat
    assert clean_beat("0-5 sn Ekranda bir yapay zekâ görseli belirir. 3 adımda modelini koru!") == "3 adımda modelini koru!"
    assert clean_beat("(5-15 sn) Sahne 2: Prompt injection gizli talimattır.") == "Prompt injection gizli talimattır."
    assert clean_beat("[Görsel: kalkan] Anlatıcı: Girdileri filtrele.") == "Girdileri filtrele."
    assert clean_beat("Nmap, scanme.nmap.org üzerinde izinli tarama yapar.") == "Nmap, scanme.nmap.org üzerinde izinli tarama yapar."
