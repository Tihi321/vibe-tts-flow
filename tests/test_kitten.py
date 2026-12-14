import json
import shutil
import sys
import types

import numpy as np
import pytest

from vibetts import kitten, kitten_g2p
from vibetts.tts import SAMPLE_RATE


def test_patch_model_rejects_a_foreign_file():
    with pytest.raises(RuntimeError, match="Re-download Kitten in Settings > Kitten.*not the expected version"):
        kitten.patch_model(bytes(400_000))


@pytest.mark.parametrize("offset_ms, lead_ms", [(-110, 30), (0, 30), (60, 90)])
def test_trim_start_removes_silence_never_speech(offset_ms, lead_ms):
    """Speech that starts before, at and after the end of a 10-frame pause (9 * 600 samples)."""
    rng = np.random.default_rng(1)
    speech = rng.uniform(0.1, 0.5, 24000).astype(np.float32) * rng.choice([-1, 1], 24000)
    silence = np.zeros(9 * 600 + offset_ms * 24, dtype=np.float32)

    out = kitten.trim_start(np.concatenate([silence, speech]).astype(np.float32), 10)

    lead = len(out) - len(speech)
    assert lead_ms - 1 <= lead / 24 <= lead_ms + 5
    assert not out[:lead].any()
    assert np.array_equal(out[lead:], speech.astype(np.float32))


# The entries of misaki's lists and CMUdict that the sentences below use.
GOLD = {
    "close": {"DEFAULT": "klˈOs", "NOUN": "klˈOz", "VERB": "klˈOz"}, "October": "ɑktˈObəɹ",
    "please": "plˈiz", "Reykjavik": "ɹˈAkjəvˌɪk", "she": "ʃi", "we": "wi", "about": "əbˈWt",
    "and": "ænd", "are": "ɑɹ", "art": "ˈɑɹt", "at": "æt", "co-worker": "kˈOwˌɜɹkəɹ",
    "conference": "kˈɑnfəɹəns", "desk": "dˈɛsk", "door": "dˈɔɹ", "edge": "ˈɛʤ", "email": "ˈimˌAl",
    "forty-five": "fˌɔɹɾifˈIv", "four": "fˈɔɹ", "he": "hi", "hundred": "hˈʌndɹəd", "is": "ɪz",
    "it": "ɪt", "known": "nˈOn", "lab": "lˈæb", "meeting": "mˈiɾɪŋ",
    "my": {"DEFAULT": "mI", "None": "mˈI"}, "object": {"DEFAULT": "ˈɑbʤəkt", "VERB": "əbʤˈɛkt"},
    "of": "ʌv", "on": "ˌɔn", "one": "wˈʌn", "page": "pˈAʤ", "pm": "pˌiˈɛm", "re-enter": "ɹiˈɛntəɹ",
    "read": {"ADJ": "ɹˈɛd", "DEFAULT": "ɹˈid", "VBD": "ɹˈɛd", "VBN": "ɹˈɛd", "VBP": "ɹˈɛd"},
    "seven": "sˈɛvən", "six": "sˈɪks", "state": "stˈAt", "that": {"DEFAULT": "ðæt", "DT": "ðˈæt"},
    "thirteenth": "θˌɜɹtˈinθ", "thirty": "θˈɜɹɾi", "this": {"DEFAULT": "ðɪs", "None": "ðˈɪs"},
    "thousand": "θˈWzᵊnd", "three": "θɹˈi", "too": "tˈu", "twenty": "twˈɛnti", "two": "tˈu",
    "use": {"DEFAULT": "jˈuz", "NOUN": "jˈus"}, "used": {"DEFAULT": "jˈuzd", "VBD": "jˈust"},
    "well": "wˈɛl", "yesterday": "jˈɛstəɹdˌA", "you": "ju"}
SILVER = {"books": "bˈʊks", "cats": "kˈæts", "owns": "ˈOnz", "placed": "plˈAst", "tools": "tˈulz"}
CMU = {"krzysztof": "kɹˈistəf", "nakamura": "nɑkɑmˈʊɹə", "siobhan": "ʃˈWbˌɑn"}

# What the kittenml 0.9.9 package (with spaCy) gives for them.
ENGLISH = [
    ("She owns 1,234 books and 7 cats.",
     "ʃˌi ˈOnz wˈʌn θˈWzᵊnd, tˈu hˈʌndɹəd ænd θˈɜɹTifˌɔɹ bˈʊks ænd sˈɛvən kˈæts."),
    ("The meeting is at 3:45pm on 2026-10-13.",
     "ðə mˈiTɪŋ ɪz æt θɹˈi fˌɔɹTifˈIv pˌiˈɛm ˌɔn ɑktˈObəɹ θˌɜɹtˈinθ, twˈɛnti twˈɛntisˌɪks."),
    ("Please read this page; I read it yesterday.",
     "plˈiz ɹˈid ðɪs pˈAʤ; ˌI ɹˈɛd ɪt jˈɛstəɹdˌA."),
    ("I object to the object you placed on my desk.",
     "ˌI əbʤˈɛkt tə ði ˈɑbʤəkt ju plˈAst ˌɔn mI dˈɛsk."),
    ("We used to use the tools that he used.", "wˌi jˈust tə jˈuz ðə tˈulz ðæt hi jˈuzd."),
    ("Close the door; you are too close to the edge.",
     "klˈOz ðə dˈɔɹ; ju ɑɹ tˈu klˈOs tə ði ˈɛʤ."),
    ("Siobhan Nakamura emailed Krzysztof about the Reykjavik conference.",
     "ʃˈWbˌɑn nɑkɑmˈʊɹə ˈimˌAld kɹˈistəf əbˈWt ðə ɹˈAkjəvˌɪk kˈɑnfəɹəns."),
    ("A co-worker re-entered the well-known, state-of-the-art lab.",
     "ɐ kˈOwˌɜɹkəɹ ɹiˈɛntəɹd ðə wˌɛlnˈOn, stˈAtʌvðiˈɑɹt lˈæb."),
]


def write_json(path, data):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_english_phonemes_match_the_package(tmp_path):
    symbols = dict.fromkeys("".join(ps for _, ps in ENGLISH))
    write_json(tmp_path / "vocab.json", {c: i for i, c in enumerate(symbols, 1)})
    write_json(tmp_path / "g2p" / "us_gold.json", GOLD)
    write_json(tmp_path / "g2p" / "us_silver.json", SILVER)
    write_json(tmp_path / "g2p" / "cmu_misaki_us.json", CMU)
    english = kitten_g2p.English(tmp_path / "g2p")
    got = [kitten_g2p.to_phonemes(text, "en", tmp_path, english) for text, _ in ENGLISH]
    assert got == [ps for _, ps in ENGLISH]
    shutil.rmtree(tmp_path / "g2p")  # the data is in the object: a delete cannot break a started read
    assert kitten_g2p.to_phonemes(ENGLISH[0][0], "en", tmp_path, english) == ENGLISH[0][1]


def test_synth_voice_data_split_rate_gain_and_peak(tmp_path, monkeypatch):
    runs = []

    class FakeSession:
        """Every token lasts 2 frames, the closing one 1: a quiet or loud tone and no silence."""
        amplitude = 0.1

        def __init__(self, model, providers=None):
            assert isinstance(model, bytes)

        def run(self, _outputs, feed):
            runs.append(feed)
            durations = np.full(feed["input_ids"].shape[1], 2.0, dtype=np.float32)
            durations[[0, -1]] = 1.0
            t = np.arange(int(durations.sum()) * 600)
            return [np.sin(t * 2 * np.pi * 440 / 24000)[None] * self.amplitude, durations]

    monkeypatch.setitem(sys.modules, "onnxruntime",
                        types.SimpleNamespace(InferenceSession=FakeSession))
    seen, words = [], []  # the English data given to to_phonemes; word models read
    monkeypatch.setattr(kitten_g2p, "to_phonemes",
                        lambda text, lang, model_dir, english=None: seen.append(english) or text)
    monkeypatch.setattr(kitten_g2p, "WordModel", lambda folder: words.append(folder))
    for name, data in (("us_gold", GOLD), ("us_silver", SILVER), ("cmu_misaki_us", CMU)):
        write_json(tmp_path / "g2p" / f"{name}.json", data)
    (tmp_path / "g2p" / "g2p_bart_en_us").mkdir()
    (tmp_path / "kitten_tts_2_mini.onnx").write_bytes(bytes(378_974) + b"/Clip_output_0")
    write_json(tmp_path / "vocab.json", {"a": 43, " ": 16, ".": 4})
    rows = np.repeat(np.arange(510, dtype=np.float32)[:, None], 256, axis=1)
    np.savez(tmp_path / "voices_it.npz", eleanor=rows, luca=rows)
    np.savez(tmp_path / "voices_en.npz", eleanor=rows + 1000)
    engine = kitten.KittenEngine(tmp_path)

    # a shared English name read in Italian: 200 + 1 + 400 symbols, in parts of at most 350
    text = "a" * 199 + ". " + "aaa " * 99 + "aaa."
    audio = engine.synth(text, "kitten:eleanor", 1.0, "it")

    lengths = [feed["input_ids"].shape[1] - 3 for feed in runs]  # without the 3 added tokens
    assert lengths[0] == 200 and len(lengths) == 3 and max(lengths) <= 350
    assert sum(lengths) >= len(text) - 2  # only the spaces at the cuts are gone
    for feed in runs:
        n = feed["input_ids"].shape[1]
        assert feed["input_ids"][0, 0] == 0 and feed["input_ids"][0, -2:].tolist() == [10, 0]
        assert feed["style"].shape == (1, 256) and feed["style"][0, 0] == n - 1  # Italian row
    seconds = sum((2 * (n + 3) - 2) * 0.025 for n in lengths) + 2 * 0.15
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert len(audio) == pytest.approx(seconds * SAMPLE_RATE, abs=10)
    assert np.abs(audio).max() == pytest.approx(0.1 * 10 ** (-8 / 20), rel=0.02)  # eleanor: -8 dB

    # English: the engine hands its own data to to_phonemes, word model read up front
    assert len(engine.synth("aaa.", "kitten:eleanor", 1.0, "en")) > 0
    assert seen[-1] is not None and seen[-1] is engine._english
    assert words == [tmp_path / "g2p" / "g2p_bart_en_us"]

    # a delete after the first read changes nothing: another voice of the pack, English again
    for path in tmp_path.glob("voices_*.npz"):
        path.unlink()
    shutil.rmtree(tmp_path / "g2p")
    FakeSession.amplitude = 0.9
    assert np.abs(engine.synth("aaa.", "luca", 1.0, "it")).max() == pytest.approx(0.99)  # +8 dB
    assert len(engine.synth("aaa.", "kitten:eleanor", 1.0, "en")) > 0

    for voice, lang in (("kitten:luca", "en"), ("kitten:nobody", "it")):
        with pytest.raises(ValueError):
            engine.synth("aaa.", voice, 1.0, lang)
