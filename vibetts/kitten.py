"""Kitten TTS 2 Mini speech engine: multilingual ONNX TTS (15 languages), 24 kHz mono.

The model, voice data and text front end come from KittenML's `kittenml` package (Apache-2.0,
https://github.com/KittenML/KittenTTS) and its model card on Hugging Face. The English
dictionaries are misaki's US gold and silver lists (Apache-2.0, https://github.com/hexgrad/misaki)
and CMUdict (BSD 2-clause, Carnegie Mellon University). Only numpy and onnxruntime are needed;
the package's PyTorch, transformers and spaCy dependencies are not used. VibeTTS downloads the
files itself and checks them against SHA256 below. The model licence is not confirmed: the model
card says Apache-2.0, the project README points to the Stellon Labs Community License.
"""
from __future__ import annotations

import logging
import re
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import KITTEN_PREFIX, KITTEN_VOICES, kitten_voice_ids

log = logging.getLogger(__name__)

SAMPLE_RATE = 24000
REPO = "KittenML/kitten-tts-2-mini"
REVISION = "8e89ae2a718ee4bb893c67d67657e520e6112faf"
_BASE_MODEL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
_BASE_MISAKI = ("https://raw.githubusercontent.com/hexgrad/misaki/"
                "fba1236595f2d2bf21d414ba6e57d25256afada3/misaki/data/")

# (path relative to the model dir, size in bytes) at REVISION
MODEL_FILES: tuple[tuple[str, int], ...] = (
    ("kitten_tts_2_mini.onnx", 82_711_386),
    ("vocab.json", 1_324),
    ("config.json", 18_475),
    ("g2p/cmu_misaki_us.json", 3_418_388),
    ("g2p/g2p_bart_en_us/config.json", 1_257),
    ("g2p/g2p_bart_en_us/model.safetensors", 3_011_692),
    ("g2p/us_gold.json", 3_000_469),
    ("g2p/us_silver.json", 3_099_517),
    ("voices_da.npz", 1_567_468),
    ("voices_de.npz", 6_792_294),
    ("voices_en.npz", 5_747_328),
    ("voices_es.npz", 6_792_300),
    ("voices_fi.npz", 2_612_426),
    ("voices_fr.npz", 4_179_894),
    ("voices_hi.npz", 2_089_954),
    ("voices_it.npz", 6_792_298),
    ("voices_ko.npz", 1_567_476),
    ("voices_nl.npz", 2_612_428),
    ("voices_pt.npz", 6_792_306),
    ("voices_ru.npz", 6_792_308),
    ("voices_sv.npz", 1_567_468),
    ("voices_sw.npz", 2_089_952),
    ("voices_tr.npz", 1_044_986),
)

SHA256: dict[str, str] = {
    "kitten_tts_2_mini.onnx": (
        "fa821c1cdd8f7fbfdbd5d1cae0a767673871d62696b85af7db059a9bd26b42d2"),
    "vocab.json": (
        "b007200ac2a7973ac25c509f8346815076b9d9f33758cb0bfe4de99e2f58f851"),
    "config.json": (
        "fb960637bf495a6cd363044ca4fb5d358cb7eba7fb3eb233c1914455f64e72fa"),
    "g2p/cmu_misaki_us.json": (
        "ae564e1a76df3501058a5ec99d135d016759c9475042fb6c3811374daee1ef04"),
    "g2p/g2p_bart_en_us/config.json": (
        "8deb3537fb29c63cd9f20d75515ae06e4c92f1b6db0703a2d45bca95b33a53a4"),
    "g2p/g2p_bart_en_us/model.safetensors": (
        "dc4a02e62d4fcb4bb4097ecf00db89b8e1a12a549a52ab6adfbba220b80a55c5"),
    "g2p/us_gold.json": (
        "dc414872a49a28ae6c141463d502fd945f3b2fde040484fdc47d00cc4612686f"),
    "g2p/us_silver.json": (
        "de8f67be911bb6c659187b4a65fd966b6a30e56350e0f790d763210b053ac475"),
    "voices_da.npz": (
        "a4d191e87175519bab110aed747ccdb48586455b9c4896aa74c2d269766d8eef"),
    "voices_de.npz": (
        "b33f8c44a7f3968ed53aca31666bed9110d5ab0023a75dc69125f3e3218e9a9d"),
    "voices_en.npz": (
        "5c18573d075f53f6f218c2056dfc84ad10e976e81e23d55e5a7a6adc6e9135a4"),
    "voices_es.npz": (
        "3de943ddab5eeced04a42c732d39152802df01fd94f194181a7bc5bd60d52c3b"),
    "voices_fi.npz": (
        "7764dec2e1e21cae23d623e9b9ccb5d15122f1fbbc582e40fbd57c53e3ce2c73"),
    "voices_fr.npz": (
        "df2f679a9b3b73b6b3cf14003a782804db1a22985f68f3912859598249dcd79e"),
    "voices_hi.npz": (
        "ce6d14445f10b16347daa9385f411d87f8cc73d989f5467c0fd975abdf906329"),
    "voices_it.npz": (
        "1c9d98962dd50e240450d5316a1ad80f32d67f9b2919c9419422359d1c4333d6"),
    "voices_ko.npz": (
        "d3d5295000153ad90f7a321769cd4647b8db42612feaf6e3d6e765f1c35b9daf"),
    "voices_nl.npz": (
        "d1862bfe3554d1c47d22dc44ed943335ba695cbbe6d5324a129365fadf22238d"),
    "voices_pt.npz": (
        "83dc34bca3e2c454548d8d63cda7830aa22748cc1a0643fa5bdac445fe8f4f57"),
    "voices_ru.npz": (
        "f998f1fce7b19a0714c47b99aaaa06c8ab94be13e1dfb3acf8a6a6c2b97a05f2"),
    "voices_sv.npz": (
        "73c6b92a0be1c970bd0334b0099a57354057930c40911d17c6dfc0347c6b1cba"),
    "voices_sw.npz": (
        "809450b8dc88cae0e042ad935c1e5751b9a2448a2251c51f29285cc6d3f46e09"),
    "voices_tr.npz": (
        "d2af4c7636381c26ad3252002021cbacef130b401e45ed5d4ee079f901b61920"),
}

# Where each file comes from: the model files at REVISION, the two misaki lists from GitHub.
FILE_URLS: dict[str, str] = {
    rel: (_BASE_MISAKI + rel.removeprefix("g2p/") if rel in ("g2p/us_gold.json", "g2p/us_silver.json")
          else _BASE_MODEL + rel)
    for rel, _ in MODEL_FILES
}

DOWNLOAD_BYTES = sum(size for _, size in MODEL_FILES)  # 154,303,394


def models_present(model_dir: Path) -> bool:
    """True when every model file exists with the expected size."""
    base = Path(model_dir)
    for rel, size in MODEL_FILES:
        try:
            if (base / rel).stat().st_size != size:
                return False
        except OSError:
            return False
    return True


# ---------------------------------------------------------------- the model file, patched

_PAUSE_FRAMES = 10  # the model fills a longer opening pause with noise
_DURATIONS = b"/Clip_output_0"  # tensor with the length of every token, in frames
_RENAMED = b"/Clip_output_R"
_DURATIONS_AT = 378_974  # where the node that makes it is named, in this exact file


def _varint(n: int) -> bytes:
    out = b""
    while n > 127:
        out += bytes([n & 127 | 128])
        n >>= 7
    return out + bytes([n])


def _field(number: int, data: bytes) -> bytes:
    """One length-delimited protobuf field."""
    return _varint(number << 3 | 2) + _varint(len(data)) + data


def _node(op: str, inputs: list[bytes], output: bytes, axis: int | None = None) -> bytes:
    body = b"".join(_field(1, i) for i in inputs) + _field(2, output)
    body += _field(3, b"vt_" + output) + _field(4, op.encode())
    if axis is not None:  # AttributeProto: name, i, type = INT
        body += _field(5, _field(1, b"axis") + _varint(3 << 3) + _varint(axis)
                       + _varint(20 << 3) + _varint(2))
    return _field(1, body)


def _constant(name: bytes, onnx_type: int, data: bytes) -> bytes:
    """A one-element tensor (type 7 = int64, 1 = float)."""
    return _field(5, _varint(1 << 3) + _varint(1) + _varint(2 << 3) + _varint(onnx_type)
                  + _field(8, name) + _field(9, data))


REDOWNLOAD_KITTEN = "Re-download Kitten in Settings > Kitten"  # starts the message: the pill cuts it


def patch_model(data: bytes) -> bytes:
    """The ONNX file with the first duration (the opening pause) capped at 10 frames.

    The node that makes the durations gets a new output name of the same length, and extra nodes
    that put the capped tensor back under the old name are appended: protobuf merges a second
    graph field into the first, so the `onnx` package is not needed.
    """
    end = _DURATIONS_AT + len(_DURATIONS)
    if data[_DURATIONS_AT:end] != _DURATIONS:
        raise RuntimeError(f"{REDOWNLOAD_KITTEN}: the model file is not the expected version, "
                           "delete it first")
    graph = (
        _node("Slice", [_RENAMED, b"vt_zero", b"vt_one", b"vt_zero"], b"vt_first")
        + _node("Min", [b"vt_first", b"vt_cap"], b"vt_capped")
        + _node("Slice", [_RENAMED, b"vt_one", b"vt_end", b"vt_zero"], b"vt_rest")
        + _node("Concat", [b"vt_capped", b"vt_rest"], _DURATIONS, axis=0)
        + _constant(b"vt_zero", 7, struct.pack("<q", 0))
        + _constant(b"vt_one", 7, struct.pack("<q", 1))
        + _constant(b"vt_end", 7, struct.pack("<q", 2 ** 62))
        + _constant(b"vt_cap", 1, struct.pack("<f", _PAUSE_FRAMES)))
    return data[:_DURATIONS_AT] + _RENAMED + data[end:] + _field(7, graph)


# ---------------------------------------------------------------- audio clean-up

_FRAME = 600             # samples per duration frame (25 ms)
_KEEP = 720              # 30 ms kept before the first sound
_GAP = 3600              # 0.15 s of silence between the parts of a long text
_PEAK = 0.99

# Decibels that bring each voice to -18 dBFS of active speech (measured on two sentences each).
GAINS: dict[str, dict[str, int]] = {
    "en": {"eleanor": -4, "martha": -3, "serena": -6, "iris": 3, "grace": -3, "edith": -3,
           "diana": 0, "otis": -1, "vincent": -3, "max": 4, "danny": -1},
    "es": {"lucia": 1, "carmen": 10, "javier": -5, "diego": 2, "eleanor": -9, "martha": -1,
           "serena": -7, "iris": -5, "grace": -5, "edith": 0, "diana": 0, "otis": -4,
           "vincent": -2},
    "fr": {"camille": 8, "chloe": 7, "manon": 5, "louis": 4, "antoine": 2, "julien": -4,
           "mathis": 2, "etienne": 8},
    "hi": {"priya": -1, "ananya": -3, "arjun": -5, "vikram": -6},
    "it": {"giulia": -5, "chiara": 7, "marco": 6, "luca": 8, "eleanor": -8, "martha": 1,
           "serena": -6, "iris": -4, "grace": -4, "edith": 0, "diana": 1, "otis": -4,
           "vincent": -2},
    "pt": {"beatriz": -2, "camila": -4, "rafael": 6, "thiago": -2, "eleanor": -8, "martha": 1,
           "serena": -7, "iris": -4, "grace": -5, "edith": -1, "diana": 2, "otis": -4,
           "vincent": -2},
    "de": {"lena": 0, "greta": 1, "jonas": 4, "felix": 3, "eleanor": -9, "martha": 1,
           "serena": -7, "iris": -4, "grace": -4, "edith": 0, "diana": 1, "otis": -4,
           "vincent": -2},
    "ru": {"anastasia": 12, "natasha": -4, "dmitri": 0, "ivan": 3, "eleanor": -9, "martha": 1,
           "serena": -7, "iris": -4, "grace": -4, "edith": 0, "diana": 1, "otis": -4,
           "vincent": -2},
    "da": {"freja": 7, "mads": 1, "rasmus": 2},
    "fi": {"aino": -1, "helmi": -3, "eero": -5, "juho": -5, "ville": 3},
    "ko": {"seoyeon": 13, "minjun": 0, "jihoon": 0},
    "nl": {"sanne": 1, "fenna": 10, "daan": 11, "bram": -5, "joris": 0},
    "sv": {"astrid": -3, "elsa": -2, "oskar": 4},
    "sw": {"zawadi": -1, "neema": -5, "baraka": -4, "juma": -7},
    "tr": {"elif": 14, "zeynep": -3},
}


def trim_start(samples: np.ndarray, first_duration: float) -> np.ndarray:
    """Drop the silence before the speech, keeping 30 ms.

    Speech can begin up to about 110 ms before the pause the model reports is over, so the cut is
    30 ms before the first sustained sound above -45 dB, and never later than 30 ms before the
    end of the pause.
    """
    pause = max(0, int(first_duration) - 1) * _FRAME
    hop, window, frame = 60, 120, 240  # 2.5 ms steps of 5 ms windows; 10 ms level frames
    if len(samples) < frame:
        return samples
    count = min((len(samples) - window) // hop, pause // hop + 1)
    level = np.array([np.sqrt(np.mean(samples[i * hop:i * hop + window] ** 2))
                      for i in range(count)])
    whole = samples[:len(samples) // frame * frame].reshape(-1, frame)
    speech = np.percentile(np.sqrt(np.mean(whole ** 2, axis=1)), 95)
    loud = level > speech * 10 ** (-45 / 20)
    start = next((i * hop for i in range(count - 3) if loud[i:i + 4].all()), pause)
    return samples[max(0, min(start, pause) - _KEEP):]


def _clean(samples: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """One run of the model without its closing and opening silence, faded at both ends."""
    tail = max(0, int(durations[-1]) - 1) * _FRAME
    samples = trim_start(samples[:max(0, len(samples) - tail)], durations[0]).copy()
    n = min(120, len(samples) // 8)  # 5 ms
    if n:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        samples[:n] *= ramp
        samples[-n:] *= ramp[::-1]
    return samples


# ---------------------------------------------------------------- engine

MAX_PHONEMES = 350  # the model saw few longer texts
_END_TOKEN = 10
MIN_SPEED, MAX_SPEED = 0.5, 2.0
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


def split_phonemes(phonemes: str, limit: int = MAX_PHONEMES) -> list[str]:
    """Parts of at most `limit` symbols, cut at sentence ends, then at spaces."""
    parts: list[str] = []
    for sentence in _SENTENCE_END.split(phonemes) if len(phonemes) > limit else [phonemes]:
        if parts and len(parts[-1]) + 1 + len(sentence) <= limit:
            parts[-1] += " " + sentence
            continue
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 1, limit + 1)
            cut = cut if cut > 0 else limit
            parts.append(sentence[:cut])
            sentence = sentence[cut:].strip()
        if sentence:
            parts.append(sentence)
    return parts


class KittenEngine:
    """Kitten TTS 2 Mini on CPU. Voice data is read on first use."""

    def __init__(self, model_dir: Path) -> None:
        import onnxruntime as ort  # lazy, like Kokoro

        from . import kitten_g2p

        t0 = time.perf_counter()
        self._dir = Path(model_dir)
        self._lock = threading.Lock()
        self._vocab = kitten_g2p.load_vocab(self._dir)
        self._styles: dict[tuple[str, str], np.ndarray] = {}
        self._english: Any = None  # the English data lives and dies with this engine
        self._load_lock = threading.Lock()  # not the inference lock: loading never stalls a read
        model = patch_model((self._dir / "kitten_tts_2_mini.onnx").read_bytes())
        self._session: Any = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        log.info("loaded Kitten TTS 2 Mini in %.2fs", time.perf_counter() - t0)

    def voices(self) -> list[str]:
        return kitten_voice_ids()

    def _style(self, lang: str, name: str) -> np.ndarray:
        """One style vector per input length, (510, 256)."""
        style = self._styles.get((lang, name))
        if style is None:  # the whole pack at once: a later delete cannot cut a read short
            with np.load(self._dir / f"voices_{lang}.npz") as pack:
                for each in pack.files:
                    self._styles[lang, each] = pack[each].astype(np.float32)
            style = self._styles[lang, name]
        return style

    def _english_data(self) -> Any:
        from . import kitten_g2p

        with self._load_lock:
            if self._english is None:
                self._english = kitten_g2p.English(self._dir / "g2p", load_model=True)
            return self._english

    def prepare(self, voice: str, lang: str = "en") -> str:
        """Read from disk everything a read in `lang` with `voice` needs (its voice pack, and for
        English the dictionaries and word model), so that deleting the files afterwards cannot
        break it. Returns the bare voice name. Raises OSError when the files are gone."""
        name = voice.removeprefix(KITTEN_PREFIX)
        lang = lang or "en"
        if not any(name in names for names in KITTEN_VOICES.values()):
            raise ValueError(f"Not a Kitten voice: {voice!r}")
        if name not in KITTEN_VOICES.get(lang, ()):
            raise ValueError(f"The Kitten voice {name!r} does not read {lang!r}")
        self._style(lang, name)
        if lang == "en":
            self._english_data()
        return name

    def _run(self, phonemes: str, lang: str, name: str, speed: float) -> np.ndarray:
        tokens = [0, *(self._vocab[c] for c in phonemes), _END_TOKEN, 0]
        style = self._style(lang, name)
        samples, durations = self._session.run(None, {
            "input_ids": np.array([tokens], dtype=np.int64),
            "style": style[min(len(tokens) - 1, len(style) - 1)][None],
            "speed": np.array([speed], dtype=np.float32)})
        return _clean(np.asarray(samples, dtype=np.float32).reshape(-1), np.ravel(durations))

    def synth(self, text: str, voice: str, speed: float, lang: str = "en") -> np.ndarray:
        """44.1 kHz mono audio. `voice` is 'kitten:giulia' or 'giulia'; `lang` picks the voice data,
        so a shared English name speaks the language it is asked for."""
        from . import kitten_g2p
        from .tts import resample

        lang = lang or "en"
        name = self.prepare(voice, lang)  # a no-op when the job's holder already did it
        phonemes = kitten_g2p.to_phonemes(text, lang, self._dir,
                                          self._english_data() if lang == "en" else None)
        if not any(c.isalpha() for c in phonemes):
            return np.zeros(0, dtype=np.float32)
        speed = min(MAX_SPEED, max(MIN_SPEED, float(speed)))
        pieces: list[np.ndarray] = []
        with self._lock:
            for part in split_phonemes(phonemes):
                if pieces:
                    pieces.append(np.zeros(_GAP, dtype=np.float32))
                pieces.append(self._run(part, lang, name, speed))
        samples = resample(np.concatenate(pieces) * np.float32(10 ** (GAINS[lang][name] / 20)),
                           SAMPLE_RATE)
        # after resampling, which can raise a peak a little
        peak = float(np.abs(samples).max(initial=0.0))
        return samples * np.float32(_PEAK / peak) if peak > _PEAK else samples
