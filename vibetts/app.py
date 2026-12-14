"""VibeTTS application: hotkey -> selected text -> Kokoro / Supertonic / Higgs / Kitten -> speakers, plus tray and settings."""
from __future__ import annotations

import argparse
import copy
import ctypes
import dataclasses
import http.client
import json
import logging
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from . import __version__
from .config import (
    ALL_LANGUAGES,
    DEFAULT_KOKORO_VOICES,
    DEFAULT_LANGUAGE_VOICES,
    DEFAULT_SUPERTONIC_VOICE,
    HIGGS_LANGUAGES,
    HIGGS_PREFIX,
    HIGGS_PRESETS,
    KITTEN_PREFIX,
    LANGUAGE_NAMES,
    READ_AUTO,
    ROOT,
    SUPERTONIC_LANGUAGES,
    SUPERTONIC_PREFIX,
    SUPERTONIC_VOICES,
    Config,
    SpeechConfig,
    config_path,
    enabled_languages,
    export_folder,
    is_higgs_voice,
    is_kitten_voice,
    is_supertonic_voice,
    kitten_voice_ids,
    kitten_voice_languages,
    kokoro_voice_lang,
    load_config,
    resolve_path,
    save_config,
    voice_fits_language,
)
from .kitten import REDOWNLOAD_KITTEN  # cheap: onnxruntime loads with the engine
from .logging_setup import setup_logging

if TYPE_CHECKING:  # pragma: no cover
    from .export import ExportProgress, ExportRequest, ExportResult
    from .textprep import Chunk

log = logging.getLogger(__name__)

_MCP_LOCK = threading.RLock()  # serializes _sync_mcp / stop (Tk thread, tray thread, quit)
_READER_LOCK = threading.RLock()  # the same for _sync_reader

MISSING_MODEL = "Download the voice model to start reading aloud"
MISSING_SUPERTONIC = "Supertonic is not installed: download it in Settings > Supertonic"
SUPERTONIC_HINT = "Download Supertonic in Settings"
MISSING_HIGGS = "Higgs is not installed: download it in Settings > Higgs"
HIGGS_HINT = "Download Higgs in Settings"
MISSING_KITTEN = "Kitten is not installed: download it in Settings > Kitten"
KITTEN_HINT = "Download Kitten in Settings"


def _short(msg: str, limit: int = 60) -> str:
    msg = " ".join(str(msg).split())
    return msg if len(msg) <= limit else msg[: limit - 1] + "…"


def model_files(s: SpeechConfig) -> tuple[Path, Path]:
    return resolve_path(s.model), resolve_path(s.voices)


def models_present(s: SpeechConfig) -> bool:
    """Are the Kokoro model files there?"""
    return all(p.is_file() for p in model_files(s))


def _st() -> Any:
    """The Supertonic module, imported on first use (it is only needed for those voices)."""
    from . import supertonic

    return supertonic


def supertonic_dir(s: SpeechConfig) -> Path:
    return resolve_path(s.supertonic_dir)


def supertonic_present(s: SpeechConfig) -> bool:
    try:
        return bool(_st().models_present(supertonic_dir(s)))
    except Exception:
        log.debug("Supertonic check failed", exc_info=True)
        return False


def supertonic_voice_ids() -> list[str]:
    return [SUPERTONIC_PREFIX + v for v in SUPERTONIC_VOICES]


def _hg() -> Any:
    """The Higgs module, imported on first use (it is only needed for those voices)."""
    from . import higgs

    return higgs


def higgs_dir(s: SpeechConfig) -> Path:
    return resolve_path(s.higgs_dir)


def higgs_voices_dir(s: SpeechConfig) -> Path:
    return resolve_path(s.higgs_voices_dir)


def higgs_present(s: SpeechConfig) -> bool:
    try:
        return bool(_hg().models_present(higgs_dir(s)))
    except Exception:
        log.debug("Higgs check failed", exc_info=True)
        return False


def higgs_voice_ids(s: SpeechConfig) -> list[str]:
    """higgs:F1 .. higgs:M2 and the user's own voices."""
    try:
        return list(_hg().voice_ids(higgs_voices_dir(s)))
    except Exception:
        log.debug("listing the Higgs voices failed", exc_info=True)
        return [HIGGS_PREFIX + v for v in HIGGS_PRESETS]


def higgs_voice_ready(s: SpeechConfig, voice: str, present: bool | None = None) -> bool:
    """Higgs installed and `voice` exists (a custom voice may have been deleted since a
    language row was set to it)."""
    if not (higgs_present(s) if present is None else present):
        return False
    return voice in higgs_voice_ids(s)


def _kt() -> Any:
    """The vibetts.kitten module (the engine). Its import is cheap: onnxruntime and the
    English data load only when an engine is created."""
    from . import kitten

    return kitten


def kitten_dir(s: SpeechConfig) -> Path:
    return resolve_path(s.kitten_dir)


def kitten_present(s: SpeechConfig) -> bool:
    try:
        return bool(_kt().models_present(kitten_dir(s)))
    except Exception:
        log.debug("Kitten check failed", exc_info=True)
        return False


def voice_ready(s: SpeechConfig, voice: str) -> bool:
    """Are the model files for the engine that speaks `voice` present?"""
    if is_kitten_voice(voice):
        return kitten_present(s)
    if is_higgs_voice(voice):
        return higgs_voice_ready(s, voice)
    return supertonic_present(s) if is_supertonic_voice(voice) else models_present(s)


def missing_message(voice: str) -> str:
    if is_kitten_voice(voice):
        return MISSING_KITTEN
    if is_higgs_voice(voice):
        return MISSING_HIGGS
    return MISSING_SUPERTONIC if is_supertonic_voice(voice) else MISSING_MODEL


def setup_tab(voice: str) -> str:
    """The Settings tab with the Download panel for the engine that speaks `voice`."""
    if is_kitten_voice(voice):
        return "kitten"
    if is_higgs_voice(voice):
        return "higgs"
    return "supertonic" if is_supertonic_voice(voice) else "kokoro"


class Route(NamedTuple):
    """How one request is read: the engine (kokoro, supertonic, higgs or kitten), the voice id,
    the language code and whether the wanted engine (`missing`: supertonic, higgs or kitten) is
    not installed (another engine's voice reads it instead)."""
    engine: str
    voice: str
    lang: str
    fell_back: bool = False
    missing: str = "supertonic"  # the engine that was wanted; only meaningful with fell_back


def kokoro_voice_of(s: SpeechConfig) -> str:
    """The Kokoro English voice: the English row's voice when it is a Kokoro one, else af_heart."""
    voice = s.language_voices.get("en", "")
    return voice if kokoro_voice_lang(voice) == "en" else DEFAULT_KOKORO_VOICES["en"]


def voice_for_lang(s: SpeechConfig, lang: str) -> str:
    """The voice id of `lang`'s row (the default when the row is Off or not valid; languages
    only Higgs reads default to higgs:F1)."""
    voice = s.language_voices.get(lang, "")
    if voice and voice_fits_language(voice, lang):
        return voice
    default = DEFAULT_LANGUAGE_VOICES.get(lang, DEFAULT_SUPERTONIC_VOICE)
    if not default and lang in HIGGS_LANGUAGES:
        return HIGGS_PREFIX + "F1"
    return default or DEFAULT_SUPERTONIC_VOICE


def fallback_lang(s: SpeechConfig) -> str:
    """The language of text that cannot be told apart: English if enabled, else the first one."""
    langs = enabled_languages(s)
    return "en" if "en" in langs or not langs else langs[0]


def profile_lang(s: SpeechConfig, text: str) -> str:
    """Language `text` is read in, decided once per read: speech.read_language when it is
    fixed, else the language detected among the enabled ones."""
    from .langdetect import detect_language

    langs = enabled_languages(s)
    if s.read_language != READ_AUTO and s.read_language in langs:
        return s.read_language
    return detect_language(text, langs, fallback_lang(s))


def route_for(s: SpeechConfig, text: str, lang: str | None = None,
              supertonic_ok: bool | None = None, higgs_ok: bool | None = None,
              kitten_ok: bool | None = None) -> Route:
    """Engine, voice and language of one read. `lang` None: read_language or detection picks
    it; the voice is that language's row. Supertonic, Higgs or Kitten wanted but not installed:
    the language's Supertonic voice (Higgs and Kitten only, when Supertonic is installed and
    reads the language), else the Kokoro voice of that language when Kokoro reads it, else
    Kokoro English (all with fell_back)."""
    lang = lang or profile_lang(s, text)
    voice = voice_for_lang(s, lang)
    if is_higgs_voice(voice) or is_kitten_voice(voice):
        kitten = is_kitten_voice(voice)
        if kitten and (kitten_present(s) if kitten_ok is None else kitten_ok):
            return Route("kitten", voice, lang)
        if not kitten and higgs_voice_ready(s, voice, higgs_ok):
            return Route("higgs", voice, lang)
        missing = "kitten" if kitten else "higgs"
        if lang in SUPERTONIC_LANGUAGES and (
                supertonic_present(s) if supertonic_ok is None else supertonic_ok):
            return Route("supertonic", DEFAULT_SUPERTONIC_VOICE, lang, True, missing)
        if lang in DEFAULT_KOKORO_VOICES:
            return Route("kokoro", DEFAULT_KOKORO_VOICES[lang], lang, True, missing)
        return Route("kokoro", kokoro_voice_of(s), "en", True, missing)
    if not is_supertonic_voice(voice):
        return Route("kokoro", voice, lang)
    if supertonic_present(s) if supertonic_ok is None else supertonic_ok:
        return Route("supertonic", voice, lang)
    if lang in DEFAULT_KOKORO_VOICES:
        return Route("kokoro", DEFAULT_KOKORO_VOICES[lang], lang, True)
    return Route("kokoro", kokoro_voice_of(s), "en", True)


def route_request(s: SpeechConfig, text: str, voice: str | None = None,
                  lang: str | None = None) -> Route:
    """Route of an explicit request (export, MCP): without `voice` it is route_for. A Supertonic
    voice reads its 31 languages, a Higgs voice its 100, a Kitten voice the languages of its
    list, a Kokoro voice only its own (ValueError for another `lang`)."""
    if lang is not None and lang not in ALL_LANGUAGES:
        raise ValueError(f"Unknown language '{lang}'")
    if not voice:
        return route_for(s, text, lang)
    if is_kitten_voice(voice):
        langs = kitten_voice_languages(voice)
        got = lang or (langs[0] if len(langs) == 1 else profile_lang(s, text))
        if got not in langs:
            raise ValueError(f"Kitten voice '{voice}' reads "
                             f"{', '.join(LANGUAGE_NAMES.get(c, c) for c in langs)} only")
        return Route("kitten", voice, got)
    if is_supertonic_voice(voice) or is_higgs_voice(voice):
        higgs = is_higgs_voice(voice)
        got = lang or profile_lang(s, text)
        if got not in (HIGGS_LANGUAGES if higgs else SUPERTONIC_LANGUAGES):
            name = LANGUAGE_NAMES.get(got, got)
            raise ValueError(f"{'Higgs' if higgs else 'Supertonic'} does not read {name} "
                             f"('{got}')" + ("" if higgs else "; use a higgs: voice for it"))
        return Route("higgs" if higgs else "supertonic", voice, got)
    own = kokoro_voice_lang(voice)
    if own is None:
        raise ValueError(f"Unknown voice '{voice}'")
    if lang not in (None, own):
        other = "a supertonic: voice" if lang in SUPERTONIC_LANGUAGES else "a higgs: voice"
        raise ValueError(f"The Kokoro voice '{voice}' reads {LANGUAGE_NAMES[own]} "
                         f"only; use {other} for language '{lang}'")
    return Route("kokoro", voice, own)


def _read_langs(s: SpeechConfig) -> list[str]:
    """The languages a read can end up in: the fixed one, else every enabled one."""
    langs = enabled_languages(s)
    if s.read_language != READ_AUTO and s.read_language in langs:
        return [s.read_language]
    return langs or ["en"]


def needed_voices(s: SpeechConfig) -> list[str]:
    """The distinct voices a read can use (all enabled languages, or the fixed one)."""
    return list(dict.fromkeys(voice_for_lang(s, c) for c in _read_langs(s)))


def missing_voices(s: SpeechConfig) -> list[str]:
    return [v for v in needed_voices(s) if not voice_ready(s, v)]


def primary_voice(s: SpeechConfig) -> str:
    """The voice the app mainly needs: the fixed language's, else the fallback language's."""
    langs = _read_langs(s)
    return voice_for_lang(s, langs[0] if len(langs) == 1 else fallback_lang(s))


def profile_routes(s: SpeechConfig) -> list[Route]:
    """One route per distinct voice a read can use (what to preload)."""
    ok, hok, kok = supertonic_present(s), higgs_present(s), kitten_present(s)
    routes: dict[str, Route] = {}
    for lang in _read_langs(s):
        route = route_for(s, "", lang, ok, hok, kok)
        routes.setdefault(route.voice, route)
    return list(routes.values())


_fallback_warned = False  # Supertonic missing
_fallback_warned_higgs = False  # Higgs missing
_fallback_warned_kitten = False  # Kitten missing


def fallback_hint(route: Route) -> str:
    """The overlay hint for a fallback: which download is missing."""
    return {"higgs": HIGGS_HINT, "kitten": KITTEN_HINT}.get(route.missing, SUPERTONIC_HINT)


def note_fallback(route: Route) -> bool:
    """Log (once per session and engine) that the wanted engine (Supertonic, Higgs or Kitten)
    is missing and another voice reads instead. True the first time."""
    global _fallback_warned, _fallback_warned_higgs, _fallback_warned_kitten
    if not route.fell_back:
        return False
    if route.missing == "kitten":
        if _fallback_warned_kitten:
            return False
        _fallback_warned_kitten = True
        log.warning("Kitten is not installed: reading with the %s voice %s instead "
                    "(download it in Settings > Kitten)", route.engine.title(), route.voice)
        return True
    if route.missing == "higgs":
        if _fallback_warned_higgs:
            return False
        _fallback_warned_higgs = True
        log.warning("Higgs is not installed: reading with the %s voice %s instead "
                    "(download it in Settings > Higgs)", route.engine.title(), route.voice)
        return True
    if _fallback_warned:
        return False
    _fallback_warned = True
    log.warning("Supertonic is not installed: reading with the Kokoro voice %s instead "
                "(download it in Settings > Supertonic)", route.voice)
    return True


def plan_speech(s: SpeechConfig, text: str, voice: str | None = None, lang: str | None = None,
                markdown: bool = True, max_chars: int = 0) -> tuple[list[Chunk], Route]:
    """Chunks and Route of one request (does not check voice_ready). Without `voice` it is
    routed as configured (route_for); `lang` then picks the profile / language."""
    from . import textprep

    route = route_request(s, text, voice, lang)
    return textprep.prepare(text, markdown, max_chars), route


def run_export(engine: Any, s: SpeechConfig, req: ExportRequest, folder: Path,
               progress: Any = None, cancel: Any = None, before_chunk: Any = None,
               fmt_default: str = "wav", bitrate_default: int = 64) -> ExportResult:
    """Blocking: synthesize req.text with `engine` and write the audio file (CLI, Settings
    Export tab and MCP all come through here). Raises ExportCancelled, FileExistsError,
    ValueError (bad format / language / empty text) and RuntimeError (voice model missing)."""
    from . import export

    from .tts import SynthCancelled

    chunks, route = plan_speech(s, req.text, req.voice, req.lang, req.markdown)
    voice, lang = route.voice, route.lang
    if not chunks:
        raise ValueError("Nothing to read in this text")
    speed = req.speed or s.speed
    if not voice_ready(s, voice):
        raise RuntimeError(missing_message(voice))
    note_fallback(route)
    fmt = req.fmt
    if req.out is not None and str(req.out).strip():
        by_name = export.format_for(req.out, default=fmt or fmt_default)
        if req.fmt and Path(req.out).suffix and by_name != req.fmt:
            raise ValueError(f"Format {req.fmt} does not match the file name {Path(req.out).name}")
        fmt = by_name
    fmt = fmt or fmt_default
    if fmt not in export.FORMATS:
        raise ValueError(f"Unsupported format: {fmt}")
    if fmt == "mp3" and not export.mp3_available():
        raise RuntimeError("MP3 export is unavailable: the lameenc package is not installed")
    path = export.resolve_output(req.out, folder, req.title, fmt, req.overwrite)
    def synth(text: str) -> Any:
        if cancel is None or not getattr(engine, "accepts_cancel", False):
            return engine.synth(text, voice, speed, lang)
        try:  # Higgs stops mid-chunk when the export is cancelled
            return engine.synth(text, voice, speed, lang, cancel=cancel)
        except SynthCancelled:
            raise export.ExportCancelled() from None

    seconds, size = export.render(
        chunks, synth, path, fmt,
        pause=s.sentence_pause, gain=req.gain, bitrate=req.bitrate or bitrate_default,
        progress=progress, cancel=cancel, before_chunk=before_chunk)
    return export.ExportResult(path, fmt, seconds, len(chunks), size, voice, lang)


def voices_in_file(path: Path) -> list[str]:
    """Supported Kokoro voice names stored in voices-v1.0.bin (an .npz archive) without loading the model."""
    import numpy as np

    from .tts import kokoro_voice_supported

    with np.load(path) as data:
        return sorted(v for v in data.files if kokoro_voice_supported(v))


class RoutingEngine:
    """Engine protocol over the loaded engines: synth goes to Supertonic for supertonic:
    voices, to Higgs for higgs: voices, to Kitten for kitten: voices, to Kokoro for the rest;
    voices() merges the lists."""

    def __init__(self, kokoro: Any = None, supertonic: Any = None, higgs: Any = None,
                 kitten: Any = None):
        self.kokoro = kokoro
        self.supertonic = supertonic
        self.higgs = higgs
        self.kitten = kitten

    def voices(self) -> list[str]:
        out: list[str] = []
        for engine in (self.kokoro, self.supertonic, self.higgs, self.kitten):
            if engine is not None:
                out += list(engine.voices())
        return out

    accepts_cancel = True  # forwarded to Higgs only (Kokoro and Supertonic chunks are short)

    def synth(self, text: str, voice: str, speed: float, lang: str | None = None,
              cancel: Any = None):
        if is_kitten_voice(voice):
            if self.kitten is None:
                raise RuntimeError(MISSING_KITTEN)
            return self.kitten.synth(text, voice, speed, lang or "en")
        if is_higgs_voice(voice):
            if self.higgs is None:
                raise RuntimeError(MISSING_HIGGS)
            if cancel is not None and getattr(self.higgs, "accepts_cancel", False):
                return self.higgs.synth(text, voice, speed, lang, cancel=cancel)
            return self.higgs.synth(text, voice, speed, lang)
        if is_supertonic_voice(voice):
            if self.supertonic is None:
                raise RuntimeError(MISSING_SUPERTONIC)
            return self.supertonic.synth(text, voice, speed, lang)
        if self.kokoro is None:
            raise RuntimeError(MISSING_MODEL)
        return self.kokoro.synth(text, voice, speed, lang)


def _kitten_warmup_language(s: SpeechConfig, voice: str, lang: str | None) -> str:
    """The language to warm a Kitten voice up in: the one asked for, else the first row that
    uses it, else its first language (a shared name used only in German must not load English)."""
    langs = kitten_voice_languages(voice)
    if lang in langs:
        return lang
    return next((c for c, v in s.language_voices.items() if v == voice and c in langs), langs[0])


class EngineHolder:
    """Loads one engine per family (Kokoro, Supertonic, Higgs, Kitten) lazily or in the background and
    reloads a family when its files / settings change. get() loads the family that speaks
    `voice` (default: the primary configured voice) and returns a RoutingEngine over
    everything loaded so far."""

    def __init__(self, on_loading=lambda: None):
        self._lock = threading.Lock()
        self._kokoro: Any = None
        self._kokoro_key: tuple | None = None
        self._supertonic: Any = None
        self._supertonic_key: tuple | None = None
        self._higgs: Any = None
        self._higgs_key: tuple | None = None
        self._kitten: Any = None
        self._kitten_key: tuple | None = None
        self.on_loading = on_loading

    @property
    def loaded(self) -> Any:
        """A RoutingEngine over the loaded families, or None when nothing is loaded."""
        with self._lock:
            if (self._kokoro is None and self._supertonic is None and self._higgs is None
                    and self._kitten is None):
                return None
            return RoutingEngine(self._kokoro, self._supertonic, self._higgs, self._kitten)

    def get(self, s: SpeechConfig, announce: bool = True, voice: str | None = None,
            lang: str | None = None) -> Any:
        voice = voice or primary_voice(s)
        with self._lock:
            if is_kitten_voice(voice):
                self._ensure_kitten(s, announce, voice, lang)
            elif is_higgs_voice(voice):
                self._ensure_higgs(s, announce, voice)
            elif is_supertonic_voice(voice):
                self._ensure_supertonic(s, announce, voice)
            else:
                self._ensure_kokoro(s, voice, announce)
            engine = RoutingEngine(self._kokoro, self._supertonic, self._higgs, self._kitten)
        if is_kitten_voice(voice):
            # outside the lock (a read in progress is not stalled): load what this job needs now,
            # so deleting Kitten later cannot break it, even when the engine was already loaded
            try:
                engine.kitten.prepare(voice, _kitten_warmup_language(s, voice, lang))
            except OSError:
                raise RuntimeError(MISSING_KITTEN) from None
        return engine

    def _ensure_kokoro(self, s: SpeechConfig, voice: str, announce: bool) -> None:
        from .tts import KokoroEngine, kokoro_voice_supported

        key = model_files(s)
        if self._kokoro is not None and self._kokoro_key == key:
            return
        if not all(p.is_file() for p in key):
            raise RuntimeError(MISSING_MODEL)
        if announce:
            self.on_loading()
        self._kokoro = None
        engine = KokoroEngine(*key)
        engine.synth("Ready.", voice if kokoro_voice_supported(voice) else kokoro_voice_of(s),
                     1.0)  # warm-up: first run is slower
        self._kokoro, self._kokoro_key = engine, key

    def _ensure_supertonic(self, s: SpeechConfig, announce: bool, voice: str) -> None:
        key = (supertonic_dir(s), int(s.supertonic_steps))
        if self._supertonic is not None and self._supertonic_key == key:
            return
        if not supertonic_present(s):
            raise RuntimeError(MISSING_SUPERTONIC)
        if announce:
            self.on_loading()
        self._supertonic = None
        engine = _st().SupertonicEngine(key[0], key[1])
        try:
            engine.synth("Ready.", voice if is_supertonic_voice(voice) else DEFAULT_SUPERTONIC_VOICE,
                         1.0, "en")  # warm-up: first run is slower
        except Exception:
            log.warning("Supertonic warm-up failed", exc_info=True)
        self._supertonic, self._supertonic_key = engine, key

    def unload_supertonic(self) -> None:
        """Drop the Supertonic engine (before its files are deleted, or after a download)."""
        with self._lock:
            self._supertonic, self._supertonic_key = None, None

    def _ensure_higgs(self, s: SpeechConfig, announce: bool, voice: str) -> None:
        key = (higgs_dir(s), higgs_voices_dir(s), float(s.higgs_temperature))
        if self._higgs is not None and self._higgs_key == key:
            return
        if not higgs_present(s):
            raise RuntimeError(MISSING_HIGGS)
        if announce:
            self.on_loading()
        self._higgs = None
        engine = _hg().HiggsEngine(key[0], key[1], key[2])
        try:
            engine.synth("Ready.", voice if is_higgs_voice(voice) else HIGGS_PREFIX + HIGGS_PRESETS[0],
                         1.0, "en")  # warm-up: first run is slower
        except Exception:
            log.warning("Higgs warm-up failed", exc_info=True)
        self._higgs, self._higgs_key = engine, key

    def unload_higgs(self) -> None:
        """Drop the Higgs engine (4-5 GB of RAM): its files are deleted or no language uses it."""
        with self._lock:
            self._higgs, self._higgs_key = None, None

    def _ensure_kitten(self, s: SpeechConfig, announce: bool, voice: str,
                       lang: str | None = None) -> None:
        key = (kitten_dir(s),)
        if self._kitten is not None and self._kitten_key == key:
            return
        if not kitten_present(s):
            raise RuntimeError(MISSING_KITTEN)
        if announce:
            self.on_loading()
        self._kitten = None
        engine = _kt().KittenEngine(key[0])
        if not is_kitten_voice(voice):
            voice = KITTEN_PREFIX + "eleanor"
        try:
            engine.synth("Ready.", voice, 1.0, _kitten_warmup_language(s, voice, lang))  # warm-up
        except Exception:
            log.warning("Kitten warm-up failed", exc_info=True)
        self._kitten, self._kitten_key = engine, key

    def unload_kitten(self) -> None:
        """Drop the Kitten engine (about 0.8 GB in use): its files are deleted or no language
        uses it."""
        with self._lock:
            self._kitten, self._kitten_key = None, None  # its English data goes with it

    def preload(self, s: SpeechConfig) -> None:
        """Load the engine(s) of the configured profile(s) in the background (those whose
        files are present)."""
        voices: dict[str, str] = {}
        for route in profile_routes(s):
            if voice_ready(s, route.voice):
                voices.setdefault(route.engine, route.voice)
        if not voices:
            return

        def run() -> None:
            for voice in voices.values():
                try:
                    self.get(s, announce=False, voice=voice)
                except Exception:
                    log.exception("preloading the voice model failed")
        threading.Thread(target=run, name="vibetts-preload", daemon=True).start()


class TTSApp:
    def __init__(self, cfg: Config, start_hidden: bool = False, instance: Any = None,
                 open_path: str | None = None):
        from . import autostart
        from .hotkeys import HotkeyListener, parse_chord
        from .overlay import Overlay
        from .reading import ReadingSession
        from .tray import Tray, TrayHooks
        from .tts import SoundDeviceOutput, Speaker

        self.cfg = cfg
        self._start_hidden = start_hidden
        self._instance = instance
        self._open_path = open_path  # `--open PATH`: a book to open once the reader runs
        self._autostart = autostart
        self.settings: Any = None
        self.enabled = True
        self._grabbing = False
        self._grab_lock = threading.Lock()
        self._current: Any = None  # the SpeakRequest whose callbacks we honour
        self._flash_until = 0.0
        self._quit_lock = threading.Lock()
        self._quit_done = False
        self._startup_errors: list[str] = []
        self._hint: str | None = None  # shown once reading ends (e.g. Supertonic is missing)
        self._export_lock = threading.Lock()  # one export at a time (app, Settings, MCP)
        self._export_cancel: threading.Event | None = None
        self._mcp: Any = None  # the running McpServer
        self._mcp_key: tuple | None = None  # (enabled, port, max_chars) it was started with
        self._mcp_error: str | None = None
        self._reader: Any = None  # the running ReaderServer
        self._reader_bridge: Any = None  # its ReaderApi
        self._reader_key: tuple | None = None  # (port, extension_ids, max_chars, folder)
        self._reader_error: str | None = None

        try:
            chord = parse_chord(cfg.hotkey.read)
        except ValueError as e:
            log.error("invalid hotkey: %s; falling back to alt+win", e)
            self._startup_errors.append(_short(str(e)))
            chord = parse_chord("alt+win")

        self.overlay = Overlay(cfg.ui)
        self.engine = EngineHolder(on_loading=lambda: self.overlay.show(
            "processing", "Loading voice…"))
        self.speaker = Speaker(self._engine_for_speaker, SoundDeviceOutput,
                               on_start=self._on_speak_start, on_done=self._on_speak_done)
        self._speak_cfg: SpeechConfig = cfg.speech
        self._speak_voice: str | None = None  # voice of the request being spoken
        self._speak_lang: str | None = None
        self.reading = ReadingSession(self)  # reader / extension playback state
        self.listener = HotkeyListener({"read": chord}, self._on_hotkey, self._on_escape)

        hooks = TrayHooks(
            is_enabled=lambda: self.enabled,
            set_enabled=self._set_enabled,
            is_speaking=lambda: self.speaker.busy,
            stop=self.stop,
            model_missing=lambda: bool(missing_voices(self.cfg.speech)),
            download_model=self._download_missing,
            voices=self._voices,
            languages=lambda: enabled_languages(self.cfg.speech),
            current_voice=lambda lang: voice_for_lang(self.cfg.speech, lang),
            set_voice=self._set_voice,
            read_language=lambda: self.cfg.speech.read_language,
            set_read_language=self._set_read_language,
            supertonic_available=lambda: supertonic_present(self.cfg.speech),
            higgs_available=lambda: higgs_present(self.cfg.speech),
            kitten_available=lambda: kitten_present(self.cfg.speech),
            current_speed=lambda: self.cfg.speech.speed,
            set_speed=self._set_speed,
            is_autostart=autostart.is_enabled,
            set_autostart=self._set_autostart,
            open_settings=lambda: self.open_settings(),
            open_export=lambda: self.open_settings("export"),
            reader_running=lambda: self.reader_status()["running"],
            open_reader=self.open_reader,
            is_paused=lambda: self.speaker.paused,
            toggle_pause=self.toggle_pause,
            open_config=self._open_config,
            open_logs=self._open_logs,
            reload_config=self.reload_config,
            quit=self.quit,
        )
        self.tray = Tray(hooks)

    # -- run / quit
    def run(self) -> None:
        log.info("starting; hotkey=%s", self.cfg.hotkey.read)
        try:
            self.overlay.run(on_ready=self._start)
        finally:
            self.quit()

    def _start(self) -> None:
        try:
            self.listener.start()
        except Exception:
            log.exception("failed to start hotkey listener")
            self._startup_errors.append("Hotkey listener failed")
        try:
            self.tray.start()
        except Exception:
            log.exception("failed to start tray")
        try:
            self._autostart.sync()
        except Exception:
            log.exception("autostart sync failed")
        if self._instance is not None:
            try:
                self._instance.watch(lambda: self.open_settings())
            except Exception:
                log.exception("single-instance watcher failed")
        primary = primary_voice(self.cfg.speech)
        if not voice_ready(self.cfg.speech, primary):
            self.open_settings(setup_tab(primary))  # its tab has the Download panel
        else:
            self._preload()
            if (self.cfg.ui.show_settings_on_start and not self._start_hidden
                    and not self._open_path):  # opening a book: just the reader
                self.open_settings()
        self._sync_mcp()
        self._sync_reader()
        if self._open_path:
            path, self._open_path = self._open_path, None
            threading.Thread(target=self._open_book, args=(path,), name="vibetts-open",
                             daemon=True).start()
        for msg in self._startup_errors:
            self._flash("error", "Error: " + _short(msg, 53))
            self.tray.notify("VibeTTS", msg)
        self._startup_errors.clear()

    def quit(self) -> None:
        with self._quit_lock:
            if self._quit_done:
                return
            self._quit_done = True
        log.info("quitting")
        steps = [self.cancel_export, self._stop_mcp, self._stop_reader, self.speaker.stop, self.listener.stop,
                 self.tray.stop]
        if self._instance is not None:
            steps.append(self._instance.close)
        steps.append(self.overlay.quit)  # tears down the Tk root and the settings window with it
        for step in steps:
            try:
                step()
            except Exception:
                log.exception("error during quit")

    # -- hotkey (listener thread: keep it quick)
    def _on_hotkey(self, name: str) -> None:
        if name != "read" or not self.enabled:
            return
        if self.speaker.busy:
            self.stop()
            return
        with self._grab_lock:
            if self._grabbing:
                return
            self._grabbing = True
        threading.Thread(target=self._read_selection, name="vibetts-grab", daemon=True).start()

    def _on_escape(self) -> None:
        if self.speaker.busy:
            self.stop()

    def _read_selection(self) -> None:
        from . import selection, textprep
        from .hotkeys import wait_for_chord_release

        try:
            chord = self.listener.chord("read")
            if chord is not None and not wait_for_chord_release(chord, 3.0):
                self._flash("error", "Release the hotkey to read")
                return
            sel = self.cfg.selection
            grab = selection.grab_selection(sel.copy_timeout_ms, sel.restore_clipboard,
                                            sel.fallback_to_clipboard)
            if not grab.text:
                self._flash("ok", "Nothing selected")
                return
            s = self.cfg.speech
            route = route_for(s, grab.text)  # decided once, up front
            if not voice_ready(s, route.voice):
                self._flash("error", "Error: voice model not downloaded")
                self.open_settings(setup_tab(route.voice))
                return
            chunks = textprep.prepare(grab.text, sel.clean_markdown, sel.max_chars)
            if not chunks:
                self._flash("ok", "Nothing to read")
                return
            if note_fallback(route):
                self._hint = fallback_hint(route)
            log.info("reading %d chars in %d chunks, language %s, voice %s%s",
                     sum(len(c.text) for c in chunks), len(chunks), route.lang, route.voice,
                     " (from clipboard)" if grab.from_clipboard else "")
            self.speak(chunks, s, route.voice, route.lang)
        except Exception as e:
            log.exception("read selection failed")
            self._flash("error", "Error: " + _short(str(e) or e.__class__.__name__, 53))
        finally:
            with self._grab_lock:
                self._grabbing = False

    # -- speaking
    def speak(self, chunks: list, s: SpeechConfig, voice: str | None = None,
              lang: str | None = None, speed: float | None = None,
              on_chunk: Any = None) -> Any:
        """Start reading `chunks` (voice: default the Kokoro English voice; lang: Supertonic
        language code; speed: default s.speed; on_chunk(chunk): called as each chunk starts
        playing); returns the SpeakRequest (its `done` event, `error` and `interrupted` tell
        how it ended). Safe to call from any thread."""
        from .tts import SpeakRequest

        voice = voice or kokoro_voice_of(s)
        req = SpeakRequest(chunks, voice, speed if speed is not None else s.speed,
                           s.sentence_pause, s.volume, s.device, lang, on_chunk)
        self._speak_cfg = s
        self._speak_voice = voice
        self._speak_lang = lang
        self._current = req
        self.overlay.show("processing", "Starting…")
        self.speaker.speak(req)
        return req

    def _engine_for_speaker(self) -> Any:
        return self.engine.get(self._speak_cfg, voice=self._speak_voice, lang=self._speak_lang)

    def stop(self) -> None:
        if self.speaker.busy:
            self._current = None
            self.speaker.stop()
            self.tray.set_speaking(False)
            self._flash("ok", "Stopped", 0.8)

    def pause(self) -> bool:
        """Pause the reading (the audio device is released); False if nothing is playing."""
        if not self.speaker.pause():
            return False
        self.overlay.show("speaking", "Paused · Esc to stop")
        self.reading.notify_paused(True)
        return True

    def resume(self) -> bool:
        if not self.speaker.resume():
            return False
        self.overlay.show("speaking", "Reading · Esc to stop", ticking=True)
        self.reading.notify_paused(False)
        return True

    def toggle_pause(self) -> None:
        if not self.resume():
            self.pause()

    def _on_speak_start(self, req: Any) -> None:
        if req is not self._current:
            return
        self.overlay.show("speaking", "Reading · Esc to stop", ticking=True)
        self.tray.set_speaking(True)

    def _on_speak_done(self, req: Any, error: str | None) -> None:
        if req is not self._current:
            return
        self._current = None
        self.tray.set_speaking(False)
        if error:
            self._flash("error", "Error: " + _short(error, 53))
            if MISSING_MODEL in error:
                self.open_settings("kokoro")
            elif MISSING_SUPERTONIC in error:
                self.open_settings("supertonic")
            elif MISSING_HIGGS in error:
                self.open_settings("higgs")
            elif MISSING_KITTEN in error or REDOWNLOAD_KITTEN in error:
                self.open_settings("kitten")
        elif self._hint:
            hint, self._hint = self._hint, None
            self._flash("ok", hint, 3.0)
        elif time.monotonic() >= self._flash_until:
            self.overlay.hide()

    # -- export (Settings Export tab, MCP, CLI share run_export)
    def export_audio(self, req: ExportRequest, progress: Any = None,
                     cancel: threading.Event | None = None) -> ExportResult:
        """Blocking (call from a worker thread): write req.text to an audio file. One export
        at a time (ExportBusy); it pauses while the app reads aloud and honours `cancel`
        (ExportCancelled) and cancel_export()."""
        from .export import ExportBusy, ExportProgress

        if not self._export_lock.acquire(blocking=False):
            raise ExportBusy("Another export is running")
        cancel = cancel if cancel is not None else threading.Event()
        self._export_cancel = cancel
        try:
            cfg = copy.deepcopy(self.cfg)  # a snapshot: Settings may change while we run
            s = cfg.speech
            route = route_request(s, req.text, req.voice, req.lang)
            engine = self.engine.get(s, announce=False, voice=route.voice, lang=route.lang)
            last = [ExportProgress(0, 0, 0.0)]

            def on_progress(p: ExportProgress) -> None:
                last[0] = p
                if progress is not None:
                    progress(p)

            log.info("export started: %d chars, voice=%s lang=%s", len(req.text), route.voice,
                     route.lang)
            result = run_export(
                engine, s, req, export_folder(cfg), on_progress, cancel,
                lambda: self._export_yield(last[0], progress, cancel),
                fmt_default=cfg.export.format, bitrate_default=cfg.export.mp3_bitrate)
            log.info("export finished: %.1fs audio, %d bytes (%s)", result.seconds,
                     result.bytes, result.fmt)
            return result
        except BaseException as e:
            log.info("export ended: %s", e.__class__.__name__)
            raise
        finally:
            self._export_cancel = None
            self._export_lock.release()

    def export_batch(self, reqs: list[ExportRequest], progress: Any = None,
                     cancel: threading.Event | None = None) -> list[dict]:
        """Blocking (call from a worker thread): write many short clips under ONE export slot
        (ExportBusy when another export runs). The model is loaded once and stays loaded.
        Returns one {'output', 'duration_s', 'ok', 'error'} per request, in order; a failing
        item does not stop the rest. After a cancel the remaining items report 'cancelled'.
        progress(done, total) is called after each item."""
        from .export import ExportBusy, ExportCancelled, ExportProgress

        if not self._export_lock.acquire(blocking=False):
            raise ExportBusy("Another export is running")
        cancel = cancel if cancel is not None else threading.Event()
        self._export_cancel = cancel
        results: list[dict] = []
        try:
            cfg = copy.deepcopy(self.cfg)
            s = cfg.speech
            idle = ExportProgress(0, 0, 0.0)
            total = len(reqs)
            for i, req in enumerate(reqs):
                row: dict = {"output": str(req.out), "duration_s": 0.0, "ok": False, "error": None}
                if cancel.is_set():
                    row["error"] = "cancelled"
                else:
                    try:
                        route = route_request(s, req.text, req.voice, req.lang)
                        engine = self.engine.get(s, announce=False, voice=route.voice, lang=route.lang)
                        result = run_export(
                            engine, s, req, export_folder(cfg), None, cancel,
                            lambda: self._export_yield(idle, None, cancel),
                            fmt_default=cfg.export.format, bitrate_default=cfg.export.mp3_bitrate)
                        row.update(output=str(result.path), duration_s=round(result.seconds, 2),
                                   ok=True)
                    except ExportCancelled:
                        row["error"] = "cancelled"
                    except (ValueError, OSError, RuntimeError) as e:
                        row["error"] = str(e)
                    except Exception as e:
                        log.exception("batch item %d failed", i + 1)
                        row["error"] = f"{type(e).__name__}: {e}"
                results.append(row)
                log.info("batch export %d/%d: %s (%.1fs)", i + 1, total,
                         "ok" if row["ok"] else "failed", row["duration_s"])
                if progress is not None:
                    progress(i + 1, total)
            return results
        finally:
            self._export_cancel = None
            self._export_lock.release()

    def _export_yield(self, last: ExportProgress, progress: Any,
                      cancel: threading.Event) -> None:
        """Called before each chunk: reading aloud has priority, so wait while it plays."""
        from .export import ExportCancelled

        paused = False
        while self.speaker.busy:
            if cancel.is_set():
                raise ExportCancelled()
            if not paused:
                paused = True
                if progress is not None:
                    progress(dataclasses.replace(last, paused=True))
            time.sleep(0.1)
        if paused and progress is not None:
            progress(dataclasses.replace(last, paused=False))

    def cancel_export(self) -> None:
        cancel = self._export_cancel
        if cancel is not None:
            cancel.set()

    def _open_folder(self, path: Path) -> None:
        folder = Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(str(folder))  # type: ignore[attr-defined]

    # -- MCP server (agents)
    def _sync_mcp(self) -> None:
        """Start, stop or restart the MCP server to match [mcp] (no-op when unchanged)."""
        from . import mcp_server

        m = self.cfg.mcp
        key = (True, int(m.port), int(m.max_chars)) if m.enabled else None
        with _MCP_LOCK:
            if key == self._mcp_key:
                if key is None:
                    self._mcp_error = None
                return
            self._stop_mcp_locked()
            if key is None:
                self._mcp_error = None
                return
            try:
                server = mcp_server.McpServer(
                    mcp_server.build_tools(AgentBridge(self), key[2]), key[1],
                    version=__version__, instructions=mcp_server.INSTRUCTIONS)
                server.start()
            except OSError as e:
                self._mcp_error = f"Port {key[1]} is busy: {e}"
                log.error("MCP server did not start: %s", self._mcp_error)
                self._flash("error", "Error: " + _short(self._mcp_error, 53))
                return
            self._mcp, self._mcp_key, self._mcp_error = server, key, None

    def _stop_mcp_locked(self) -> None:
        server, self._mcp, self._mcp_key = self._mcp, None, None
        if server is not None:
            try:
                server.stop()
            except Exception:
                log.exception("stopping the MCP server failed")

    def _stop_mcp(self) -> None:
        with _MCP_LOCK:
            self._stop_mcp_locked()

    def mcp_status(self) -> dict:
        """{'enabled', 'running', 'url', 'error'} for the Settings Agents tab."""
        server = self._mcp
        running = bool(server is not None and server.running)
        url = server.url if server is not None else f"http://127.0.0.1:{self.cfg.mcp.port}/mcp"
        return {"enabled": bool(self.cfg.mcp.enabled), "running": running, "url": url,
                "error": self._mcp_error or ""}

    # -- book reader server (web reader + Chrome extension)
    def _sync_reader(self) -> None:
        """Start, stop or restart the reader server to match [reader] (no-op when unchanged)."""
        from . import reader_server

        r = self.cfg.reader
        key = (int(r.port), tuple(r.extension_ids), int(r.max_chars),
               r.library_folder) if r.enabled else None
        with _READER_LOCK:
            if key == self._reader_key:
                if key is None:
                    self._reader_error = None
                return
            self._stop_reader_locked()
            if key is None:
                self._reader_error = None
                self._tray_refresh()
                return
            bridge = ReaderBridge(self)
            try:
                server = reader_server.ReaderServer(
                    bridge, key[0], extension_ids=key[1], max_chars=key[2])
                server.start()
            except OSError as e:
                self._reader_error = f"Port {key[0]} is busy: {e}"
                log.error("reader server did not start: %s", self._reader_error)
                self._flash("error", "Error: " + _short(self._reader_error, 53))
                self._tray_refresh()
                return
            self._reader, self._reader_bridge = server, bridge
            self._reader_key, self._reader_error = key, None
        self._tray_refresh()

    def _stop_reader_locked(self) -> None:
        server, self._reader, self._reader_key = self._reader, None, None
        self._reader_bridge = None
        if server is not None:
            try:
                server.stop()
            except Exception:
                log.exception("stopping the reader server failed")

    def _stop_reader(self) -> None:
        with _READER_LOCK:
            self._stop_reader_locked()

    def _tray_refresh(self) -> None:
        try:
            self.tray.update_menu()
        except Exception:
            log.debug("tray refresh failed", exc_info=True)

    def reader_status(self) -> dict:
        """{'enabled', 'running', 'url', 'error'} for the Settings Reader tab and the tray."""
        server = self._reader
        running = server is not None
        url = server.url if server is not None else f"http://127.0.0.1:{self.cfg.reader.port}/"
        return {"enabled": bool(self.cfg.reader.enabled), "running": running, "url": url,
                "error": self._reader_error or ""}

    def open_reader(self) -> None:
        """Open the web reader in the default browser."""
        st = self.reader_status()
        if not st["running"]:
            raise RuntimeError(self._reader_error or "The book reader is turned off "
                               "(Settings > Reader)")
        webbrowser.open(st["url"])

    def _open_book(self, path: str) -> None:
        """`--open PATH` on a fresh start (worker thread): import the book and open it in the
        browser; problems are shown as a flash and a tray notification."""
        bridge = self._reader_bridge
        try:
            if bridge is None:
                raise RuntimeError(self._reader_error or "The book reader is turned off "
                                   "(Settings > Reader)")
            summary = bridge.open_book(path)
            log.info("opened book %s from the command line", summary.get("id"))
        except Exception as e:
            msg = str(e) or e.__class__.__name__
            log.warning("could not open %s: %s", Path(path).name, msg)
            self._flash("error", "Error: " + _short(msg, 53), 3.0)
            self.tray.notify("VibeTTS", f"Could not open {Path(path).name}: {msg}")

    @staticmethod
    def _extension_folder() -> Path:
        return ROOT / "extension"  # in the repo, and next to the exe (build.ps1 copies it)

    @staticmethod
    def _registered_exts() -> list[str]:
        from . import fileassoc

        return fileassoc.registered_exts()

    @staticmethod
    def _register_files(exts: list[str]) -> None:
        from . import fileassoc

        fileassoc.register(exts)

    @staticmethod
    def _unregister_files() -> None:
        from . import fileassoc

        fileassoc.unregister()

    @staticmethod
    def _open_default_apps() -> None:
        from . import fileassoc

        fileassoc.open_default_apps()

    # -- overlay helper
    def _flash(self, kind: str, text: str, seconds: float = 1.5) -> None:
        self._flash_until = time.monotonic() + seconds
        try:
            self.overlay.flash(kind, text, seconds)
        except Exception:
            log.exception("overlay flash failed")

    # -- settings window
    def _settings_window(self):
        if self.settings is None:
            from .settings_ui import SettingsHooks, SettingsWindow
            from .tts import list_output_devices
            hooks = SettingsHooks(
                get_config=lambda: copy.deepcopy(self.cfg),
                apply=self._settings_apply,
                is_autostart=self._autostart.is_enabled,
                set_autostart=self._set_autostart,
                set_show_on_start=self._set_show_on_start,
                models_dir=lambda: resolve_path(self.cfg.speech.model).parent,
                voices=self._voices,
                supertonic_dir=lambda: supertonic_dir(self.cfg.speech),
                supertonic_present=lambda: supertonic_present(self.cfg.speech),
                supertonic_changed=self._supertonic_changed,
                higgs_dir=lambda: higgs_dir(self.cfg.speech),
                higgs_present=lambda: higgs_present(self.cfg.speech),
                higgs_changed=self._higgs_changed,
                higgs_voices_dir=lambda: higgs_voices_dir(self.cfg.speech),
                kitten_dir=lambda: kitten_dir(self.cfg.speech),
                kitten_present=lambda: kitten_present(self.cfg.speech),
                kitten_changed=self._kitten_changed,
                output_devices=list_output_devices,
                play_test=self._play_test,
                stop=self.stop,
                open_logs=self._open_logs,
                open_config=self._open_config,
                load_document=self._load_document,
                export_audio=self.export_audio,
                cancel_export=self.cancel_export,
                mp3_available=self._mp3_available,
                mcp_status=self.mcp_status,
                open_folder=self._open_folder,
                reader_status=self.reader_status,
                open_reader=self.open_reader,
                extension_folder=self._extension_folder,
                registered_exts=self._registered_exts,
                register_files=self._register_files,
                unregister_files=self._unregister_files,
                open_default_apps=self._open_default_apps,
                version=__version__,
            )
            self.settings = SettingsWindow(self.overlay.root, hooks, self.overlay.call_soon)
        return self.settings

    @staticmethod
    def _load_document(path: str) -> Any:
        from . import docload  # lazy: pypdf is only imported for PDFs

        return docload.extract_text(path)

    @staticmethod
    def _mp3_available() -> bool:
        from . import export

        return export.mp3_available()

    def open_settings(self, tab: str | None = None, banner: str | None = None,
                      download: bool = False) -> None:
        """Thread-safe: show the settings window on the Tk thread (with `download`, also
        start downloading the missing model files)."""
        def show() -> None:
            try:
                self._settings_window().show(tab, banner, download)
            except Exception:
                log.exception("could not open settings window")
        self.overlay.call_soon(show)

    def _settings_apply(self, cfg: Config) -> str | None:
        save_config(cfg)
        return self.apply_config(cfg, "Settings saved")

    def _play_test(self, cfg: Config, text: str, lang: str | None = None) -> None:
        """Read the Settings sample; `lang` previews that language row (None: as a read does)."""
        from . import textprep

        chunks = textprep.prepare(text)
        if not chunks:
            return
        route = route_for(cfg.speech, text, lang)
        if not voice_ready(cfg.speech, route.voice):
            raise RuntimeError(missing_message(route.voice))
        threading.Thread(target=self.speak, args=(chunks, cfg.speech, route.voice, route.lang),
                         name="vibetts-test", daemon=True).start()

    def _voices_changed(self) -> None:
        """Refresh the tray menus and the settings window."""
        try:
            self.tray.update_menu()
        except Exception:
            log.debug("tray refresh failed", exc_info=True)
        if self.settings is not None:
            self.overlay.call_soon(self.settings.refresh)

    def _preload(self) -> None:
        if self.cfg.speech.preload:
            self.engine.preload(self.cfg.speech)

    def _download_missing(self) -> None:
        """Tray 'Download voice model…': open the tab of the first engine still missing."""
        missing = missing_voices(self.cfg.speech)
        self.open_settings(setup_tab(missing[0]) if missing else "kokoro", download=True)

    def _supertonic_changed(self) -> None:
        """Called after a Supertonic download or delete: reload, refresh the menus."""
        global _fallback_warned
        _fallback_warned = False
        self.engine.unload_supertonic()
        self._preload()
        self._voices_changed()

    def _kitten_changed(self) -> None:
        """Called after a Kitten download or delete: reload, refresh the menus."""
        global _fallback_warned_kitten
        _fallback_warned_kitten = False
        self.engine.unload_kitten()
        self._preload()
        self._voices_changed()

    def _higgs_changed(self) -> None:
        """Called after a Higgs download, delete or voice add / delete (on the Tk thread, so it
        returns at once): a worker unloads the engine, preloads it again if a language uses it
        and refreshes the menus."""
        global _fallback_warned_higgs
        _fallback_warned_higgs = False

        def run() -> None:
            try:
                self.engine.unload_higgs()
                self._preload()
                self._voices_changed()
            except Exception:
                log.exception("Higgs reload failed")
        threading.Thread(target=run, name="vibetts-higgs-reload", daemon=True).start()

    def _unload_unused_higgs(self, s: SpeechConfig) -> None:
        """Free the Higgs engine's RAM when no language uses a Higgs voice any more."""
        if not any(is_higgs_voice(v) for v in s.language_voices.values() if v):
            self.engine.unload_higgs()

    def _unload_unused_kitten(self, s: SpeechConfig) -> None:
        """Free the Kitten engine's RAM when no language uses a Kitten voice any more."""
        if not any(is_kitten_voice(v) for v in s.language_voices.values() if v):
            self.engine.unload_kitten()

    def _set_show_on_start(self, value: bool) -> None:
        self.cfg.ui.show_settings_on_start = bool(value)
        self._save()

    # -- config
    def reload_config(self) -> None:
        try:
            new = load_config()
        except Exception:
            log.exception("reload failed")
            return
        self.apply_config(new, "Config reloaded")

    def apply_config(self, new: Config, ok_message: str = "Settings saved") -> str | None:
        from .hotkeys import parse_chord

        self.cfg = new
        self.overlay.cfg = new.ui
        self._unload_unused_higgs(new.speech)
        self._unload_unused_kitten(new.speech)
        self._sync_mcp()  # before any early return: MCP settings apply anyway
        self._sync_reader()
        try:
            self.listener.set_bindings({"read": parse_chord(new.hotkey.read)})
        except ValueError as e:
            log.error("invalid hotkey on reload: %s", e)
            self._flash("error", "Error: " + _short(str(e), 53))
            return str(e)
        primary = primary_voice(new.speech)
        if not voice_ready(new.speech, primary):
            return missing_message(primary)
        if new.speech.preload:
            self.engine.preload(new.speech)  # no-op when the same files are already loaded
        self._flash("ok", ok_message)
        try:
            if self.settings is not None:
                self.overlay.call_soon(self.settings.refresh)
            self.tray.update_menu()
        except Exception:
            log.debug("refresh after apply failed", exc_info=True)
        return None

    def _save(self) -> None:
        try:
            save_config(self.cfg)
        except Exception:
            log.exception("could not save config")

    # -- tray hooks
    def _set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        if not self.enabled:
            self.stop()
        self.tray.set_enabled(self.enabled)

    def _voices(self) -> list[str]:
        """Kokoro voices (from the loaded engine, else read from the voices file), then
        the Supertonic, the Higgs and the Kitten voices when those are installed."""
        out: list[str] = []
        loaded = self.engine.loaded
        if loaded is not None and loaded.kokoro is not None:
            out = list(loaded.kokoro.voices())
        else:
            path = resolve_path(self.cfg.speech.voices)
            if path.is_file():
                try:
                    out = voices_in_file(path)
                except Exception:
                    log.exception("could not read %s", path)
        if supertonic_present(self.cfg.speech):
            out += supertonic_voice_ids()
        if higgs_present(self.cfg.speech):
            out += higgs_voice_ids(self.cfg.speech)
        if kitten_present(self.cfg.speech):
            out += kitten_voice_ids()
        return out

    def _set_voice(self, lang: str, voice: str) -> None:
        """Pick the voice of one language: a Kokoro id of that language, a supertonic:, higgs: or kitten:
        id, or "" for Off (the last enabled language cannot be turned off)."""
        s = self.cfg.speech
        if lang not in ALL_LANGUAGES:
            return
        if voice == "":
            if enabled_languages(s) == [lang]:
                return
        elif not voice_fits_language(voice, lang):
            return
        s.language_voices[lang] = voice
        if voice == "" and s.read_language == lang:
            s.read_language = READ_AUTO
        self._save()
        self._unload_unused_higgs(s)
        self._unload_unused_kitten(s)
        self._preload()
        self._voices_changed()

    def _set_read_language(self, code: str) -> None:
        """Language menu: "auto" (detect) or an enabled language code (always read in it)."""
        if code != READ_AUTO and code not in enabled_languages(self.cfg.speech):
            return
        self.cfg.speech.read_language = code
        self._save()
        self._preload()
        self._voices_changed()

    def _set_speed(self, speed: float) -> None:
        self.cfg.speech.speed = float(speed)
        self._save()

    def _set_autostart(self, enabled: bool) -> None:
        try:
            if enabled:
                self._autostart.enable()
            else:
                self._autostart.disable()
        except Exception:
            log.exception("autostart change failed")

    def _open_config(self) -> None:
        os.startfile(str(config_path()))  # type: ignore[attr-defined]

    def _open_logs(self) -> None:
        folder = ROOT / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(str(folder))  # type: ignore[attr-defined]


# ---------------------------------------------------------------- agents (MCP)

class AgentBridge:
    """What the MCP tools do inside the app (mcp_server.AgentApi on top of TTSApp). Methods run
    on the MCP server's request threads."""

    def __init__(self, app: TTSApp):
        self.app = app

    def _check_voice(self, s: SpeechConfig, voice: str | None, lang: str | None = None) -> None:
        from .mcp_server import ToolError

        if lang is not None and lang not in ALL_LANGUAGES:
            raise ToolError(f"Unknown language '{lang}'. Call list_voices to get the valid codes.")
        if not voice:
            return
        if is_kitten_voice(voice):
            if not kitten_present(s):
                raise ToolError(MISSING_KITTEN)
            langs = kitten_voice_languages(voice)
            if lang is not None and lang not in langs:
                raise ToolError(f"Kitten voice '{voice}' reads "
                                f"{', '.join(LANGUAGE_NAMES.get(c, c) for c in langs)} only.")
            return
        if is_higgs_voice(voice):
            if not higgs_present(s):
                raise ToolError(MISSING_HIGGS)
            if voice not in higgs_voice_ids(s):
                raise ToolError(f"Unknown voice '{voice}'. Call list_voices to get the valid ids.")
            if lang is not None and lang not in HIGGS_LANGUAGES:
                raise ToolError(f"Higgs does not read {LANGUAGE_NAMES.get(lang, lang)} ('{lang}').")
            return
        if is_supertonic_voice(voice):
            if not supertonic_present(s):
                raise ToolError(MISSING_SUPERTONIC)
            if lang is not None and lang not in SUPERTONIC_LANGUAGES:
                raise ToolError(f"Supertonic does not read {LANGUAGE_NAMES.get(lang, lang)} "
                                f"('{lang}'); use a higgs: voice for it.")
            return
        if not models_present(s):
            raise ToolError(MISSING_MODEL)
        if voice not in self.app._voices():
            raise ToolError(f"Unknown voice '{voice}'. Call list_voices to get the valid ids.")
        own = kokoro_voice_lang(voice)
        if lang not in (None, own):
            other = "a supertonic: voice" if lang in SUPERTONIC_LANGUAGES else "a higgs: voice"
            raise ToolError(f"The Kokoro voice '{voice}' reads "
                            f"{LANGUAGE_NAMES.get(own, own)} only; use {other} "
                            f"for language '{lang}'.")

    def list_voices(self) -> dict:
        from .tts import voice_label

        s = self.app.cfg.speech
        voices = []
        for v in self.app._voices():
            if is_kitten_voice(v):
                engine, langs = "kitten", list(kitten_voice_languages(v))
            elif is_higgs_voice(v):
                engine, langs = "higgs", list(HIGGS_LANGUAGES)
            elif is_supertonic_voice(v):
                engine, langs = "supertonic", list(SUPERTONIC_LANGUAGES)
            else:
                engine, langs = "kokoro", [kokoro_voice_lang(v) or "en"]
            voices.append({"id": v, "label": voice_label(v), "engine": engine,
                           "languages": langs})
        return {"voices": voices,
                "languages": [{"code": c, "name": LANGUAGE_NAMES[c]} for c in ALL_LANGUAGES],
                "language_voices": dict(s.language_voices),
                "read_language": s.read_language,
                "supertonic_installed": supertonic_present(s),
                "higgs_installed": higgs_present(s),
                "kitten_installed": kitten_present(s)}

    def synthesize_batch(self, args: dict) -> dict:
        from .export import ExportRequest, format_for
        from .mcp_server import ToolError

        app = self.app
        items = args["items"]
        overwrite = bool(args.get("overwrite", False))
        limit = app.cfg.mcp.max_chars
        results: list[dict | None] = [None] * len(items)
        reqs: list[ExportRequest] = []
        slots: list[int] = []
        for i, it in enumerate(items):
            out = it.get("output")
            err = None
            try:
                if not isinstance(out, str) or not Path(out).is_absolute():
                    raise ValueError("'output' must be an absolute path")
                fmt = format_for(out)  # .wav / .mp3 only
                text = it.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("'text' must be a non-empty string")
                if limit > 0 and len(text) > limit:
                    raise ValueError(f"text is too long ({len(text)} characters); the limit is {limit}")
                voice, speed, lang = it.get("voice"), it.get("speed"), it.get("lang")
                if voice is not None and not isinstance(voice, str):
                    raise ValueError("'voice' must be a string")
                if lang is not None and not isinstance(lang, str):
                    raise ValueError("'lang' must be a string")
                if speed is not None and (isinstance(speed, bool) or not isinstance(speed, (int, float))
                                          or not 0.5 <= speed <= 2):
                    raise ValueError("'speed' must be a number between 0.5 and 2")
                try:
                    self._check_voice(app.cfg.speech, voice, lang)
                except ToolError as e:
                    raise ValueError(str(e)) from e
            except ValueError as e:
                err = str(e)
            if err is not None:
                results[i] = {"output": out if isinstance(out, str) else "", "duration_s": 0.0,
                              "ok": False, "error": err}
                continue
            reqs.append(ExportRequest(text, Path(out), voice or None, speed, lang or None, fmt,
                                      None, True, 1.0, overwrite, ""))
            slots.append(i)
        log.info("MCP synthesize_batch: %d items (%d valid)", len(items), len(reqs))
        if reqs:
            for slot, row in zip(slots, app.export_batch(reqs)):
                results[slot] = row
        done = [r for r in results if r is not None]
        return {"results": done, "ok_count": sum(1 for r in done if r["ok"]),
                "failed_count": sum(1 for r in done if not r["ok"]),
                "total_duration_s": round(sum(r["duration_s"] for r in done), 2)}

    def speak(self, text: str, voice: str | None, speed: float | None, wait: bool,
              timeout: float, lang: str | None = None) -> dict:
        from .mcp_server import ToolError

        app = self.app
        if not app.enabled:
            raise ToolError("VibeTTS is turned off (tray menu > Enabled); "
                            "ask the user to turn it on")
        cfg = app.cfg
        s = cfg.speech
        self._check_voice(s, voice, lang)
        try:
            chunks, route = plan_speech(s, text, voice, lang, cfg.selection.clean_markdown,
                                        cfg.selection.max_chars)
        except ValueError as e:
            raise ToolError(str(e)) from e
        if not chunks:
            raise ToolError("Nothing to read in this text")
        if not voice_ready(s, route.voice):
            raise ToolError(missing_message(route.voice))
        note_fallback(route)
        if speed:
            s = dataclasses.replace(s, speed=float(speed))
        log.info("MCP speak: %d chars with %s (%s)", len(text), route.voice, route.lang)
        req = app.speak(chunks, s, route.voice, route.lang)
        done = bool(wait and req is not None and req.done.wait(timeout))
        error = req.error if done else None
        interrupted = bool(done and req.interrupted)
        return {"started": True, "completed": bool(done and not interrupted and not error),
                "interrupted": interrupted, "error": error, "voice": route.voice,
                "lang": route.lang}

    def stop(self, cancel_export: bool) -> dict:
        app = self.app
        app.stop()
        cancelled = False
        if cancel_export and app._export_cancel is not None:
            app.cancel_export()
            cancelled = True
        return {"stopped": True, "export_cancelled": cancelled}

    def synthesize_to_file(self, args: dict) -> dict:
        from . import docload
        from .export import ExportRequest
        from .mcp_server import ToolError

        app = self.app
        title, markdown = "", True
        if args.get("text") is not None:
            text = args["text"]
        else:
            try:
                doc = docload.extract_text(args["path"])
            except docload.DocumentError as e:
                raise ToolError(str(e)) from e
            text, title, markdown = doc.text, doc.title, doc.markdown
            limit = app.cfg.mcp.max_chars
            if limit > 0 and len(text) > limit:
                raise ToolError(f"The document has {len(text)} characters; the limit is {limit}")
        self._check_voice(app.cfg.speech, args.get("voice"), args.get("lang"))
        output, fmt = args.get("output"), args.get("format")
        suffix = Path(output).suffix.lower() if output else ""
        if fmt and suffix in (".wav", ".mp3") and suffix[1:] != fmt:
            raise ToolError(f"format '{fmt}' does not match the output file name '{output}'")
        req = ExportRequest(text, Path(output) if output else None, args.get("voice"),
                            args.get("speed"), args.get("lang"), fmt, None, markdown, 1.0,
                            bool(args.get("overwrite", False)), title)
        log.info("MCP export: %d chars", len(text))
        result = app.export_audio(req)
        return {"path": str(result.path), "format": result.fmt,
                "duration_seconds": round(result.seconds, 2), "chunks": result.chunks,
                "bytes": result.bytes, "voice": result.voice, "lang": result.lang}


# ---------------------------------------------------------------- book reader

class ReaderBridge:
    """What the reader server does inside the app (reader_server.ReaderApi on top of TTSApp).
    Methods run on the server's request threads."""

    version = __version__

    def __init__(self, app: TTSApp):
        self.app = app
        self._library: Any = None
        self._folder: Path | None = None

    @property
    def session(self) -> Any:
        return self.app.reading

    @property
    def library(self) -> Any:
        """The Library of [reader] library_folder (a new one when the setting changes)."""
        from .library import Library

        folder = resolve_path(self.app.cfg.reader.library_folder)
        if self._library is None or folder != self._folder:
            self._library, self._folder = Library(folder), folder
        return self._library

    def list_voices(self) -> dict:
        return AgentBridge(self.app).list_voices()

    def open_book(self, path: str) -> dict:
        """Import a local file into the library and open it in the browser; returns the
        summary plus the url. LibraryError for a bad file."""
        server = self.app._reader
        if server is None:
            raise RuntimeError("The book reader is not running")
        summary = self.library.add_path(path)
        url = f"{server.url}#/book/{summary['id']}"
        webbrowser.open(url)
        return {**summary, "url": url}


def forward_open(port: int, path: str, timeout: float = 10.0) -> bool:
    """Ask the running instance's reader (POST /api/open, no Origin header: a local process)
    to import and open `path`. True on success; any failure is logged and returns False."""
    body = json.dumps({"path": str(Path(path).resolve())}).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=timeout)
    try:
        conn.request("POST", "/api/open", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        if 200 <= resp.status < 300:
            return True
        log.warning("the running instance refused --open (HTTP %d)", resp.status)
    except (OSError, http.client.HTTPException) as e:
        log.warning("could not reach the running instance on port %s: %s", port, e)
    finally:
        conn.close()
    return False


# ---------------------------------------------------------------- headless MCP (agents)

class _NoSpeaker:
    busy = False

    def stop(self, wait: float = 0.0) -> None:
        pass


class HeadlessApp:
    """The agent-facing part of TTSApp (voices, exports) without the tray,
    hotkey, overlay or Settings window; what `--mcp-only` serves."""

    _voices = TTSApp._voices
    export_audio = TTSApp.export_audio
    export_batch = TTSApp.export_batch
    _export_yield = TTSApp._export_yield
    cancel_export = TTSApp.cancel_export

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.enabled = True
        self.engine = EngineHolder()
        self.speaker = _NoSpeaker()
        self._export_lock = threading.Lock()
        self._export_cancel: threading.Event | None = None

    def stop(self) -> None:
        pass

    def speak(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Speaking aloud is not available in headless (--mcp-only) mode; "
                           "use synthesize_to_file or synthesize_batch")


def run_mcp_only(cfg: Config, port: int | None = None) -> int:
    """Serve the MCP tools without any UI until interrupted (Ctrl+C). MCP is forced on; the
    configured [mcp] port is used unless `port` is given."""
    from . import mcp_server

    m = cfg.mcp
    m.enabled = True
    if port is not None:
        if not 1024 <= port <= 65535:
            print("error: --port must be between 1024 and 65535", file=sys.stderr)
            return 2
        m.port = port
    server = mcp_server.McpServer(
        mcp_server.build_tools(AgentBridge(HeadlessApp(cfg)), int(m.max_chars)),
        int(m.port), version=__version__, instructions=mcp_server.INSTRUCTIONS)
    try:
        server.start()
    except OSError as e:
        print(f"error: port {m.port} is busy (is VibeTTS already running?): {e}", file=sys.stderr)
        return 1
    print(f"VibeTTS MCP server (headless) listening on {server.url}; Ctrl+C to stop", flush=True)
    stop = threading.Event()
    try:
        while not stop.wait(0.5):
            if not server.running:
                return 1
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


# ---------------------------------------------------------------- one-shot CLI

def say(cfg: Config, text: str, out: str | None = None, title: str = "",
        markdown: bool | None = None, voice: str | None = None, lang: str | None = None) -> int:
    """Speak `text` (or write it to an audio file, WAV/MP3 by extension) without the tray,
    routed like the hotkey (detected or fixed language, that language's voice) unless `voice`
    and / or `lang` are given (--voice, --lang); for testing and scripts."""
    from . import textprep
    from .export import ExportRequest
    from .tts import SpeakRequest, Speaker

    s = cfg.speech
    if markdown is None:
        markdown = cfg.selection.clean_markdown
    try:
        route = route_request(s, text, voice, lang)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not voice_ready(s, route.voice):
        if is_kitten_voice(route.voice):
            print(f"error: Kitten files missing ({s.kitten_dir}); "
                  "run: python -m vibetts.model_setup --kitten", file=sys.stderr)
        elif is_higgs_voice(route.voice):
            print(f"error: Higgs files missing ({s.higgs_dir}); "
                  "run: python -m vibetts.model_setup --higgs", file=sys.stderr)
        elif is_supertonic_voice(route.voice):
            print(f"error: Supertonic files missing ({s.supertonic_dir}); "
                  "run: python -m vibetts.model_setup --supertonic", file=sys.stderr)
        else:
            print(f"error: model files missing ({s.model}, {s.voices}); "
                  "run: python -m vibetts.model_setup", file=sys.stderr)
        return 1
    chunks = textprep.prepare(text, markdown)
    if not chunks:
        print("error: nothing to say", file=sys.stderr)
        return 1
    if note_fallback(route):
        print(f"note: {route.missing.title()} is not installed; "
              f"reading with {route.voice} instead (python -m vibetts.model_setup "
              f"--{route.missing})", file=sys.stderr)
    t0 = time.perf_counter()
    engine = EngineHolder().get(s, announce=False, voice=route.voice, lang=route.lang)  # loads, warms it up
    print(f"model loaded in {time.perf_counter() - t0:.2f}s (voice {route.voice}, "
          f"language {route.lang})", flush=True)
    if out:
        req = ExportRequest(text, Path(out), route.voice, None, route.lang, None,
                            cfg.export.mp3_bitrate, markdown, s.volume, True, title)
        t0 = time.perf_counter()
        try:
            result = run_export(engine, s, req, Path.cwd(), fmt_default=cfg.export.format,
                                bitrate_default=cfg.export.mp3_bitrate)
        except (ValueError, OSError, RuntimeError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        took = max(time.perf_counter() - t0, 1e-6)
        print(f"wrote {result.path}: {result.seconds:.2f}s audio in {took:.2f}s "
              f"({result.seconds / took:.1f}x real time)", flush=True)
        return 0
    started = threading.Event()
    errors: list[str] = []
    t0 = time.perf_counter()

    def on_start(req: Any) -> None:
        print(f"first audio after {time.perf_counter() - t0:.2f}s", flush=True)
        started.set()

    speaker = Speaker(lambda: engine, on_start=on_start,
                      on_done=lambda req, err: errors.append(err) if err else None)
    speaker.speak_and_wait(SpeakRequest(chunks, route.voice, s.speed, s.sentence_pause, s.volume,
                                        s.device, route.lang))
    if errors:
        print(f"error: {errors[0]}", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------- entry point

def _set_dpi_aware() -> None:
    """Per-monitor DPI awareness; must run before any Tk window exists."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vibetts", description="Read selected text aloud")
    parser.add_argument("--config", help="path to config.toml")
    parser.add_argument("--console", action="store_true", help="also log to stderr")
    parser.add_argument("--version", action="store_true")
    parser.add_argument("--hidden", action="store_true",
                        help="start in the tray without opening the settings window")
    parser.add_argument("--say", metavar="TEXT", help="speak TEXT and exit (no tray)")
    parser.add_argument("--doc", metavar="PATH",
                        help="speak a document (.txt .md .html .docx .epub .pdf) and exit")
    parser.add_argument("--out", "--wav", dest="out", metavar="PATH",
                        help="with --say / --doc: write an audio file (.wav or .mp3) instead")
    parser.add_argument("--voice", metavar="ID",
                        help="with --say / --doc: the voice (af_heart, supertonic:F1, higgs:F1, kitten:giulia ...); "
                             "default: the configured voice of the text's language")
    parser.add_argument("--lang", metavar="CODE",
                        help="with --say / --doc: the language of the text (e.g. hr); "
                             "default: detected")
    parser.add_argument("--open", metavar="PATH",
                        help="open a book (.epub .txt ...) in the reader; used by the Windows "
                             "Open with registration")
    parser.add_argument("--mcp-only", action="store_true",
                        help="headless: serve the MCP tools for agents (no tray, hotkey or UI; "
                             "MCP is forced on) until Ctrl+C")
    parser.add_argument("--port", type=int, metavar="N",
                        help="with --mcp-only: MCP port (default: [mcp] port)")
    args = parser.parse_args(argv)
    if args.port is not None and not args.mcp_only:
        parser.error("--port needs --mcp-only")
    if args.mcp_only and (args.say is not None or args.doc is not None):
        parser.error("--mcp-only cannot be combined with --say or --doc")
    if args.open is not None and (args.mcp_only or args.say is not None or args.doc is not None):
        parser.error("--open cannot be combined with --mcp-only, --say or --doc")
    if args.say is not None and args.doc is not None:
        parser.error("use either --say or --doc")
    if args.out and args.say is None and args.doc is None:
        parser.error("--out needs --say TEXT or --doc PATH")
    if (args.voice or args.lang) and args.say is None and args.doc is None:
        parser.error("--voice and --lang need --say TEXT or --doc PATH")
    if args.version:
        print(f"vibetts {__version__}")
        return 0
    if args.config:
        os.environ["VIBETTS_CONFIG"] = str(Path(args.config).resolve())
    inst = None
    try:
        log_path = setup_logging(console=args.console)
        log.info("VibeTTS %s starting; log=%s", __version__, log_path)
        if args.mcp_only:
            return run_mcp_only(load_config(), args.port)
        if args.say is not None:
            return say(load_config(), args.say, args.out, voice=args.voice, lang=args.lang)
        if args.doc is not None:
            from . import docload

            try:
                doc = docload.extract_text(args.doc)
            except docload.DocumentError as e:
                print(f"error: {e}", file=sys.stderr)
                return 1
            return say(load_config(), doc.text, args.out, doc.title, doc.markdown,
                       voice=args.voice, lang=args.lang)
        _set_dpi_aware()
        from .single_instance import SingleInstance
        inst = SingleInstance()
        if not inst.acquire():
            if args.open is not None:
                reader = load_config().reader
                if reader.enabled and forward_open(reader.port, args.open):
                    log.info("another VibeTTS instance is running; it opens the book")
                    inst.close()
                    inst = None
                    return 0
                log.warning("could not hand the book to the running instance; showing its window")
            log.info("another VibeTTS instance is running; asked it to show settings")
            inst.signal_show()
            inst.close()
            inst = None
            return 0
        cfg = load_config()
        log.info("effective hotkey=%s read_language=%s languages=%d primary=%s speed=%s",
                 cfg.hotkey.read, cfg.speech.read_language,
                 len(enabled_languages(cfg.speech)), primary_voice(cfg.speech), cfg.speech.speed)
        TTSApp(cfg, start_hidden=args.hidden, instance=inst,
               open_path=str(Path(args.open).resolve()) if args.open else None).run()
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception:
        log.exception("fatal error")
        return 1
    finally:
        if inst is not None:
            try:
                inst.close()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
