"""Settings window (tkinter + sv-ttk). Lives on the overlay's Tk root / Tk thread."""
from __future__ import annotations

import copy
import ctypes
import logging
import os
import sys
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

from . import docload, model_setup
from .config import (ALL_LANGUAGES, DEFAULT_KOKORO_VOICES, DEFAULT_LANGUAGE_VOICES,
                     DEFAULT_SUPERTONIC_VOICE, EXPORT_FORMATS, EXTENSION_ID_RE, HIGGS_LANGUAGES,
                     HIGGS_PREFIX, HIGGS_PRESETS, HIGGS_TEMPERATURE_RANGE, HIGGS_VOICE_NAME_RE,
                     KITTEN_LANGUAGES, KOKORO_LANGUAGES, LANGUAGE_NAMES,
                     MCP_DEFAULT_PORT, MP3_BITRATES, READ_AUTO, READER_DEFAULT_PORT, ROOT,
                     SUPERTONIC_LANGUAGES, SUPERTONIC_PREFIX, SUPERTONIC_STEPS_RANGE,
                     SUPERTONIC_VOICES, Config, export_folder, is_higgs_voice, is_kitten_voice,
                     is_supertonic_voice, kitten_voice_ids, kokoro_voice_lang, resolve_path,
                     snap_bitrate, voice_fits_language)
from .export import ExportBusy, ExportCancelled, ExportProgress, ExportRequest
from .hotkeys import parse_chord
from .tts import voice_label

try:  # optional: UI still works (with the stock ttk theme) without it
    import sv_ttk
except ImportError:  # pragma: no cover
    sv_ttk = None

log = logging.getLogger(__name__)

TABS = ("general", "voice", "export", "kokoro", "supertonic", "kitten", "higgs", "mcp", "reader",
        "about")
TAB_TITLES = {"general": "General", "voice": "Voice", "export": "Export", "kokoro": "Kokoro",
              "supertonic": "Supertonic", "kitten": "Kitten", "higgs": "Higgs", "mcp": "Agents (MCP)",
              "reader": "Reader", "about": "About"}
SCROLL_TABS = ("voice", "export", "reader")
PILL_POSITIONS = ("top", "bottom")
SAMPLE_TEXT = ("Hello! This is how VibeTTS sounds. Select any text, press the hotkey, "
               "and I will read it aloud.")
HOTKEY_HELP = ("Press once to read the selected text, again (or Esc) to stop. Join keys "
               "with +, e.g. alt+win. Names: ctrl, alt, shift, win, caps_lock, space, f1..f24, "
               "a..z, 0..9. Sides: ctrl_r, lwin, rshift.")


# ---------------------------------------------------------------- pure form mapping

def _num(v: float) -> str:
    return f"{v:g}"


def _basename(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def model_choice(model_path: str) -> str:
    """'int8' / 'fp32' for the known files, else the file name."""
    name = _basename(model_path)
    for key, (filename, _) in model_setup.MODELS.items():
        if name == filename:
            return key
    return name


EXPORT_CHARS_PER_SECOND = 15.0  # rough speech rate at speed 1.0, for the length estimate
AUTO_VOICE = "Auto (as configured)"
MCP_NOTE = ("Listens on 127.0.0.1 only. Agents can read text aloud and write .wav/.mp3 "
            "files. Off by default.")
MCP_TOOLS = "Tools: synthesize_to_file, speak, list_voices, stop."


def mcp_url(port: Any) -> str:
    return f"http://127.0.0.1:{str(port).strip() or MCP_DEFAULT_PORT}/mcp"


def mcp_command(url: str) -> str:
    return f"claude mcp add --transport http vibetts {url}"


def mcp_snippet(url: str) -> str:
    return '{"mcpServers": {"vibetts": {"type": "http", "url": "' + url + '"}}}'


READER_NOTE = ("Reads books (.epub, .txt) in your browser and plays them on this PC. "
               "Listens on 127.0.0.1 only.")
EXTENSION_STEPS = ("To read web pages aloud with the Chrome extension: 1. open chrome://extensions, "
                   "2. turn on Developer mode, 3. choose Load unpacked and pick the extension "
                   "folder.")
ASSOC_NOTE = ("Windows does not let an app make itself the default. After registering, right-click "
              "a book in Explorer, choose Open with > VibeTTS > Always, or pick the default app "
              "yourself.")
ASSOC_EXTS = (".epub", ".txt")


def reader_url(port: Any) -> str:
    return f"http://127.0.0.1:{str(port).strip() or READER_DEFAULT_PORT}/"


def parse_extension_ids(text: Any) -> list[str]:
    """'id1, id2' -> ['id1', 'id2'] (lower case, no duplicates); ValueError for a bad id."""
    ids: list[str] = []
    for part in str(text or "").replace(";", ",").replace(" ", ",").split(","):
        ext_id = part.strip().lower()
        if not ext_id:
            continue
        if not EXTENSION_ID_RE.match(ext_id):
            raise ValueError(f"Extension id {part.strip()!r} is not valid "
                             "(32 letters a..p, as shown on chrome://extensions)")
        if ext_id not in ids:
            ids.append(ext_id)
    return ids


def estimate_text(text: str, speed: float = 1.0) -> str:
    n = len(text.strip())
    minutes = n / EXPORT_CHARS_PER_SECOND / max(speed, 0.1) / 60.0
    if n == 0:
        about = "0 min"
    elif minutes < 1:
        about = "under 1 min"
    else:
        about = f"{round(minutes)} min"
    return f"{n:,} characters · about {about} of audio"


def _clock(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


READ_AUTO_LABEL = "Auto (detect language)"
EXPORT_LANG_AUTO = "Auto"
ENGINE_SUPERTONIC, ENGINE_KOKORO, ENGINE_HIGGS, ENGINE_OFF = (
    "Supertonic", "Kokoro", "Higgs", "Off")
ENGINE_KITTEN = "Kitten"
OFF_SUFFIX = " (off)"
SUPERTONIC_NOTE = ("Supertonic 3 by Supertone: 31 languages, about 400 MB. "
                   "Model licence OpenRAIL-M.")
SUPERTONIC_HINT = "Download Supertonic in the Supertonic tab"
HIGGS_VOICE_HINT = "Download Higgs in the Higgs tab"
KITTEN_NOTE = ("Kitten TTS 2 Mini by KittenML: 15 languages, about 154 MB. A shared English name "
               "(such as Eleanor) in another language's row speaks that row's language. Licence "
               "not confirmed: the model card says Apache-2.0, but the project README points to "
               "the Stellon Labs Community License, so anyone planning commercial use must check "
               "with KittenML first.")
KITTEN_VOICE_HINT = "Download Kitten in the Kitten tab"
HIGGS_NOTE = ("Higgs Audio v3 by Boson AI: about 94 languages and voice cloning from your own "
              "clips. About 3.85 GB download and about 5 GB of RAM while loaded. It is slower "
              "than real time on a CPU, so live reads pause between sentences (exports are "
              "unaffected). Licence: Boson Higgs Audio v3 Research and Non-Commercial License: "
              "personal use only; commercial use needs a licence from Boson AI.")
HIGGS_TEST_TEXT = "Hello! This is how this voice sounds."
HIGGS_STEP = 0.05
VOICES_HINT = ("Auto detects the language of each read and uses that language's voice. "
               "Set a language to Off to stop detecting it.")
LAST_LANGUAGE_NOTE = "At least one language must stay on."
# every language, English first, then by display name: English name -> code
LANGUAGE_CODES: dict[str, str] = {"English": "en", **dict(sorted(
    ((name, code) for code, name in LANGUAGE_NAMES.items() if code != "en"),
    key=lambda kv: kv[0]))}
FOLLOW_KEYS = ("language_voices", "read_language")


def read_label(code: str) -> str:
    """'auto' -> 'Auto (detect language)', 'hr' -> 'Always Croatian'."""
    if code == READ_AUTO:
        return READ_AUTO_LABEL
    return f"Always {LANGUAGE_NAMES.get(code, code)}"


def read_from_label(label: Any) -> str:
    """'Always Croatian' -> 'hr', 'Auto (detect language)' -> 'auto'; unknown text is kept."""
    text = str(label or "").strip()
    if text == READ_AUTO_LABEL:
        return READ_AUTO
    if text.startswith("Always ") and text[7:] in LANGUAGE_CODES:
        return LANGUAGE_CODES[text[7:]]
    return text


def language_label(code: str, voice: str) -> str:
    """Language combo entry: the display name, marked '(off)' when its voice is Off."""
    name = LANGUAGE_NAMES[code]
    return name if voice else name + OFF_SUFFIX


def language_from_label(label: Any) -> str:
    """'Croatian (off)' -> 'hr'; '' when the text is not a language."""
    text = str(label or "").strip()
    if text.endswith(OFF_SUFFIX):
        text = text[: -len(OFF_SUFFIX)]
    return LANGUAGE_CODES.get(text, "")


def engine_choices(code: str) -> list[str]:
    """Each engine is offered only for the languages it reads."""
    return [*([ENGINE_SUPERTONIC] if code in SUPERTONIC_LANGUAGES else []),
            *([ENGINE_KOKORO] if code in KOKORO_LANGUAGES.values() else []),
            *([ENGINE_KITTEN] if code in KITTEN_LANGUAGES else []),
            *([ENGINE_HIGGS] if code in HIGGS_LANGUAGES else []),
            ENGINE_OFF]


def engine_of(voice: str) -> str:
    if not voice:
        return ENGINE_OFF
    if is_supertonic_voice(voice):
        return ENGINE_SUPERTONIC
    if is_kitten_voice(voice):
        return ENGINE_KITTEN
    return ENGINE_HIGGS if is_higgs_voice(voice) else ENGINE_KOKORO


_detectable: set[str] | None = None


def detectable_languages() -> set[str]:
    """Language codes automatic detection can recognise (py3langid's model); every code when
    that cannot be read, so no hint is shown."""
    global _detectable
    if _detectable is None:
        try:
            from . import langdetect
            fn = getattr(langdetect, "detectable_languages", None)
            if fn is not None:
                _detectable = set(fn())
            else:
                _detectable = set(langdetect._get_identifier()._full_model[2])
        except Exception:
            log.debug("could not list detectable languages", exc_info=True)
            return set(ALL_LANGUAGES)
    return _detectable


def _voice_token(raw: Any) -> str:
    """Voice id from a combo entry ('af_heart  Heart (American English, female)' -> 'af_heart')."""
    return str(raw or "").strip().split(" ", 1)[0]


def _start_thread(fn: Callable[[], None]) -> None:
    threading.Thread(target=fn, name="vibetts-worker", daemon=True).start()


def form_from_config(cfg: Config) -> dict[str, Any]:
    """Flat dict of everything the form edits (numbers as strings, as typed in entries)."""
    s, sel = cfg.speech, cfg.selection
    return {
        "hotkey_read": cfg.hotkey.read,
        "copy_timeout_ms": str(sel.copy_timeout_ms),
        "fallback_to_clipboard": bool(sel.fallback_to_clipboard),
        "restore_clipboard": bool(sel.restore_clipboard),
        "clean_markdown": bool(sel.clean_markdown),
        "max_chars": str(sel.max_chars),
        "show_pill": bool(cfg.ui.show_pill),
        "pill_position": cfg.ui.pill_position,
        "model": model_choice(s.model),
        "language_voices": dict(s.language_voices),
        "read_language": s.read_language,
        "supertonic_steps": str(s.supertonic_steps),
        "higgs_temperature": _num(s.higgs_temperature),
        "speed": _num(s.speed),
        "sentence_pause": _num(s.sentence_pause),
        "volume": _num(s.volume),
        "device": s.device,
        "preload": bool(s.preload),
        "export_folder": cfg.export.folder,
        "export_format": cfg.export.format,
        "mp3_bitrate": str(cfg.export.mp3_bitrate),
        "mcp_enabled": bool(cfg.mcp.enabled),
        "mcp_port": str(cfg.mcp.port),
        "mcp_max_chars": str(cfg.mcp.max_chars),
        "reader_enabled": bool(cfg.reader.enabled),
        "reader_port": str(cfg.reader.port),
        "reader_library_folder": cfg.reader.library_folder,
        "reader_max_chars": str(cfg.reader.max_chars),
        "reader_extension_ids": ", ".join(cfg.reader.extension_ids),
    }


def _int(form: dict, key: str, label: str, minimum: int = 0,
         maximum: int | None = None) -> int:
    raw = str(form.get(key, "")).strip()
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{label} must be a whole number (got {raw!r})") from None
    if value < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must be at most {maximum}")
    return value


def _float(form: dict, key: str, label: str, minimum: float = 0.0,
           maximum: float | None = None) -> float:
    raw = str(form.get(key, "")).strip()
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{label} must be a number (got {raw!r})") from None
    if value != value or value < minimum:
        raise ValueError(f"{label} must be at least {_num(minimum)}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must be at most {_num(maximum)}")
    return value


def _choice(form: dict, key: str, label: str, options: tuple[str, ...]) -> str:
    value = str(form.get(key, "")).strip()
    if value not in options:
        raise ValueError(f"{label} must be one of: {', '.join(options)}")
    return value


def _language_voices(form: dict) -> dict[str, str]:
    """The per-language voices of the form: '' (Off) or a voice that can read that language."""
    raw = form.get("language_voices")
    if not isinstance(raw, dict):
        raise ValueError("Voices must be a language -> voice table")
    voices: dict[str, str] = {}
    for code in ALL_LANGUAGES:
        voice = _voice_token(raw.get(code, DEFAULT_LANGUAGE_VOICES[code]))
        if voice and not voice_fits_language(voice, code):
            raise ValueError(f"{LANGUAGE_NAMES[code]} voice '{voice}' cannot read "
                             "that language")
        voices[code] = voice
    if not any(voices.values()):
        raise ValueError("Turn at least one language on")
    return voices


def config_from_form(base: Config, form: dict[str, Any]) -> Config:
    """Apply `form` onto a deep copy of `base`; ValueError (readable text) on invalid input."""
    cfg = copy.deepcopy(base)
    chord = str(form.get("hotkey_read", "")).strip()
    parse_chord(chord)  # raises ValueError with a readable message
    cfg.hotkey.read = chord

    sel = cfg.selection
    sel.copy_timeout_ms = _int(form, "copy_timeout_ms", "Copy timeout (ms)", 50)
    sel.fallback_to_clipboard = bool(form.get("fallback_to_clipboard"))
    sel.restore_clipboard = bool(form.get("restore_clipboard"))
    sel.clean_markdown = bool(form.get("clean_markdown"))
    sel.max_chars = _int(form, "max_chars", "Maximum characters", 0)
    cfg.ui.show_pill = bool(form.get("show_pill"))
    cfg.ui.pill_position = _choice(form, "pill_position", "Pill position", PILL_POSITIONS)

    s = cfg.speech
    choice = str(form.get("model", "")).strip()
    if choice in model_setup.MODELS:
        filename = model_setup.MODELS[choice][0]
        old = s.model
        cut = max(old.rfind("/"), old.rfind("\\"))
        s.model = (old[: cut + 1] + filename) if cut >= 0 else filename
    elif choice != _basename(base.speech.model):
        raise ValueError("Pick a voice model")
    s.language_voices = _language_voices(form)
    read = read_from_label(form.get("read_language", READ_AUTO))
    if read != READ_AUTO and not s.language_voices.get(read):
        raise ValueError("Read must be Auto or one of the languages that is on")
    s.read_language = read
    s.supertonic_steps = _int(form, "supertonic_steps", "Quality steps",
                              SUPERTONIC_STEPS_RANGE[0], SUPERTONIC_STEPS_RANGE[1])
    s.higgs_temperature = _float(form, "higgs_temperature", "Higgs temperature",
                                 HIGGS_TEMPERATURE_RANGE[0], HIGGS_TEMPERATURE_RANGE[1])
    s.speed = _float(form, "speed", "Speed", 0.5, 2.0)
    s.sentence_pause = _float(form, "sentence_pause", "Pause between sentences (s)", 0.0, 3.0)
    s.volume = _float(form, "volume", "Volume", 0.0, 1.0)
    s.device = str(form.get("device", "")).strip()
    s.preload = bool(form.get("preload"))

    cfg.export.folder = str(form.get("export_folder", "")).strip()
    cfg.export.format = _choice(form, "export_format", "Export format", EXPORT_FORMATS)
    cfg.export.mp3_bitrate = snap_bitrate(_int(form, "mp3_bitrate", "MP3 bitrate (kbps)", 1))
    cfg.mcp.enabled = bool(form.get("mcp_enabled"))
    cfg.mcp.port = _int(form, "mcp_port", "MCP port", 1024, 65535)
    cfg.mcp.max_chars = _int(form, "mcp_max_chars", "MCP maximum characters", 0)
    cfg.reader.enabled = bool(form.get("reader_enabled"))
    cfg.reader.port = _int(form, "reader_port", "Reader port", 1024, 65535)
    folder = str(form.get("reader_library_folder", "")).strip()
    if not folder:
        raise ValueError("Library folder must not be empty")
    cfg.reader.library_folder = folder
    cfg.reader.max_chars = _int(form, "reader_max_chars", "Reader maximum characters", 0)
    cfg.reader.extension_ids = parse_extension_ids(form.get("reader_extension_ids", ""))
    return cfg


# ---------------------------------------------------------------- hooks

def _not_supported() -> Any:
    raise RuntimeError("Not supported")


@dataclass
class SettingsHooks:
    get_config: Callable[[], Config]
    apply: Callable[[Config], str | None]
    is_autostart: Callable[[], bool]
    set_autostart: Callable[[bool], None]
    set_show_on_start: Callable[[bool], None]
    models_dir: Callable[[], Path]
    voices: Callable[[], list[str]]
    output_devices: Callable[[], list[str]]
    play_test: Callable[[Config, str, str], None]  # (config, text, language code)
    stop: Callable[[], None]
    open_logs: Callable[[], None]
    open_config: Callable[[], None]
    version: str = ""
    # export (blocking: the window runs them on a worker thread) and the MCP server
    load_document: Callable[[str], Any] = lambda path: _not_supported()  # -> docload.Document
    export_audio: Callable[..., Any] = lambda req, progress=None, cancel=None: _not_supported()
    cancel_export: Callable[[], None] = lambda: None
    mp3_available: Callable[[], bool] = lambda: False
    mcp_status: Callable[[], dict] = lambda: {"enabled": False, "running": False, "url": "",
                                              "error": ""}
    open_folder: Callable[[Path], None] = lambda path: None
    # book reader, Chrome extension and "Open with" registration (VTF-07)
    reader_status: Callable[[], dict] = lambda: {"enabled": False, "running": False, "url": "",
                                                 "error": ""}
    open_reader: Callable[[], None] = lambda: None
    extension_folder: Callable[[], Path] = lambda: ROOT / "extension"
    registered_exts: Callable[[], list[str]] = lambda: []
    register_files: Callable[[list[str]], None] = lambda exts: None
    unregister_files: Callable[[], None] = lambda: None
    open_default_apps: Callable[[], None] = lambda: None
    # Supertonic model files (download / delete run from the Supertonic tab)
    supertonic_dir: Callable[[], Path] = lambda: ROOT / "models" / "supertonic-3"
    supertonic_present: Callable[[], bool] = lambda: False
    supertonic_changed: Callable[[], None] = lambda: None
    # Kitten model files (download / delete run from the Kitten tab)
    kitten_dir: Callable[[], Path] = lambda: ROOT / "models" / "kitten-tts-2-mini"
    kitten_present: Callable[[], bool] = lambda: False
    kitten_changed: Callable[[], None] = lambda: None
    # Higgs model files and the user's own voice clips (the Higgs tab)
    higgs_dir: Callable[[], Path] = lambda: ROOT / "models" / "higgs-audio-v3"
    higgs_present: Callable[[], bool] = lambda: False
    higgs_changed: Callable[[], None] = lambda: None  # after download / delete / voice add / delete
    higgs_voices_dir: Callable[[], Path] = lambda: ROOT / "models" / "higgs-voices"


# ---------------------------------------------------------------- win32 / theme helpers

def _windows_dark() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg
        with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
            return winreg.QueryValueEx(k, "AppsUseLightTheme")[0] == 0
    except Exception:
        return False


def _fmt_size(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.1f} GB"
    return f"{n / 1e6:.0f} MB"


GWL_EXSTYLE = -20
WS_EX_APPWINDOW = 0x00040000
WS_EX_TOOLWINDOW = 0x00000080
SWP_FLAGS = 0x1 | 0x2 | 0x4 | 0x10 | 0x20  # nosize nomove nozorder noactivate framechanged

FILE_ROWS = {"int8": "Model int8 (recommended)", "fp32": "Model fp32", "voices": "Voices"}


class ScrollableFrame(ttk.Frame):
    """A frame whose `body` scrolls vertically (mouse wheel while the pointer is over it)."""

    def __init__(self, master: tk.Misc, height: int = 480):
        super().__init__(master)
        bg = None
        try:
            bg = ttk.Style().lookup("TFrame", "background") or None
        except tk.TclError:
            pass
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0, height=height,
                                **({"background": bg} if bg else {}))
        bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.body = ttk.Frame(self.canvas, padding=12)
        self._window = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", lambda e: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(
            self._window, width=e.width))
        self.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
        self.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _wheel(self, event: tk.Event) -> None:
        try:
            first, last = self.canvas.yview()
            if first > 0.0 or last < 1.0:
                self.canvas.yview_scroll(int(-event.delta / 120), "units")
        except tk.TclError:
            pass


class SettingsWindow:
    def __init__(self, root: tk.Misc, hooks: SettingsHooks,
                 post: Callable[[Callable[[], None]], None],
                 spawn: Callable[[Callable[[], None]], None] = _start_thread):
        self.root = root
        self.hooks = hooks
        self._post = post
        self._spawn = spawn
        self.top: tk.Toplevel | None = None
        self._vars: dict[str, tk.Variable] = {}
        self._snapshot: dict[str, Any] = {}
        self._icon: Any = None
        self._dark = False
        self._busy = False
        self._cancel = threading.Event()
        self._export_busy = False
        self._export_cancel = threading.Event()
        self._export_title = ""
        self._export_markdown = True
        self._st_busy = False
        self._st_cancel = threading.Event()
        self._st_sync = False
        self._kt_busy = False
        self._kt_cancel = threading.Event()
        self._hg_busy = False
        self._hg_cancel = threading.Event()
        self._hg_sync = False
        self._hg_adding = False
        self._hg_dialog: tk.Toplevel | None = None
        self._hg_voices: list[str] = []
        # the Voices section: the edited language -> voice table, the language shown in the
        # Language/Engine/Voice combos, the Kokoro voices on disk, and each row's last
        # Supertonic voice (so Supertonic -> Off -> Supertonic keeps it)
        self._lang_voices: dict[str, str] = dict(DEFAULT_LANGUAGE_VOICES)
        self._sel_code = "en"
        self._kokoro_voices: list[str] = []
        self._st_memory: dict[str, str] = {}
        self._hg_memory: dict[str, str] = {}
        self._kt_memory: dict[str, str] = {}
        self._voice_sync = False

    # -- public -----------------------------------------------------------
    def is_visible(self) -> bool:
        top = self.top
        try:
            return bool(top is not None and top.winfo_exists() and top.state() == "normal")
        except tk.TclError:
            return False

    def show(self, tab: str | None = None, banner: str | None = None,
             download: bool = False) -> None:
        """Show the window; with `download`, also start fetching the missing model files."""
        if self.top is None:
            self._build()
        top = self.top
        assert top is not None
        self._populate()
        self._set_banner(banner)
        self._fit()
        if tab in TABS:
            self._nb.select(TABS.index(tab))
        top.deiconify()
        if top.state() == "iconic":
            top.state("normal")
        top.lift()
        try:
            top.attributes("-topmost", True)
            top.after(300, lambda: self._untopmost())
            top.focus_force()
        except tk.TclError:
            pass
        if download and tab == "supertonic":
            self._st_download()
        elif download and tab == "kitten":
            self._kt_download()
        elif download and tab == "higgs":
            self._hg_download()
        elif download and not self._busy:
            self._nb.select(TABS.index("kokoro"))
            self._download_missing()

    def refresh(self) -> None:
        """Re-read voices / model status (e.g. after the model finished loading or a tray
        change). Form fields the user has not edited follow the saved config."""
        if self.top is not None:
            self._safe_ui(self._follow_config)
            self._safe_ui(self._refresh_files)
            self._safe_ui(self._refresh_supertonic)
            self._safe_ui(self._refresh_kitten)
            self._safe_ui(self._refresh_higgs)
            self._safe_ui(self._load_voices)
            self._safe_ui(self._refresh_export)
            self._safe_ui(self._refresh_mcp)
            self._safe_ui(self._refresh_reader)

    def _follow_config(self) -> None:
        form = form_from_config(self.hooks.get_config())
        collected = self._collect()
        for key in FOLLOW_KEYS:
            if collected.get(key) == self._snapshot.get(key):
                self._set_form_var(key, form[key])
                self._snapshot[key] = form[key]

    def _fit(self) -> None:
        top = self.top
        if top is None:
            return
        try:
            top.update_idletasks()
            cap = max(400, top.winfo_screenheight() - 90)
            req_h = min(top.winfo_reqheight(), cap)
            req_w = top.winfo_reqwidth()
            top.minsize(req_w, req_h)
            top.geometry(f"{max(top.winfo_width(), req_w)}x{max(top.winfo_height(), req_h)}")
        except tk.TclError:
            pass

    def hide(self) -> None:
        if self.top is not None:
            try:
                self.top.withdraw()
            except tk.TclError:
                pass

    def close_requested(self) -> None:
        """X button / Close: prompt when dirty, then hide to tray."""
        if self.top is None:
            return
        if self._is_dirty():
            answer = messagebox.askyesnocancel("VibeTTS", "Save changes?", parent=self.top)
            if answer is None:
                return
            if answer and not self.save():
                return
        self.hide()

    # -- building -----------------------------------------------------------
    def _untopmost(self) -> None:
        try:
            if self.top is not None:
                self.top.attributes("-topmost", False)
        except tk.TclError:
            pass

    def _build(self) -> None:
        self._dark = _windows_dark()
        if sv_ttk is not None:
            try:
                sv_ttk.set_theme("dark" if self._dark else "light")
                # <<ThemeChanged>> is not delivered while the root is withdrawn, so the theme's
                # palette (frame/label backgrounds) would stay unset; apply it explicitly.
                self.root.tk.eval("configure_colors")
            except Exception:
                log.exception("could not apply sv-ttk theme")
        top = tk.Toplevel(self.root)
        self.top = top
        top.withdraw()
        top.title("VibeTTS Settings")
        scale = 1.0
        try:
            scale = max(1.0, float(top.winfo_fpixels("1i")) / 96.0)
        except tk.TclError:
            pass
        top.geometry(f"{int(680 * scale)}x{min(int(700 * scale), top.winfo_screenheight() - 90)}")
        top.protocol("WM_DELETE_WINDOW", self.close_requested)
        self._set_icon()

        outer = ttk.Frame(top, padding=10)
        outer.pack(fill="both", expand=True)

        self._banner = tk.Label(outer, text="", bg="#fff3bf", fg="#5c4400", anchor="w",
                                justify="left", padx=10, pady=6, wraplength=int(600 * scale))

        bottom = ttk.Frame(outer)
        bottom.pack(side="bottom", fill="x", pady=(10, 0))
        self._show_start = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            bottom, text="Show this window when VibeTTS starts", variable=self._show_start,
            command=self._on_show_start).pack(side="left")
        ttk.Button(bottom, text="Close", command=self.close_requested).pack(side="right")
        ttk.Button(bottom, text="Save", style="Accent.TButton" if sv_ttk else "TButton",
                   command=self.save).pack(side="right", padx=(0, 8))
        self._status = ttk.Label(outer, text="")
        self._status.pack(side="bottom", fill="x", pady=(6, 0))

        self._nb = ttk.Notebook(outer)
        self._nb.pack(side="top", fill="both", expand=True)
        frames = {}
        for name in TABS:
            if name in SCROLL_TABS:  # the tall tabs scroll instead of growing the window
                holder = ScrollableFrame(self._nb, height=int(480 * scale))
                self._nb.add(holder, text=TAB_TITLES[name])
                frames[name] = holder.body
                continue
            f = ttk.Frame(self._nb, padding=12)
            self._nb.add(f, text=TAB_TITLES[name])
            frames[name] = f
        self._build_general(frames["general"])
        self._build_voice(frames["voice"])
        self._build_export(frames["export"])
        self._build_kokoro(frames["kokoro"])
        self._build_supertonic(frames["supertonic"])
        self._build_kitten(frames["kitten"])
        self._build_higgs(frames["higgs"])
        self._build_mcp(frames["mcp"])
        self._build_reader(frames["reader"])
        self._build_about(frames["about"])
        top.update_idletasks()
        self._win32_polish()

    def _set_icon(self) -> None:
        try:
            from PIL import ImageTk
            from .tray import make_icon
            img = make_icon("#e8e8e8" if self._dark else "#2b2b2b").resize((32, 32))
            self._icon = ImageTk.PhotoImage(img, master=self.top)
            self.top.iconphoto(False, self._icon)  # type: ignore[union-attr]
        except Exception:
            log.debug("window icon failed", exc_info=True)

    def _win32_polish(self) -> None:
        if sys.platform != "win32" or self.top is None:
            return
        try:
            user32 = ctypes.windll.user32
            user32.GetWindowLongW.restype = ctypes.c_long
            hwnd = user32.GetParent(self.top.winfo_id()) or self.top.winfo_id()
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            style = (style | WS_EX_APPWINDOW) & ~WS_EX_TOOLWINDOW
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
            user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0, SWP_FLAGS)
            if self._dark:
                value = ctypes.c_int(1)
                ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    hwnd, 20, ctypes.byref(value), ctypes.sizeof(value))
        except Exception:
            log.debug("win32 window polish failed", exc_info=True)

    # -- widget helpers ---------------------------------------------------------
    def _var(self, key: str, value: Any) -> tk.Variable:
        var: tk.Variable = tk.BooleanVar(value=value) if isinstance(value, bool) \
            else tk.StringVar(value=value)
        self._vars[key] = var
        return var

    def _entry(self, parent, row: int, label: str, key: str, width: int = 12,
               hint: str | None = None) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3, padx=(0, 10))
        e = ttk.Entry(parent, textvariable=self._var(key, ""), width=width)
        e.grid(row=row, column=1, sticky="w", pady=3)
        if hint:
            ttk.Label(parent, text=hint, foreground="gray").grid(
                row=row, column=2, sticky="w", padx=8)
        return e

    def _combo(self, parent, row: int, label: str, key: str, values, width: int = 24,
               readonly: bool = False) -> ttk.Combobox:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3, padx=(0, 10))
        cb = ttk.Combobox(parent, textvariable=self._var(key, ""), values=list(values),
                          width=width, state="readonly" if readonly else "normal")
        cb.grid(row=row, column=1, columnspan=2, sticky="w", pady=3)
        return cb

    def _check(self, parent, row: int, label: str, key: str, span: int = 3) -> ttk.Checkbutton:
        cb = ttk.Checkbutton(parent, text=label, variable=self._var(key, False))
        cb.grid(row=row, column=0, columnspan=span, sticky="w", pady=3)
        return cb

    # -- General -----------------------------------------------------------------
    def _build_general(self, f: ttk.Frame) -> None:
        hk = ttk.LabelFrame(f, text="Hotkey", padding=10)
        hk.pack(fill="x")
        self._entry(hk, 0, "Read aloud", "hotkey_read", width=24)
        self._chord_msg = ttk.Label(hk, text="", foreground="#d33")
        self._chord_msg.grid(row=0, column=2, sticky="w", padx=8)
        ttk.Label(hk, text=HOTKEY_HELP, foreground="gray", wraplength=580,
                  justify="left").grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 6))
        self._vars["hotkey_read"].trace_add("write", lambda *_: self._check_chord())
        self._autostart = tk.BooleanVar(value=False)
        ttk.Checkbutton(hk, text="Launch at login", variable=self._autostart,
                        command=self._on_autostart).grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))

        sel = ttk.LabelFrame(f, text="Selected text", padding=10)
        sel.pack(fill="x", pady=(10, 0))
        self._check(sel, 0, "Nothing selected: read the clipboard instead",
                    "fallback_to_clipboard")
        self._check(sel, 1, "Put the previous clipboard content back after copying",
                    "restore_clipboard")
        self._check(sel, 2, "Skip markdown symbols and say \"link\" for web addresses",
                    "clean_markdown")
        self._entry(sel, 3, "Copy timeout (ms)", "copy_timeout_ms", 8,
                    hint="raise for slow apps")
        self._entry(sel, 4, "Maximum characters", "max_chars", 8, hint="0 = no limit")

        ui = ttk.LabelFrame(f, text="Status pill", padding=10)
        ui.pack(fill="x", pady=(10, 0))
        self._check(ui, 0, "Show status pill while reading", "show_pill")
        self._combo(ui, 1, "Pill position", "pill_position", PILL_POSITIONS, 10, readonly=True)

    def _check_chord(self) -> None:
        try:
            parse_chord(str(self._vars["hotkey_read"].get()))
            self._chord_msg.configure(text="")
        except ValueError as e:
            self._chord_msg.configure(text=str(e).split(";")[0][:60])

    # -- Voice ----------------------------------------------------------------------
    def _build_voice(self, f: ttk.Frame) -> None:
        vs = ttk.LabelFrame(f, text="Voices", padding=10)
        vs.pack(fill="x")
        self._sel_lang = tk.StringVar()
        self._sel_engine = tk.StringVar()
        self._sel_voice = tk.StringVar()
        rows = (("Language", self._sel_lang), ("Engine", self._sel_engine),
                ("Voice", self._sel_voice))
        combos = []
        for i, (text, var) in enumerate(rows):
            ttk.Label(vs, text=text).grid(row=i, column=0, sticky="w", pady=3, padx=(0, 10))
            cb = ttk.Combobox(vs, textvariable=var, values=[], width=44, state="readonly")
            cb.grid(row=i, column=1, columnspan=2, sticky="w", pady=3)
            combos.append(cb)
        self._lang_combo, self._engine_combo, self._voice_combo = combos
        self._read_combo = self._combo(vs, 3, "Read", "read_language", [READ_AUTO_LABEL], 44,
                                       readonly=True)
        ttk.Label(vs, text=VOICES_HINT, foreground="gray", wraplength=580,
                  justify="left").grid(row=4, column=0, columnspan=3, sticky="w")
        self._supertonic_hint = ttk.Label(vs, text="", foreground="#d33", wraplength=580,
                                          justify="left")
        self._supertonic_hint.grid(row=5, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self._sel_lang.trace_add("write", lambda *_: self._safe_ui(self._on_language_picked))
        self._sel_engine.trace_add("write", lambda *_: self._safe_ui(self._on_engine_picked))
        self._sel_voice.trace_add("write", lambda *_: self._safe_ui(self._on_voice_picked))
        self._sync_voice_rows()

        vo = ttk.LabelFrame(f, text="Playback", padding=10)
        vo.pack(fill="x", pady=(10, 0))
        self._entry(vo, 1, "Speed", "speed", 6, hint="0.5 .. 2.0")
        self._entry(vo, 2, "Pause between sentences (s)", "sentence_pause", 6)
        self._entry(vo, 3, "Volume", "volume", 6, hint="0 .. 1")
        self._device_combo = self._combo(vo, 4, "Output device", "device", [], 44)
        ttk.Label(vo, text="Leave blank for the Windows default speakers.",
                  foreground="gray").grid(row=5, column=1, columnspan=2, sticky="w")

        tf = ttk.LabelFrame(f, text="Try it", padding=8)
        tf.pack(fill="x", pady=(10, 0))
        self._sample = tk.StringVar(value=SAMPLE_TEXT)
        ttk.Entry(tf, textvariable=self._sample).pack(fill="x")
        row = ttk.Frame(tf)
        row.pack(fill="x", pady=(6, 0))
        ttk.Button(row, text="Play", command=self._play_test).pack(side="left")
        ttk.Button(row, text="Stop", command=self._safe_call(
            lambda: self.hooks.stop())).pack(side="left", padx=6)
        self._test_result = ttk.Label(row, text="", wraplength=440, justify="left")
        self._test_result.pack(side="left", padx=10)

    def _kokoro_choices(self, code: str) -> list[str]:
        """Kokoro voices that read `code`: the ones on disk, else that language's default."""
        voices = [v for v in self._kokoro_voices if kokoro_voice_lang(v) == code]
        return voices or ([DEFAULT_KOKORO_VOICES[code]] if code in DEFAULT_KOKORO_VOICES else [])

    def _higgs_choices(self) -> list[str]:
        """Higgs voices to pick: the ones the app lists, else the bundled presets."""
        return self._hg_voices or [HIGGS_PREFIX + n for n in HIGGS_PRESETS]

    def _sync_voice_rows(self) -> None:
        """Redraw the Language/Engine/Voice combos from the edited table, and keep the Read
        choices to the languages that are on (a Read language that went Off falls to Auto)."""
        code, voice = self._sel_code, self._lang_voices.get(self._sel_code, "")
        self._voice_sync = True
        try:
            self._lang_combo.configure(values=[
                language_label(c, self._lang_voices.get(c, "")) for c in LANGUAGE_CODES.values()])
            self._sel_lang.set(language_label(code, voice))
            engine = engine_of(voice)
            self._engine_combo.configure(values=engine_choices(code))
            self._sel_engine.set(engine)
            if engine == ENGINE_SUPERTONIC:
                voices = [SUPERTONIC_PREFIX + v for v in SUPERTONIC_VOICES]
            elif engine == ENGINE_KITTEN:
                voices = kitten_voice_ids(code)
                if voice not in voices:
                    voices.insert(0, voice)
            elif engine == ENGINE_HIGGS:
                voices = list(self._higgs_choices())
                if voice not in voices:
                    voices.insert(0, voice)
            elif engine == ENGINE_KOKORO:
                voices = self._kokoro_choices(code)
                if voice not in voices:
                    voices.insert(0, voice)
            else:
                voices = []
            self._voice_combo.configure(
                values=[f"{v}  {voice_label(v)}" for v in voices],
                state="disabled" if engine == ENGINE_OFF else "readonly")
            self._sel_voice.set(f"{voice}  {voice_label(voice)}" if voice else "")
            on = [c for c in LANGUAGE_CODES.values() if self._lang_voices.get(c, "")]
            labels = [READ_AUTO_LABEL, *(read_label(c) for c in on)]
            self._read_combo.configure(values=labels)
            if self._vars["read_language"].get() not in labels:
                self._vars["read_language"].set(READ_AUTO_LABEL)
        finally:
            self._voice_sync = False
        self._refresh_voice_hint()

    def _on_language_picked(self) -> None:
        if self._voice_sync:
            return
        code = language_from_label(self._sel_lang.get())
        if code:
            self._sel_code = code
            self._sync_voice_rows()

    def _on_engine_picked(self) -> None:
        if self._voice_sync:
            return
        code, old = self._sel_code, self._lang_voices.get(self._sel_code, "")
        engine = str(self._sel_engine.get())
        if engine not in engine_choices(code) or engine == engine_of(old):
            return
        if engine == ENGINE_OFF and sum(1 for v in self._lang_voices.values() if v) <= 1:
            self._sync_voice_rows()  # put the combo back
            self._set_status(LAST_LANGUAGE_NOTE)
            return
        if is_supertonic_voice(old):
            self._st_memory[code] = old
        elif is_higgs_voice(old):
            self._hg_memory[code] = old
        elif is_kitten_voice(old):
            self._kt_memory[code] = old
        if engine == ENGINE_OFF:
            new = ""
        elif engine == ENGINE_KOKORO:
            new = DEFAULT_KOKORO_VOICES[code]
        elif engine == ENGINE_KITTEN:
            new = self._kt_memory.get(code) or kitten_voice_ids(code)[0]
        elif engine == ENGINE_HIGGS:
            new = self._hg_memory.get(code) or self._higgs_choices()[0]
        else:
            new = self._st_memory.get(code, DEFAULT_SUPERTONIC_VOICE)
        self._lang_voices[code] = new
        self._sync_voice_rows()

    def _on_voice_picked(self) -> None:
        if self._voice_sync:
            return
        code, voice = self._sel_code, _voice_token(self._sel_voice.get())
        if voice and voice != self._lang_voices.get(code) and voice_fits_language(voice, code):
            self._lang_voices[code] = voice
            self._sync_voice_rows()

    def _set_form_var(self, key: str, value: Any) -> None:
        """Set a form variable from its config-side value (codes -> display names)."""
        if key == "language_voices":
            self._lang_voices = dict(DEFAULT_LANGUAGE_VOICES) | dict(value)
            self._sync_voice_rows()
            return
        if key == "read_language":
            value = read_label(str(value))
        self._vars[key].set(value)

    def _refresh_voice_hint(self) -> None:
        def present(hook: Callable[[], bool]) -> bool:
            try:
                return bool(hook())
            except Exception:
                return False

        voices = list(self._lang_voices.values())
        lines = []
        if any(is_supertonic_voice(v) for v in voices) and not present(
                self.hooks.supertonic_present):
            lines.append(SUPERTONIC_HINT)
        if any(is_kitten_voice(v) for v in voices) and not present(self.hooks.kitten_present):
            lines.append(KITTEN_VOICE_HINT)
        if any(is_higgs_voice(v) for v in voices) and not present(self.hooks.higgs_present):
            lines.append(HIGGS_VOICE_HINT)
        code = self._sel_code
        if (self._lang_voices.get(code) and code not in SUPERTONIC_LANGUAGES
                and code not in detectable_languages()):
            lines.append(f"Automatic detection cannot recognise {LANGUAGE_NAMES[code]}: set "
                         f"Read to \"Always {LANGUAGE_NAMES[code]}\" to use it.")
        self._supertonic_hint.configure(text="\n".join(lines))

    # -- Export ------------------------------------------------------------------
    def _build_export(self, f: ttk.Frame) -> None:
        src = ttk.LabelFrame(f, text="Text", padding=10)
        src.pack(fill="x")
        box_row = ttk.Frame(src)
        box_row.pack(fill="x")
        self._export_text = tk.Text(box_row, height=7, wrap="word", undo=True)
        bar = ttk.Scrollbar(box_row, orient="vertical", command=self._export_text.yview)
        self._export_text.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self._export_text.pack(side="left", fill="x", expand=True)
        for seq in ("<KeyRelease>", "<<Paste>>", "<<Cut>>"):
            self._export_text.bind(seq, lambda e: self._export_text_changed())
        row = ttk.Frame(src)
        row.pack(fill="x", pady=(6, 0))
        self._export_open_btn = ttk.Button(row, text="Open document…",
                                           command=self._export_open)
        self._export_open_btn.pack(side="left")
        ttk.Button(row, text="Paste", command=self._export_paste).pack(side="left", padx=6)
        ttk.Button(row, text="Clear", command=self._export_clear).pack(side="left")
        self._export_info = ttk.Label(src, text=estimate_text(""), foreground="gray")
        self._export_info.pack(anchor="w", pady=(4, 0))

        vo = ttk.LabelFrame(f, text="Voice", padding=10)
        vo.pack(fill="x", pady=(10, 0))
        self._export_voice_ids: dict[str, str | None] = {AUTO_VOICE: None}
        self._export_voice = tk.StringVar(value=AUTO_VOICE)
        ttk.Label(vo, text="Voice").grid(row=0, column=0, sticky="w", pady=3, padx=(0, 10))
        self._export_voice_combo = ttk.Combobox(
            vo, textvariable=self._export_voice, values=[AUTO_VOICE], width=44,
            state="readonly")
        self._export_voice_combo.grid(row=0, column=1, columnspan=2, sticky="w", pady=3)
        self._export_lang_codes: dict[str, str | None] = {
            EXPORT_LANG_AUTO: None, **LANGUAGE_CODES}
        self._export_lang = tk.StringVar(value=EXPORT_LANG_AUTO)
        ttk.Label(vo, text="Language").grid(row=2, column=0, sticky="w", pady=3, padx=(0, 10))
        self._export_lang_combo = ttk.Combobox(
            vo, textvariable=self._export_lang, values=list(self._export_lang_codes), width=44,
            state="readonly")
        self._export_lang_combo.grid(row=2, column=1, columnspan=2, sticky="w", pady=3)
        self._export_speed = tk.StringVar(value=_num(self.hooks.get_config().speech.speed))
        ttk.Label(vo, text="Speed").grid(row=1, column=0, sticky="w", pady=3, padx=(0, 10))
        ttk.Entry(vo, textvariable=self._export_speed, width=6).grid(
            row=1, column=1, sticky="w", pady=3)
        ttk.Label(vo, text="0.5 .. 2.0", foreground="gray").grid(
            row=1, column=2, sticky="w", padx=8)
        self._export_speed.trace_add("write", lambda *_: self._safe_ui(self._export_text_changed))

        out = ttk.LabelFrame(f, text="Output", padding=10)
        out.pack(fill="x", pady=(10, 0))
        fmt_var = self._var("export_format", "mp3")
        ttk.Label(out, text="Format").grid(row=0, column=0, sticky="w", pady=3, padx=(0, 10))
        fmt_row = ttk.Frame(out)
        fmt_row.grid(row=0, column=1, columnspan=2, sticky="w", pady=3)
        self._export_radios: dict[str, ttk.Radiobutton] = {}
        for value in EXPORT_FORMATS:
            rb = ttk.Radiobutton(fmt_row, text=value.upper(), value=value, variable=fmt_var)
            rb.pack(side="left", padx=(0, 12))
            self._export_radios[value] = rb
        self._export_bitrate = self._combo(out, 1, "MP3 bitrate (kbps)", "mp3_bitrate",
                                           [str(b) for b in MP3_BITRATES], 8, readonly=True)
        self._export_mp3_note = ttk.Label(out, text="", foreground="gray")
        self._export_mp3_note.grid(row=2, column=1, columnspan=2, sticky="w")
        ttk.Label(out, text="Folder").grid(row=3, column=0, sticky="w", pady=3, padx=(0, 10))
        folder_row = ttk.Frame(out)
        folder_row.grid(row=3, column=1, columnspan=2, sticky="we", pady=3)
        folder_var = self._var("export_folder", "")
        ttk.Entry(folder_row, textvariable=folder_var, width=40).pack(side="left")
        ttk.Button(folder_row, text="Browse…", command=self._export_browse).pack(
            side="left", padx=6)
        self._export_folder_hint = ttk.Label(out, text="", foreground="gray")
        self._export_folder_hint.grid(row=4, column=1, columnspan=2, sticky="w")
        folder_var.trace_add("write", lambda *_: self._safe_ui(self._update_folder_hint))

        run = ttk.LabelFrame(f, text="Export", padding=10)
        run.pack(fill="x", pady=(10, 0))
        btns = ttk.Frame(run)
        btns.pack(fill="x")
        self._export_btn = ttk.Button(btns, text="Export…", command=self._export_start,
                                      style="Accent.TButton" if sv_ttk else "TButton")
        self._export_btn.pack(side="left")
        self._export_cancel_btn = ttk.Button(btns, text="Cancel", command=self._export_cancel_now,
                                             state="disabled")
        self._export_cancel_btn.pack(side="left", padx=6)
        self._export_progress = ttk.Progressbar(btns, mode="determinate", length=220,
                                                maximum=100)
        self._export_progress.pack(side="left", padx=(12, 0))
        self._export_folder_btn = ttk.Button(btns, text="Open folder", state="disabled",
                                             command=self._export_open_folder)
        self._export_folder_btn.pack(side="right")
        self._export_status = ttk.Label(run, text="", wraplength=580, justify="left")
        self._export_status.pack(anchor="w", pady=(4, 0))
        self._export_result: Path | None = None

    def _refresh_export(self) -> None:
        """Voice list, MP3 availability and the default-folder hint."""
        try:
            voices = list(self.hooks.voices())
        except Exception:
            log.debug("voice list failed", exc_info=True)
            voices = []
        ids: dict[str, str | None] = {AUTO_VOICE: None}
        for v in voices:
            ids[f"{v}  {voice_label(v)}"] = v
        keep = self._export_voice_ids.get(self._export_voice.get())
        self._export_voice_ids = ids
        self._export_voice_combo.configure(values=list(ids))
        self._export_voice.set(next((d for d, v in ids.items() if v == keep), AUTO_VOICE))
        mp3 = self._mp3_ok()
        try:
            self._export_radios["mp3"].configure(state="normal" if mp3 else "disabled")
            self._export_bitrate.configure(state="readonly" if mp3 else "disabled")
            self._export_mp3_note.configure(text="" if mp3 else "MP3 needs the lameenc package")
        except tk.TclError:
            pass
        self._update_folder_hint()

    def _mp3_ok(self) -> bool:
        try:
            return bool(self.hooks.mp3_available())
        except Exception:
            return False

    def _export_default_folder(self) -> Path:
        cfg = self.hooks.get_config()
        cfg.export.folder = str(self._vars["export_folder"].get()).strip()
        return export_folder(cfg)

    def _update_folder_hint(self) -> None:
        if str(self._vars["export_folder"].get()).strip():
            self._export_folder_hint.configure(text="")
        else:
            self._export_folder_hint.configure(
                text=f"Default: {self._export_default_folder()}")

    def _export_browse(self) -> None:
        chosen = filedialog.askdirectory(parent=self.top, title="Export folder")
        if chosen:
            self._vars["export_folder"].set(chosen)

    def _export_set_text(self, text: str) -> None:
        self._export_text.delete("1.0", "end")
        self._export_text.insert("1.0", text)
        self._export_text_changed()

    def _export_text_changed(self) -> None:
        text = self._export_text.get("1.0", "end-1c")
        if not text.strip():
            self._export_title, self._export_markdown = "", True
        try:
            speed = float(str(self._export_speed.get()).strip() or 1.0)
        except ValueError:
            speed = 1.0
        self._export_info.configure(text=estimate_text(text, speed))

    def _export_clear(self) -> None:
        self._export_set_text("")
        self._export_title, self._export_markdown = "", True

    def _export_paste(self) -> None:
        try:
            clip = self.root.clipboard_get()
        except tk.TclError:
            return
        self._export_text.insert("insert", clip)
        self._export_text_changed()

    def _export_open(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in docload.SUPPORTED)
        types = [("Documents", patterns)] + [
            (ext[1:].upper(), f"*{ext}") for ext in docload.SUPPORTED]
        path = filedialog.askopenfilename(parent=self.top, title="Open document",
                                          filetypes=types)
        if not path:
            return
        self._export_open_btn.configure(state="disabled")
        self._export_status.configure(text="Reading the document…", foreground="")

        def run() -> None:
            doc: Any = None
            error: Exception | None = None
            try:
                doc = self.hooks.load_document(path)
            except Exception as e:  # noqa: BLE001
                error = e
                if not isinstance(e, docload.DocumentError):
                    log.exception("could not load the document")

            def finish() -> None:
                self._export_open_btn.configure(state="normal")
                if error is not None:
                    msg = str(error) or error.__class__.__name__
                    self._export_status.configure(text=f"Could not open: {msg}",
                                                 foreground="#d33")
                    messagebox.showerror("Open document", msg, parent=self.top)
                    return
                self._export_status.configure(text="")
                self._export_set_text(doc.text)
                self._export_title = doc.title
                self._export_markdown = bool(doc.markdown)
            self._post(lambda: self._safe_ui(finish))

        self._spawn(run)

    def _set_export_busy(self, busy: bool) -> None:
        self._export_busy = busy
        self._export_btn.configure(state="disabled" if busy else "normal")
        self._export_cancel_btn.configure(state="normal" if busy else "disabled")
        if busy:
            self._export_folder_btn.configure(state="disabled")
        else:
            self._export_progress.configure(value=0)

    def _export_format(self) -> str:
        fmt = str(self._vars["export_format"].get()).strip().lower()
        if fmt not in EXPORT_FORMATS or (fmt == "mp3" and not self._mp3_ok()):
            return "wav"
        return fmt

    def _export_start(self) -> None:
        if self._export_busy:
            return
        text = self._export_text.get("1.0", "end-1c")
        if not text.strip():
            messagebox.showinfo("Export", "Type, paste or open some text first.",
                                parent=self.top)
            return
        try:
            speed = float(str(self._export_speed.get()).strip())
            if not 0.5 <= speed <= 2.0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Export", "Speed must be a number from 0.5 to 2.0.",
                                 parent=self.top)
            return
        try:
            bitrate: int | None = snap_bitrate(int(str(self._vars["mp3_bitrate"].get()).strip()))
        except ValueError:
            bitrate = None
        fmt = self._export_format()
        title = self._export_title
        chosen = filedialog.asksaveasfilename(
            parent=self.top, title="Export audio", defaultextension=f".{fmt}",
            filetypes=[("WAV audio", "*.wav"), ("MP3 audio", "*.mp3")],
            initialdir=str(self._export_default_folder()),
            initialfile=f"{title or 'speech'}.{fmt}")
        if not chosen:
            return
        out = Path(chosen)
        if out.suffix.lower() not in (".wav", ".mp3"):
            out = out.with_name(f"{out.name}.{fmt}")
        req = ExportRequest(
            text=text, out=out, voice=self._export_voice_ids.get(self._export_voice.get()),
            speed=speed, lang=self._export_lang_codes.get(self._export_lang.get()), fmt=None,
            bitrate=bitrate, markdown=self._export_markdown, gain=1.0, overwrite=True,
            title=title)
        cancel = self._export_cancel
        cancel.clear()
        self._export_result = None
        self._set_export_busy(True)
        self._export_status.configure(text="Starting…", foreground="")

        def progress(p: ExportProgress) -> None:
            def ui() -> None:
                if p.total:
                    self._export_progress.configure(value=100.0 * p.done / p.total)
                if p.paused:
                    text = "Paused while reading aloud"
                else:
                    text = f"Chunk {p.done}/{p.total} · {_clock(p.audio_seconds)} audio"
                self._export_status.configure(text=text, foreground="")
            self._post(lambda: self._safe_ui(ui))

        def run() -> None:
            result: Any = None
            error: BaseException | None = None
            try:
                result = self.hooks.export_audio(req, progress=progress, cancel=cancel)
            except Exception as e:  # noqa: BLE001
                error = e
                if not isinstance(e, (ExportCancelled, ExportBusy)):
                    log.exception("export failed")

            def finish() -> None:
                self._set_export_busy(False)
                if isinstance(error, ExportCancelled):
                    self._export_status.configure(text="Cancelled", foreground="")
                elif isinstance(error, ExportBusy):
                    self._export_status.configure(
                        text="Another export (from an agent) is running", foreground="#d33")
                elif error is not None:
                    msg = str(error) or error.__class__.__name__
                    self._export_status.configure(text=f"Failed: {msg}", foreground="#d33")
                    messagebox.showerror("Export failed", msg, parent=self.top)
                else:
                    path = Path(result.path)
                    self._export_result = path
                    self._export_progress.configure(value=100)
                    self._export_status.configure(
                        text=f"Saved {path.name} · {_clock(result.seconds)}", foreground="")
                    self._export_folder_btn.configure(state="normal")
            self._post(lambda: self._safe_ui(finish))

        self._spawn(run)

    def _export_cancel_now(self) -> None:
        self._export_cancel.set()
        try:
            self.hooks.cancel_export()
        except Exception:
            log.debug("cancel_export failed", exc_info=True)

    def _export_open_folder(self) -> None:
        path = self._export_result
        if path is not None:
            self._safe_call(lambda: self.hooks.open_folder(path.parent))()

    # -- MCP ---------------------------------------------------------------------
    def _build_mcp(self, f: ttk.Frame) -> None:
        box = ttk.LabelFrame(f, text="Local MCP server", padding=10)
        box.pack(fill="x")
        self._check(box, 0, "Let AI agents use VibeTTS (local MCP server)", "mcp_enabled")
        self._entry(box, 1, "Port", "mcp_port", 8, hint="1024 .. 65535")
        self._entry(box, 2, "Maximum characters", "mcp_max_chars", 10,
                    hint="per tool call, 0 = no limit")
        self._mcp_status = ttk.Label(box, text="", wraplength=580, justify="left")
        self._mcp_status.grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(box, text=f"{MCP_NOTE} {MCP_TOOLS}", foreground="gray", wraplength=580,
                  justify="left").grid(row=4, column=0, columnspan=3, sticky="w", pady=(6, 0))

        conn = ttk.LabelFrame(f, text="Connect an agent", padding=10)
        conn.pack(fill="x", pady=(10, 0))
        ttk.Label(conn, text="Claude Code command").pack(anchor="w")
        row = ttk.Frame(conn)
        row.pack(fill="x", pady=(2, 8))
        self._mcp_cmd = tk.StringVar()
        ttk.Entry(row, textvariable=self._mcp_cmd, state="readonly", width=64).pack(
            side="left", fill="x", expand=True)
        ttk.Button(row, text="Copy", command=lambda: self._copy(self._mcp_cmd.get())).pack(
            side="left", padx=(6, 0))
        ttk.Label(conn, text=".mcp.json").pack(anchor="w")
        self._mcp_json = tk.Text(conn, height=3, wrap="word", width=64)
        self._mcp_json.pack(fill="x", pady=(2, 4))
        ttk.Button(conn, text="Copy", command=lambda: self._copy(
            self._mcp_json.get("1.0", "end-1c"))).pack(anchor="w")
        self._vars["mcp_port"].trace_add("write", lambda *_: self._safe_ui(self._refresh_mcp))
        self._vars["mcp_enabled"].trace_add("write", lambda *_: self._safe_ui(self._refresh_mcp))
        self._refresh_mcp()

    def _copy(self, text: str) -> None:
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
        except tk.TclError:
            pass

    def _refresh_mcp(self) -> None:
        url = mcp_url(self._vars["mcp_port"].get())
        self._mcp_cmd.set(mcp_command(url))
        self._mcp_json.configure(state="normal")
        self._mcp_json.delete("1.0", "end")
        self._mcp_json.insert("1.0", mcp_snippet(url))
        self._mcp_json.configure(state="disabled")
        try:
            st = dict(self.hooks.mcp_status())
        except Exception:
            log.debug("MCP status failed", exc_info=True)
            st = {}
        wanted = bool(self._vars["mcp_enabled"].get())
        if st.get("running"):
            text = f"Running at {st.get('url') or url}"
        elif st.get("error"):
            text = f"Error: {st['error']}"
        elif wanted and not st.get("enabled"):
            text = "Enabled — save to start"
        elif st.get("enabled"):
            text = "Starting…"
        else:
            text = "Off"
        self._mcp_status.configure(text=text)

    # -- Reader ------------------------------------------------------------------
    def _build_reader(self, f: ttk.Frame) -> None:
        box = ttk.LabelFrame(f, text="Book reader", padding=10)
        box.pack(fill="x")
        self._check(box, 0, "Turn on the book reader and the Chrome extension API", "reader_enabled")
        self._entry(box, 1, "Port", "reader_port", 8, hint="1024 .. 65535")
        self._entry(box, 2, "Library folder", "reader_library_folder", 36)
        ttk.Button(box, text="Open folder", command=self._reader_open_library).grid(
            row=2, column=2, sticky="w", padx=8)
        self._entry(box, 3, "Maximum characters", "reader_max_chars", 10,
                    hint="per read request, 0 = no limit")
        row = ttk.Frame(box)
        row.grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self._reader_open_btn = ttk.Button(row, text="Open reader", command=self._safe_call(
            lambda: self.hooks.open_reader()))
        self._reader_open_btn.pack(side="left")
        self._reader_status = ttk.Label(row, text="", wraplength=440, justify="left")
        self._reader_status.pack(side="left", padx=10)
        ttk.Label(box, text=READER_NOTE, foreground="gray", wraplength=580,
                  justify="left").grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 0))

        ext = ttk.LabelFrame(f, text="Chrome extension", padding=10)
        ext.pack(fill="x", pady=(10, 0))
        self._entry(ext, 0, "Allowed extension ids", "reader_extension_ids", 40)
        ttk.Label(ext, text="Comma separated; the default is the id of the bundled extension.",
                  foreground="gray", wraplength=580, justify="left").grid(
            row=1, column=0, columnspan=3, sticky="w")
        ttk.Button(ext, text="Open extension folder", command=self._safe_call(
            lambda: self.hooks.open_folder(self.hooks.extension_folder()))).grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Label(ext, text=EXTENSION_STEPS, foreground="gray", wraplength=580,
                  justify="left").grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))

        files = ttk.LabelFrame(f, text="Open books with VibeTTS", padding=10)
        files.pack(fill="x", pady=(10, 0))
        # UI state only (not config keys): which extensions Register adds
        self._assoc_vars = {ext_: tk.BooleanVar(value=ext_ == ".epub") for ext_ in ASSOC_EXTS}
        row = ttk.Frame(files)
        row.pack(anchor="w")
        for ext_, var in self._assoc_vars.items():
            ttk.Checkbutton(row, text=ext_, variable=var).pack(side="left", padx=(0, 12))
        row = ttk.Frame(files)
        row.pack(anchor="w", pady=(8, 0))
        ttk.Button(row, text="Register", command=self._assoc_register).pack(side="left")
        ttk.Button(row, text="Remove", command=self._assoc_remove).pack(side="left", padx=8)
        ttk.Button(row, text="Choose default app…", command=self._safe_call(
            lambda: self.hooks.open_default_apps())).pack(side="left")
        self._assoc_status = ttk.Label(files, text="", wraplength=580, justify="left")
        self._assoc_status.pack(anchor="w", pady=(6, 0))
        ttk.Label(files, text=ASSOC_NOTE, foreground="gray", wraplength=580,
                  justify="left").pack(anchor="w", pady=(6, 0))
        self._vars["reader_port"].trace_add("write", lambda *_: self._safe_ui(self._refresh_reader))
        self._vars["reader_enabled"].trace_add("write",
                                               lambda *_: self._safe_ui(self._refresh_reader))
        self._refresh_reader(init_ticks=True)

    def _reader_open_library(self) -> None:
        folder = str(self._vars["reader_library_folder"].get()).strip() or "library"
        self._safe_call(lambda: self.hooks.open_folder(resolve_path(folder)))()

    def _refresh_reader(self, init_ticks: bool = False) -> None:
        url = reader_url(self._vars["reader_port"].get())
        try:
            st = dict(self.hooks.reader_status())
        except Exception:
            log.debug("reader status failed", exc_info=True)
            st = {}
        wanted = bool(self._vars["reader_enabled"].get())
        if st.get("running"):
            text = f"Running at {st.get('url') or url}"
        elif st.get("error"):
            text = f"Error: {st['error']}"
        elif wanted and not st.get("enabled"):
            text = "Enabled \u2014 save to start"
        elif st.get("enabled"):
            text = "Starting…"
        else:
            text = "Off"
        self._reader_status.configure(text=text)
        self._reader_open_btn.configure(state="normal" if st.get("running") else "disabled")
        self._refresh_assoc(init_ticks)

    def _refresh_assoc(self, init_ticks: bool = False) -> None:
        try:
            exts = list(self.hooks.registered_exts())
        except Exception:
            log.debug("registered_exts failed", exc_info=True)
            exts = []
        if init_ticks and exts:
            for ext_, var in self._assoc_vars.items():
                var.set(ext_ in exts)
        self._assoc_status.configure(
            text=f"Registered for {', '.join(exts)}" if exts else "Not registered")

    def _assoc_register(self) -> None:
        exts = [ext_ for ext_, var in self._assoc_vars.items() if var.get()]
        if not exts:
            self._assoc_status.configure(text="Tick .epub and/or .txt first.")
            return
        self._assoc_run(lambda: self.hooks.register_files(exts))

    def _assoc_remove(self) -> None:
        self._assoc_run(lambda: self.hooks.unregister_files())

    def _assoc_run(self, action: Callable[[], None]) -> None:
        def run() -> None:
            error = ""
            try:
                action()
            except Exception as e:  # noqa: BLE001
                log.exception("file association change failed")
                error = str(e) or e.__class__.__name__

            def finish() -> None:
                self._refresh_assoc()
                if error:
                    self._assoc_status.configure(text=f"Failed: {error}")
            self._post(lambda: self._safe_ui(finish))

        self._spawn(run)

    # -- Kokoro -----------------------------------------------------------------
    def _build_kokoro(self, f: ttk.Frame) -> None:
        # shown only while the active model or the voices file is missing
        self._setup = ttk.LabelFrame(f, text="Voice model not installed", padding=10)
        ttk.Label(self._setup, text="VibeTTS needs the Kokoro voice model to read aloud. It is "
                  "downloaded once into the models folder next to the app.",
                  wraplength=580, justify="left").pack(anchor="w")
        row = ttk.Frame(self._setup)
        row.pack(fill="x", pady=(8, 0))
        self._setup_btn = ttk.Button(row, text="Download voice", command=self._download_missing,
                                     style="Accent.TButton" if sv_ttk else "TButton")
        self._setup_btn.pack(side="left")
        self._setup_progress = ttk.Progressbar(row, mode="determinate", length=220, maximum=100)
        self._setup_progress.pack(side="left", padx=(12, 6))
        self._setup_cancel = ttk.Button(row, text="Cancel", command=self._cancel.set,
                                        state="disabled")
        self._setup_cancel.pack(side="left")
        self._setup_label = ttk.Label(self._setup, text="")
        self._setup_label.pack(anchor="w", pady=(4, 0))

        mm = ttk.LabelFrame(f, text="Model files", padding=8)
        mm.pack(fill="both", expand=True)
        self._model_frame = mm
        top = ttk.Frame(mm)
        top.pack(fill="x")
        self._combo(top, 0, "Model", "model", list(model_setup.MODELS), 10, readonly=True)
        self._check(top, 1, "Load the model at startup (first read starts at once)", "preload")
        cols = ("file", "size", "status")
        self._tree = ttk.Treeview(mm, columns=cols, show="headings", height=3,
                                  selectmode="browse")
        for c, w, t in (("file", 220, "File"), ("size", 80, "Size"), ("status", 160, "Status")):
            self._tree.heading(c, text=t)
            self._tree.column(c, width=w, anchor="w")
        self._tree.pack(fill="x", pady=(6, 0))
        for name, (_, size) in model_setup.files().items():
            self._tree.insert("", "end", iid=name, values=(FILE_ROWS[name], _fmt_size(size), ""))
        btns = ttk.Frame(mm)
        btns.pack(fill="x", pady=(6, 0))
        self._dl_btn = ttk.Button(btns, text="Download", command=self._download_selected)
        self._dl_btn.pack(side="left")
        self._del_btn = ttk.Button(btns, text="Delete", command=self._delete_selected)
        self._del_btn.pack(side="left", padx=6)
        self._progress = ttk.Progressbar(btns, mode="determinate", length=160, maximum=100)
        self._progress.pack(side="left", padx=(12, 6))
        self._cancel_btn = ttk.Button(btns, text="Cancel", command=self._cancel.set,
                                      state="disabled")
        self._cancel_btn.pack(side="left")
        ttk.Button(btns, text="Open folder", command=self._safe_call(self._open_models)).pack(
            side="right")
        self._progress_label = ttk.Label(mm, text="")
        self._progress_label.pack(anchor="w", pady=(4, 0))

    # -- Supertonic -------------------------------------------------------------
    def _build_supertonic(self, f: ttk.Frame) -> None:
        mm = ttk.LabelFrame(f, text="Supertonic 3 model", padding=10)
        mm.pack(fill="x")
        ttk.Label(mm, text=SUPERTONIC_NOTE, wraplength=580, justify="left").pack(anchor="w")
        self._st_status = ttk.Label(mm, text="")
        self._st_status.pack(anchor="w", pady=(8, 0))
        btns = ttk.Frame(mm)
        btns.pack(fill="x", pady=(8, 0))
        self._st_dl_btn = ttk.Button(btns, text="Download", command=self._st_download,
                                     style="Accent.TButton" if sv_ttk else "TButton")
        self._st_dl_btn.pack(side="left")
        self._st_del_btn = ttk.Button(btns, text="Delete", command=self._st_delete)
        self._st_del_btn.pack(side="left", padx=6)
        self._st_progress = ttk.Progressbar(btns, mode="determinate", length=160, maximum=100)
        self._st_progress.pack(side="left", padx=(12, 6))
        self._st_cancel_btn = ttk.Button(btns, text="Cancel", command=self._st_cancel.set,
                                         state="disabled")
        self._st_cancel_btn.pack(side="left")
        ttk.Button(btns, text="Open folder", command=self._safe_call(self._open_supertonic)).pack(
            side="right")
        self._st_progress_label = ttk.Label(mm, text="")
        self._st_progress_label.pack(anchor="w", pady=(4, 0))

        q = ttk.LabelFrame(f, text="Quality", padding=10)
        q.pack(fill="x", pady=(10, 0))
        lo, hi = SUPERTONIC_STEPS_RANGE
        ttk.Label(q, text="Quality steps").grid(row=0, column=0, sticky="w", padx=(0, 10))
        var = self._var("supertonic_steps", "8")
        self._st_scale = ttk.Scale(q, from_=lo, to=hi, orient="horizontal", length=220,
                                   command=self._st_scale_moved)
        self._st_scale.grid(row=0, column=1, sticky="w")
        ttk.Entry(q, textvariable=var, width=5).grid(row=0, column=2, sticky="w", padx=8)
        ttk.Label(q, text=f"{lo} .. {hi}: fewer steps are faster, more are cleaner",
                  foreground="gray").grid(row=1, column=1, columnspan=2, sticky="w")
        var.trace_add("write", lambda *_: self._safe_ui(self._st_steps_typed))

    def _st_scale_moved(self, raw: str) -> None:
        if self._st_sync:
            return
        self._st_sync = True
        try:
            self._vars["supertonic_steps"].set(str(int(round(float(raw)))))
        except (ValueError, tk.TclError):
            pass
        finally:
            self._st_sync = False

    def _st_steps_typed(self) -> None:
        if self._st_sync:
            return
        self._st_sync = True
        try:
            self._st_scale.set(int(str(self._vars["supertonic_steps"].get()).strip()))
        except (ValueError, tk.TclError):
            pass
        finally:
            self._st_sync = False

    def _open_supertonic(self) -> None:
        folder = self.hooks.supertonic_dir()
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(str(folder))  # type: ignore[attr-defined]

    def _refresh_supertonic(self) -> None:
        """Status line, button states and the hint on the Voice tab."""
        folder = Path(self.hooks.supertonic_dir())
        try:
            missing = list(model_setup.supertonic_missing(folder))
        except Exception:
            log.debug("supertonic status failed", exc_info=True)
            missing = ["?"]
        size = 0
        try:
            if folder.exists():
                size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
        except OSError:
            pass
        if not missing:
            text = f"Installed ({_fmt_size(size)} on disk)"
        elif size == 0:
            text = "Not installed"
        else:
            text = f"Incomplete ({len(missing)} files missing, {_fmt_size(size)} on disk)"
        self._st_status.configure(text=text)
        idle = not self._st_busy
        self._st_dl_btn.configure(state="normal" if idle and missing else "disabled")
        self._st_del_btn.configure(state="normal" if idle and (size or not missing) else "disabled")
        self._refresh_voice_hint()

    def _set_st_busy(self, busy: bool, text: str = "") -> None:
        self._st_busy = busy
        self._st_cancel_btn.configure(state="normal" if busy else "disabled")
        self._st_progress_label.configure(text=text)
        if not busy:
            self._st_progress.configure(value=0)
        self._st_cancel.clear()
        if busy:
            self._st_dl_btn.configure(state="disabled")
            self._st_del_btn.configure(state="disabled")

    def _st_progress_cb(self) -> Callable[[int, int | None], None]:
        def cb(done: int, total: int | None) -> None:
            def ui() -> None:
                try:
                    if total:
                        text = f"Downloading Supertonic: {done / 1e6:.0f} / {total / 1e6:.0f} MB"
                        self._st_progress.configure(mode="determinate",
                                                    value=100.0 * done / total)
                    else:
                        text = f"Downloading Supertonic: {done / 1e6:.0f} MB"
                    self._st_progress_label.configure(text=text)
                except tk.TclError:
                    pass
            self._post(ui)
        return cb

    def _st_changed(self) -> None:
        try:
            self.hooks.supertonic_changed()
        except Exception:
            log.exception("supertonic_changed failed")
        self._refresh_supertonic()
        self._load_voices()

    def _st_download(self) -> None:
        if self._st_busy:
            return
        cancel = self._st_cancel
        cb = self._st_progress_cb()
        folder = self.hooks.supertonic_dir()
        self._set_st_busy(True, "Downloading Supertonic...")

        def run() -> None:
            error: Exception | None = None
            try:
                model_setup.download_supertonic(folder, cb, cancel)
            except Exception as e:  # noqa: BLE001
                error = e

            def finish() -> None:
                self._set_st_busy(False)
                if isinstance(error, model_setup.DownloadCancelled):
                    self._refresh_supertonic()
                    self._set_status("Download cancelled.")
                elif error is not None:
                    self._refresh_supertonic()
                    messagebox.showerror("Download failed", str(error), parent=self.top)
                else:
                    self._st_changed()
                    self._set_status("Supertonic downloaded.")
            self._post(lambda: self._safe_ui(finish))

        self._spawn(run)

    def _st_delete(self) -> None:
        if self._st_busy:
            return
        if not messagebox.askyesno("Delete Supertonic", "Delete the Supertonic model files?",
                                   parent=self.top):
            return
        self.hooks.stop()
        try:
            model_setup.delete_supertonic(self.hooks.supertonic_dir())
        except OSError as e:
            messagebox.showerror("Delete failed", f"{e}\n\nQuit VibeTTS first if the model is "
                                 "in use.", parent=self.top)
            self._refresh_supertonic()
            return
        self._st_changed()
        self._set_status("Supertonic deleted.")

    # -- Kitten -------------------------------------------------------------
    def _build_kitten(self, f: ttk.Frame) -> None:
        mm = ttk.LabelFrame(f, text="Kitten TTS 2 Mini model", padding=10)
        mm.pack(fill="x")
        ttk.Label(mm, text=KITTEN_NOTE, wraplength=580, justify="left").pack(anchor="w")
        self._kt_status = ttk.Label(mm, text="")
        self._kt_status.pack(anchor="w", pady=(8, 0))
        btns = ttk.Frame(mm)
        btns.pack(fill="x", pady=(8, 0))
        self._kt_dl_btn = ttk.Button(btns, text="Download", command=self._kt_download,
                                     style="Accent.TButton" if sv_ttk else "TButton")
        self._kt_dl_btn.pack(side="left")
        self._kt_del_btn = ttk.Button(btns, text="Delete", command=self._kt_delete)
        self._kt_del_btn.pack(side="left", padx=6)
        self._kt_progress = ttk.Progressbar(btns, mode="determinate", length=160, maximum=100)
        self._kt_progress.pack(side="left", padx=(12, 6))
        self._kt_cancel_btn = ttk.Button(btns, text="Cancel", command=self._kt_cancel.set,
                                         state="disabled")
        self._kt_cancel_btn.pack(side="left")
        ttk.Button(btns, text="Open folder", command=self._safe_call(self._open_kitten)).pack(
            side="right")
        self._kt_progress_label = ttk.Label(mm, text="")
        self._kt_progress_label.pack(anchor="w", pady=(4, 0))

    def _open_kitten(self) -> None:
        folder = self.hooks.kitten_dir()
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(str(folder))  # type: ignore[attr-defined]

    def _refresh_kitten(self) -> None:
        """Status line, button states and the hint on the Voice tab."""
        folder = Path(self.hooks.kitten_dir())
        try:
            missing = list(model_setup.kitten_missing(folder))
        except Exception:
            log.debug("kitten status failed", exc_info=True)
            missing = ["?"]
        size = 0
        try:
            if folder.exists():
                size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
        except OSError:
            pass
        if not missing:
            text = f"Installed ({_fmt_size(size)} on disk)"
        elif size == 0:
            text = "Not installed"
        else:
            text = f"Incomplete ({len(missing)} files missing, {_fmt_size(size)} on disk)"
        self._kt_status.configure(text=text)
        idle = not self._kt_busy
        self._kt_dl_btn.configure(state="normal" if idle and missing else "disabled")
        self._kt_del_btn.configure(state="normal" if idle and (size or not missing) else "disabled")
        self._refresh_voice_hint()

    def _set_kt_busy(self, busy: bool, text: str = "") -> None:
        self._kt_busy = busy
        self._kt_cancel_btn.configure(state="normal" if busy else "disabled")
        self._kt_progress_label.configure(text=text)
        if not busy:
            self._kt_progress.configure(value=0)
        self._kt_cancel.clear()
        if busy:
            self._kt_dl_btn.configure(state="disabled")
            self._kt_del_btn.configure(state="disabled")

    def _kt_progress_cb(self) -> Callable[[int, int | None], None]:
        def cb(done: int, total: int | None) -> None:
            def ui() -> None:
                try:
                    if total:
                        text = f"Downloading Kitten: {done / 1e6:.0f} / {total / 1e6:.0f} MB"
                        self._kt_progress.configure(mode="determinate",
                                                    value=100.0 * done / total)
                    else:
                        text = f"Downloading Kitten: {done / 1e6:.0f} MB"
                    self._kt_progress_label.configure(text=text)
                except tk.TclError:
                    pass
            self._post(ui)
        return cb

    def _kt_changed(self) -> None:
        try:
            self.hooks.kitten_changed()
        except Exception:
            log.exception("kitten_changed failed")
        self._refresh_kitten()
        self._load_voices()

    def _kt_download(self) -> None:
        if self._kt_busy:
            return
        cancel = self._kt_cancel
        cb = self._kt_progress_cb()
        folder = self.hooks.kitten_dir()
        self._set_kt_busy(True, "Downloading Kitten...")

        def run() -> None:
            error: Exception | None = None
            try:
                model_setup.download_kitten(folder, cb, cancel)
            except Exception as e:  # noqa: BLE001
                error = e

            def finish() -> None:
                self._set_kt_busy(False)
                if isinstance(error, model_setup.DownloadCancelled):
                    self._refresh_kitten()
                    self._set_status("Download cancelled.")
                elif error is not None:
                    self._refresh_kitten()
                    messagebox.showerror("Download failed", str(error), parent=self.top)
                else:
                    self._kt_changed()
                    self._set_status("Kitten downloaded.")
            self._post(lambda: self._safe_ui(finish))

        self._spawn(run)

    def _kt_delete(self) -> None:
        if self._kt_busy:
            return
        if not messagebox.askyesno("Delete Kitten", "Delete the Kitten model files?",
                                   parent=self.top):
            return
        self.hooks.stop()
        try:
            model_setup.delete_kitten(self.hooks.kitten_dir())
        except OSError as e:
            messagebox.showerror("Delete failed", f"{e}\n\nQuit VibeTTS first if the model is "
                                 "in use.", parent=self.top)
            self._refresh_kitten()
            return
        self._kt_changed()
        self._set_status("Kitten deleted.")

    # -- Higgs ------------------------------------------------------------------
    def _build_higgs(self, f: ttk.Frame) -> None:
        mm = ttk.LabelFrame(f, text="Higgs Audio v3 model", padding=10)
        mm.pack(fill="x")
        ttk.Label(mm, text=HIGGS_NOTE, wraplength=580, justify="left").pack(anchor="w")
        self._hg_status = ttk.Label(mm, text="")
        self._hg_status.pack(anchor="w", pady=(8, 0))
        btns = ttk.Frame(mm)
        btns.pack(fill="x", pady=(8, 0))
        self._hg_dl_btn = ttk.Button(btns, text="Download", command=self._hg_download,
                                     style="Accent.TButton" if sv_ttk else "TButton")
        self._hg_dl_btn.pack(side="left")
        self._hg_del_btn = ttk.Button(btns, text="Delete", command=self._hg_delete)
        self._hg_del_btn.pack(side="left", padx=6)
        self._hg_progress = ttk.Progressbar(btns, mode="determinate", length=160, maximum=100)
        self._hg_progress.pack(side="left", padx=(12, 6))
        self._hg_cancel_btn = ttk.Button(btns, text="Cancel", command=self._hg_cancel.set,
                                         state="disabled")
        self._hg_cancel_btn.pack(side="left")
        ttk.Button(btns, text="Open folder", command=self._safe_call(self._open_higgs)).pack(
            side="right")
        self._hg_progress_label = ttk.Label(mm, text="")
        self._hg_progress_label.pack(anchor="w", pady=(4, 0))

        q = ttk.LabelFrame(f, text="Style", padding=10)
        q.pack(fill="x", pady=(10, 0))
        lo, hi = HIGGS_TEMPERATURE_RANGE
        ttk.Label(q, text="Temperature").grid(row=0, column=0, sticky="w", padx=(0, 10))
        var = self._var("higgs_temperature", "0.8")
        self._hg_scale = ttk.Scale(q, from_=lo, to=hi, orient="horizontal", length=220,
                                   command=self._hg_scale_moved)
        self._hg_scale.grid(row=0, column=1, sticky="w")
        ttk.Entry(q, textvariable=var, width=5).grid(row=0, column=2, sticky="w", padx=8)
        ttk.Label(q, text=f"{_num(lo)} .. {_num(hi)}: lower is steadier, higher is more varied",
                  foreground="gray").grid(row=1, column=1, columnspan=2, sticky="w")
        var.trace_add("write", lambda *_: self._safe_ui(self._hg_temperature_typed))

        vf = ttk.LabelFrame(f, text="Voices", padding=10)
        vf.pack(fill="both", expand=True, pady=(10, 0))
        cols = ("name", "kind", "languages")
        self._hg_tree = ttk.Treeview(vf, columns=cols, show="headings", height=6,
                                     selectmode="browse")
        for c, w, t in (("name", 140, "Voice"), ("kind", 80, "Kind"),
                        ("languages", 280, "Own clips for")):
            self._hg_tree.heading(c, text=t)
            self._hg_tree.column(c, width=w, anchor="w")
        self._hg_tree.pack(fill="x")
        self._hg_tree.bind("<<TreeviewSelect>>", lambda e: self._safe_ui(self._hg_select_changed))
        vb = ttk.Frame(vf)
        vb.pack(fill="x", pady=(6, 0))
        self._hg_add_btn = ttk.Button(vb, text="Add…", command=self._hg_add_dialog)
        self._hg_add_btn.pack(side="left")
        self._hg_voice_del_btn = ttk.Button(vb, text="Delete", command=self._hg_voice_delete,
                                            state="disabled")
        self._hg_voice_del_btn.pack(side="left", padx=6)
        ttk.Button(vb, text="Play test", command=self._hg_play_test).pack(side="left")
        self._hg_voice_msg = ttk.Label(vf, text="", wraplength=580, justify="left")
        self._hg_voice_msg.pack(anchor="w", pady=(4, 0))
        ttk.Label(vf, text="Add a voice from a clean 3 to 30 second WAV clip of one speaker and "
                  "its exact transcript, in the language it speaks. A voice can have one clip "
                  "per language; add the same name again with another language.",
                  foreground="gray", wraplength=580, justify="left").pack(anchor="w")

    def _hg_scale_moved(self, raw: str) -> None:
        if self._hg_sync:
            return
        self._hg_sync = True
        try:
            value = round(round(float(raw) / HIGGS_STEP) * HIGGS_STEP, 2)
            self._vars["higgs_temperature"].set(_num(value))
        except (ValueError, tk.TclError):
            pass
        finally:
            self._hg_sync = False

    def _hg_temperature_typed(self) -> None:
        if self._hg_sync:
            return
        self._hg_sync = True
        try:
            self._hg_scale.set(float(str(self._vars["higgs_temperature"].get()).strip()))
        except (ValueError, tk.TclError):
            pass
        finally:
            self._hg_sync = False

    def _open_higgs(self) -> None:
        folder = self.hooks.higgs_dir()
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(str(folder))  # type: ignore[attr-defined]

    def _hg_download_size(self) -> int:
        try:
            from . import higgs
            return int(higgs.DOWNLOAD_BYTES)
        except Exception:
            log.debug("higgs size unavailable", exc_info=True)
            return 0

    def _refresh_higgs(self) -> None:
        """Status line, button states, the voice list and the hint on the Voice tab."""
        folder = Path(self.hooks.higgs_dir())
        try:
            missing = list(model_setup.higgs_missing(folder))
        except Exception:
            log.debug("higgs status failed", exc_info=True)
            missing = ["?"]
        size = 0
        try:
            if folder.exists():
                size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
        except OSError:
            pass
        if not missing:
            text = f"Installed ({_fmt_size(size)} on disk)"
        elif size == 0:
            total = self._hg_download_size()
            text = "Not installed" + (f" ({total / 1e9:.2f} GB download)" if total else "")
        else:
            text = f"Incomplete ({len(missing)} files missing, {_fmt_size(size)} on disk)"
        self._hg_status.configure(text=text)
        idle = not self._hg_busy
        self._hg_dl_btn.configure(state="normal" if idle and missing else "disabled")
        self._hg_del_btn.configure(state="normal" if idle and (size or not missing) else "disabled")
        self._refresh_higgs_voices()
        self._refresh_voice_hint()

    def _hg_voice_rows(self) -> list[tuple[str, str, str]]:
        """(name, kind, languages text) for the presets and then the user's own voices."""
        vdir = Path(self.hooks.higgs_voices_dir())
        custom: list[str] = []
        higgs: Any = None
        try:
            from . import higgs
            custom = list(higgs.custom_voices(vdir))
        except Exception:
            log.debug("custom voices failed", exc_info=True)
        rows = []
        for name in (*HIGGS_PRESETS, *[c for c in custom if c not in HIGGS_PRESETS]):
            kind = "preset" if name in HIGGS_PRESETS else "custom"
            langs = ""
            if kind == "custom" and higgs is not None:
                try:
                    codes = list(higgs.voice_languages(HIGGS_PREFIX + name, vdir))
                    langs = ", ".join(LANGUAGE_NAMES.get(c, c) for c in codes)
                except Exception:
                    log.debug("voice languages failed", exc_info=True)
            elif kind == "preset":
                langs = "many languages"
            rows.append((name, kind, langs))
        return rows

    def _refresh_higgs_voices(self) -> None:
        keep = self._hg_selected()
        tree = self._hg_tree
        tree.delete(*tree.get_children())
        for name, kind, langs in self._hg_voice_rows():
            tree.insert("", "end", iid=name, values=(name, kind, langs))
        if keep and tree.exists(keep):
            tree.selection_set(keep)
        self._hg_select_changed()

    def _hg_selected(self) -> str | None:
        sel = self._hg_tree.selection()
        return sel[0] if sel else None

    def _hg_select_changed(self) -> None:
        name = self._hg_selected()
        custom = bool(name) and name not in HIGGS_PRESETS
        self._hg_voice_del_btn.configure(
            state="normal" if custom and not self._hg_adding else "disabled")

    def _set_hg_busy(self, busy: bool, text: str = "") -> None:
        self._hg_busy = busy
        self._hg_cancel_btn.configure(state="normal" if busy else "disabled")
        self._hg_progress_label.configure(text=text)
        if not busy:
            self._hg_progress.configure(value=0)
        self._hg_cancel.clear()
        if busy:
            self._hg_dl_btn.configure(state="disabled")
            self._hg_del_btn.configure(state="disabled")

    def _hg_progress_cb(self) -> Callable[[int, int | None], None]:
        def cb(done: int, total: int | None) -> None:
            def ui() -> None:
                try:
                    if total:
                        text = f"Downloading Higgs: {done / 1e6:.0f} / {total / 1e6:.0f} MB"
                        self._hg_progress.configure(mode="determinate",
                                                    value=100.0 * done / total)
                    else:
                        text = f"Downloading Higgs: {done / 1e6:.0f} MB"
                    self._hg_progress_label.configure(text=text)
                except tk.TclError:
                    pass
            self._post(ui)
        return cb

    def _hg_changed(self) -> None:
        """Model or voices changed: tell the app (reload / unload, tray), then redraw."""
        try:
            self.hooks.higgs_changed()
        except Exception:
            log.exception("higgs_changed failed")
        self._refresh_higgs()
        self._load_voices()
        self._refresh_export()

    def _hg_download(self) -> None:
        if self._hg_busy:
            return
        cancel = self._hg_cancel
        cb = self._hg_progress_cb()
        folder = self.hooks.higgs_dir()
        self._set_hg_busy(True, "Downloading Higgs...")

        def run() -> None:
            error: Exception | None = None
            try:
                model_setup.download_higgs(folder, cb, cancel)
            except Exception as e:  # noqa: BLE001
                error = e

            def finish() -> None:
                self._set_hg_busy(False)
                if isinstance(error, model_setup.DownloadCancelled):
                    self._refresh_higgs()
                    self._set_status("Download cancelled.")
                elif error is not None:
                    self._refresh_higgs()
                    messagebox.showerror("Download failed", str(error), parent=self.top)
                else:
                    self._hg_changed()
                    self._set_status("Higgs downloaded.")
            self._post(lambda: self._safe_ui(finish))

        self._spawn(run)

    def _hg_delete(self) -> None:
        if self._hg_busy:
            return
        if not messagebox.askyesno("Delete Higgs", "Delete the Higgs model files? Your own "
                                   "voices are kept.", parent=self.top):
            return
        self.hooks.stop()
        try:
            model_setup.delete_higgs(self.hooks.higgs_dir())
        except OSError as e:
            messagebox.showerror("Delete failed", f"{e}\n\nQuit VibeTTS first if the model is "
                                 "in use.", parent=self.top)
            self._refresh_higgs()
            return
        self._hg_changed()
        self._set_status("Higgs deleted.")

    # -- Higgs voices -------------------------------------------------------------
    def _hg_voice_error(self, name: str, wav: str, transcript: str) -> str:
        """Why the Add form cannot be submitted ('' when it can); checks the clip too."""
        name = name.strip()
        if not name:
            return "Enter a name for the voice."
        if not HIGGS_VOICE_NAME_RE.match(name):
            return "The name may use letters, digits, - and _ only (1 to 32 characters)."
        if name in HIGGS_PRESETS:
            return f"{name} is a preset name; pick another."
        if not wav.strip():
            return "Choose a WAV file."
        path = Path(wav.strip())
        if not path.is_file():
            return f"File not found: {path}"
        try:
            from . import higgs
            higgs.validate_clip(path)
        except ValueError as e:
            return str(e) or "That clip cannot be used."
        except Exception as e:  # noqa: BLE001
            return f"Could not read the clip: {e}"
        if not transcript.strip():
            return "Type what the clip says (the transcript)."
        return ""

    def _hg_add_submit(self, name: str, wav: str, lang: str, transcript: str) -> str:
        """Validate, then add the voice on a worker. Returns the error text, or '' when the
        add started (the dialog closes when it finishes)."""
        if self._hg_adding:
            return "A voice is already being added."
        error = self._hg_voice_error(name, wav, transcript)
        if not error and lang not in HIGGS_LANGUAGES:
            error = "Pick the language of the clip."
        if error:
            return error
        name, wav, transcript = name.strip(), wav.strip(), transcript.strip()
        vdir = Path(self.hooks.higgs_voices_dir())
        self._hg_adding = True
        self._hg_add_btn.configure(state="disabled")
        self._hg_select_changed()
        self._hg_voice_msg.configure(text=f"Adding {name}...", foreground="")

        def run() -> None:
            failure: Exception | None = None
            try:
                from . import higgs
                higgs.add_custom_voice(vdir, name, Path(wav), transcript, lang)
            except Exception as e:  # noqa: BLE001
                failure = e
                if not isinstance(e, ValueError):
                    log.exception("could not add the voice")

            def finish() -> None:
                self._hg_adding = False
                self._hg_add_btn.configure(state="normal")
                if failure is not None:
                    msg = str(failure) or failure.__class__.__name__
                    self._hg_voice_msg.configure(text=f"Could not add {name}: {msg}",
                                                 foreground="#d33")
                    if self._hg_dialog is not None:
                        self._hg_dialog_show_error(msg)
                    self._hg_select_changed()
                    return
                self._hg_voice_msg.configure(text=f"Added {name}.", foreground="")
                self._hg_close_dialog()
                self._hg_changed()
            self._post(lambda: self._safe_ui(finish))

        self._spawn(run)
        return ""

    def _hg_dialog_show_error(self, text: str) -> None:
        err = getattr(self, "_hg_dialog_err", None)
        if err is not None:
            try:
                err.configure(text=text, foreground="#d33")
                self._hg_dialog_ok.configure(state="normal")
            except tk.TclError:
                pass

    def _hg_close_dialog(self) -> None:
        dlg, self._hg_dialog = self._hg_dialog, None
        if dlg is not None:
            try:
                dlg.destroy()
            except tk.TclError:
                pass

    def _hg_add_dialog(self) -> None:
        if self._hg_dialog is not None:
            try:
                self._hg_dialog.lift()
                return
            except tk.TclError:
                self._hg_dialog = None
        dlg = tk.Toplevel(self.top)
        self._hg_dialog = dlg
        dlg.title("Add a Higgs voice")
        dlg.transient(self.top)
        dlg.protocol("WM_DELETE_WINDOW", self._hg_close_dialog)
        body = ttk.Frame(dlg, padding=12)
        body.pack(fill="both", expand=True)
        name_var, wav_var = tk.StringVar(), tk.StringVar()
        names = {n: c for n, c in LANGUAGE_CODES.items() if c in HIGGS_LANGUAGES}
        lang_var = tk.StringVar(value="English")
        ttk.Label(body, text="Name").grid(row=0, column=0, sticky="w", pady=3, padx=(0, 10))
        ttk.Entry(body, textvariable=name_var, width=24).grid(row=0, column=1, sticky="w")
        ttk.Label(body, text="WAV clip").grid(row=1, column=0, sticky="w", pady=3, padx=(0, 10))
        wav_row = ttk.Frame(body)
        wav_row.grid(row=1, column=1, sticky="we")
        ttk.Entry(wav_row, textvariable=wav_var, width=40).pack(side="left")

        def browse() -> None:
            chosen = filedialog.askopenfilename(
                parent=dlg, title="Voice clip", filetypes=[("WAV audio", "*.wav")])
            if chosen:
                wav_var.set(chosen)

        ttk.Button(wav_row, text="Browse…", command=browse).pack(side="left", padx=6)
        ttk.Label(body, text="Language").grid(row=2, column=0, sticky="w", pady=3, padx=(0, 10))
        ttk.Combobox(body, textvariable=lang_var, values=list(names), width=24,
                     state="readonly").grid(row=2, column=1, sticky="w")
        ttk.Label(body, text="Transcript").grid(row=3, column=0, sticky="nw", pady=3,
                                                padx=(0, 10))
        text = tk.Text(body, height=5, width=48, wrap="word")
        text.grid(row=3, column=1, sticky="we", pady=3)
        ttk.Label(body, text="3 to 30 seconds of one speaker, and exactly what is said.",
                  foreground="gray").grid(row=4, column=1, sticky="w")
        self._hg_dialog_err = ttk.Label(body, text="", foreground="#d33", wraplength=440,
                                        justify="left")
        self._hg_dialog_err.grid(row=5, column=0, columnspan=2, sticky="w", pady=(6, 0))
        row = ttk.Frame(body)
        row.grid(row=6, column=0, columnspan=2, sticky="e", pady=(10, 0))

        def submit() -> None:
            self._hg_dialog_err.configure(text="")
            error = self._hg_add_submit(name_var.get(), wav_var.get(),
                                        names.get(lang_var.get(), ""),
                                        text.get("1.0", "end-1c"))
            if error:
                self._hg_dialog_err.configure(text=error)
            else:
                self._hg_dialog_ok.configure(state="disabled")
                self._hg_dialog_err.configure(text="Adding the voice...", foreground="")

        self._hg_dialog_ok = ttk.Button(row, text="Add", command=submit,
                                        style="Accent.TButton" if sv_ttk else "TButton")
        self._hg_dialog_ok.pack(side="right")
        ttk.Button(row, text="Cancel", command=self._hg_close_dialog).pack(side="right",
                                                                           padx=(0, 8))
        # exposed so callers (and tests) can fill the form
        self._hg_form = (name_var, wav_var, lang_var, text, names)
        dlg.update_idletasks()
        try:
            dlg.grab_set()
        except tk.TclError:
            pass

    def _hg_voice_delete(self) -> None:
        name = self._hg_selected()
        if not name or self._hg_adding:
            return
        if name in HIGGS_PRESETS:
            self._hg_voice_msg.configure(text="Presets cannot be deleted.", foreground="")
            return
        if not messagebox.askyesno("Delete voice", f"Delete the voice {name}?", parent=self.top):
            return
        try:
            from . import higgs
            higgs.delete_custom_voice(Path(self.hooks.higgs_voices_dir()), name)
        except (ValueError, OSError) as e:
            messagebox.showerror("Delete failed", str(e), parent=self.top)
            self._refresh_higgs_voices()
            return
        self._hg_voice_msg.configure(text=f"Deleted {name}.", foreground="")
        self._hg_changed()

    def _hg_play_test(self) -> None:
        name = self._hg_selected()
        if not name:
            self._hg_voice_msg.configure(text="Select a voice first.", foreground="")
            return
        voice = HIGGS_PREFIX + name
        langs: list[str] = []
        try:
            from . import higgs
            langs = list(higgs.voice_languages(voice, Path(self.hooks.higgs_voices_dir())))
        except Exception:
            log.debug("voice languages failed", exc_info=True)
        lang = "en" if "en" in langs or not langs else langs[0]
        cfg = copy.deepcopy(self.hooks.get_config())
        cfg.speech.language_voices[lang] = voice
        self._hg_voice_msg.configure(text="", foreground="")
        try:
            self.hooks.play_test(cfg, HIGGS_TEST_TEXT, lang)
        except Exception as e:  # noqa: BLE001
            self._hg_voice_msg.configure(text=f"Failed: {e}", foreground="#d33")

    def _open_models(self) -> None:
        folder = self.hooks.models_dir()
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(str(folder))  # type: ignore[attr-defined]

    def _missing_files(self) -> list[str]:
        """Names (model_setup.files() keys) of the active files that are not installed."""
        speech = self.hooks.get_config().speech
        mdir = self.hooks.models_dir()
        table = model_setup.files()
        wanted = [model_choice(speech.model), "voices"]
        return [n for n in wanted if n in table and
                not model_setup.is_installed(mdir / table[n][0], table[n][1])]

    def _show_setup(self, missing: list[str]) -> None:
        if missing:
            size = sum(model_setup.files()[n][1] for n in missing)
            self._setup_btn.configure(text=f"Download voice (about {_fmt_size(size)})")
            self._setup.pack(fill="x", pady=(0, 10), before=self._model_frame)
        elif not self._busy:
            self._setup.pack_forget()

    def _load_voices(self) -> None:
        """Remember the Kokoro and Higgs voices on disk for the Voices section; Supertonic
        voices are the fixed F1..M5."""
        try:
            listed = list(self.hooks.voices())
        except Exception:
            log.debug("voice list failed", exc_info=True)
            listed = []
        self._hg_voices = [v for v in listed if is_higgs_voice(v)]
        self._kokoro_voices = [v for v in listed
                               if not is_supertonic_voice(v) and not is_higgs_voice(v)
                               and not is_kitten_voice(v)]
        self._sync_voice_rows()

    def _refresh_files(self) -> None:
        mdir = self.hooks.models_dir()
        speech = self.hooks.get_config().speech
        active = {_basename(speech.model), _basename(speech.voices)}
        for name, (filename, size) in model_setup.files().items():
            if model_setup.is_installed(mdir / filename, size):
                status = "Installed (active)" if filename in active else "Installed"
            elif (mdir / filename).exists():
                status = "Incomplete"
            else:
                status = "Not installed"
            self._tree.set(name, "status", status)
        self._show_setup(self._missing_files())

    def _set_busy(self, busy: bool, text: str = "") -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        for b in (self._dl_btn, self._del_btn, self._setup_btn):
            b.configure(state=state)
        for b in (self._cancel_btn, self._setup_cancel):
            b.configure(state="normal" if busy else "disabled")
        for label in (self._progress_label, self._setup_label):
            label.configure(text=text)
        if not busy:
            for bar in (self._progress, self._setup_progress):
                bar.configure(value=0)
        self._cancel.clear()

    def _selected_file(self) -> str | None:
        sel = self._tree.selection()
        return sel[0] if sel else None

    def _progress_cb(self, label: str) -> Callable[[int, int | None], None]:
        def cb(done: int, total: int | None) -> None:
            def ui() -> None:
                try:
                    if total:
                        text = f"{label}: {done / 1e6:.0f} / {total / 1e6:.0f} MB"
                        for bar in (self._progress, self._setup_progress):
                            bar.configure(mode="determinate", value=100.0 * done / total)
                    else:
                        text = f"{label}: {done / 1e6:.0f} MB"
                    for lbl in (self._progress_label, self._setup_label):
                        lbl.configure(text=text)
                except tk.TclError:
                    pass
            self._post(ui)
        return cb

    def _download_selected(self) -> None:
        name = self._selected_file()
        if self._busy:
            return
        if not name:
            # nothing picked: fetch whatever the active setup is missing
            self._download_missing()
            return
        self._download([name])

    def _download_missing(self) -> None:
        if self._busy:
            return
        missing = self._missing_files()
        if not missing:
            self._set_status("The active model and voices are already installed.")
            return
        self._download(missing)

    def _download(self, names: list[str]) -> None:
        cancel = self._cancel
        label = "Downloading " + " + ".join(FILE_ROWS[n] for n in names)
        cb = self._progress_cb(label)
        self._set_busy(True, f"{label}...")

        def run() -> None:
            error: Exception | None = None
            try:
                for n in names:
                    model_setup.download_named(n, self.hooks.models_dir(), cb, cancel)
            except Exception as e:  # noqa: BLE001
                error = e

            def finish() -> None:
                self._set_busy(False)
                self._refresh_files()
                if isinstance(error, model_setup.DownloadCancelled):
                    self._set_status("Download cancelled.")
                elif error is not None:
                    messagebox.showerror("Download failed", str(error), parent=self.top)
                else:
                    self._set_status("Downloaded. Loading the voice model...")
                    self._set_banner(None)
                    try:
                        err = self.hooks.apply(self.hooks.get_config())  # reload the engine
                    except Exception as e:  # noqa: BLE001
                        err = str(e)
                    hotkey = self.hooks.get_config().hotkey.read
                    self._set_status(f"Downloaded, but: {err}" if err else
                                     f"Voice ready: select text anywhere and press {hotkey}.")
            self._post(lambda: self._safe_ui(finish))

        threading.Thread(target=run, name="vibetts-download", daemon=True).start()

    def _delete_selected(self) -> None:
        name = self._selected_file()
        if self._busy or not name:
            return
        filename = model_setup.files()[name][0]
        path = self.hooks.models_dir() / filename
        if not path.exists():
            self._set_status(f"{filename} is not installed.")
            return
        if not messagebox.askyesno("Delete file", f"Delete {filename}?", parent=self.top):
            return
        self.hooks.stop()
        try:
            path.unlink()
        except OSError as e:
            messagebox.showerror("Delete failed", f"{e}\n\nQuit VibeTTS first if the model is "
                                 "in use.", parent=self.top)
        self._refresh_files()

    def _play_test(self) -> None:
        try:
            cfg = config_from_form(self.hooks.get_config(), self._collect())
        except ValueError as e:
            self._test_result.configure(text=str(e), foreground="#d33")
            return
        code = self._sel_code
        if not cfg.speech.language_voices.get(code):
            self._test_result.configure(
                text=f"{LANGUAGE_NAMES[code]} is off. Pick a voice to try it.",
                foreground="#d33")
            return
        text = self._sample.get().strip() or SAMPLE_TEXT
        self._test_result.configure(text="", foreground="")
        try:
            self.hooks.play_test(cfg, text, code)
        except Exception as e:  # noqa: BLE001
            self._test_result.configure(text=f"Failed: {e}", foreground="#d33")

    # -- About --------------------------------------------------------------------------
    def _build_about(self, f: ttk.Frame) -> None:
        ttk.Label(f, text="VibeTTS", font=("Segoe UI", 16, "bold")).pack(anchor="w")
        ttk.Label(f, text=f"Version {self.hooks.version}").pack(anchor="w", pady=(2, 8))
        ttk.Label(f, text="Local text-to-speech with Kokoro-82M (Apache 2.0), Supertonic 3 (OpenRAIL-M), Kitten TTS 2 Mini (licence not confirmed, see the Kitten tab) and Higgs Audio v3 (Boson non-commercial licence).",
                  wraplength=600, justify="left").pack(anchor="w")
        ttk.Label(f, text=f"App folder: {ROOT}", wraplength=600, justify="left").pack(
            anchor="w", pady=(6, 0))
        row = ttk.Frame(f)
        row.pack(anchor="w", pady=14)
        ttk.Button(row, text="Open config.toml", command=self._safe_call(
            lambda: self.hooks.open_config())).pack(side="left")
        ttk.Button(row, text="Open log folder", command=self._safe_call(
            lambda: self.hooks.open_logs())).pack(side="left", padx=8)

    def _safe_call(self, fn: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                log.exception("settings action failed")
                messagebox.showerror("VibeTTS", str(e), parent=self.top)
        return run

    def _safe_ui(self, fn: Callable[[], None]) -> None:
        try:
            fn()
        except tk.TclError:
            pass

    # -- state ------------------------------------------------------------------------
    def _populate(self) -> None:
        cfg = self.hooks.get_config()
        form = form_from_config(cfg)
        for key, value in form.items():
            if key in self._vars or key == "language_voices":
                self._set_form_var(key, value)
        self._load_voices()
        self._refresh_supertonic()
        self._refresh_kitten()
        self._refresh_higgs()
        self._refresh_export()
        self._refresh_mcp()
        self._refresh_reader(init_ticks=True)
        try:
            self._device_combo.configure(values=["", *self.hooks.output_devices()])
        except Exception:
            self._device_combo.configure(values=[""])
        self._snapshot = self._collect()
        self._show_start.set(bool(cfg.ui.show_settings_on_start))
        try:
            self._autostart.set(bool(self.hooks.is_autostart()))
        except Exception:
            self._autostart.set(False)
        self._refresh_files()
        self._check_chord()
        self._set_status("")

    def _collect(self) -> dict[str, Any]:
        form = {k: v.get() for k, v in self._vars.items()}
        form["language_voices"] = dict(self._lang_voices)
        if "read_language" in form:
            form["read_language"] = read_from_label(form["read_language"])
        return form

    def _is_dirty(self) -> bool:
        norm = lambda d: {k: (v.strip() if isinstance(v, str) else v) for k, v in d.items()}  # noqa: E731
        return norm(self._collect()) != norm(self._snapshot)

    def _set_status(self, text: str) -> None:
        try:
            self._status.configure(text=text)
        except tk.TclError:
            pass

    def _set_banner(self, text: str | None) -> None:
        if text:
            self._banner.configure(text=text)
            self._banner.pack(side="top", fill="x", pady=(0, 8), before=self._nb)
        else:
            self._banner.pack_forget()

    def _on_show_start(self) -> None:
        try:
            self.hooks.set_show_on_start(bool(self._show_start.get()))
        except Exception:
            log.exception("could not save show-on-start")

    def _on_autostart(self) -> None:
        try:
            self.hooks.set_autostart(bool(self._autostart.get()))
        except Exception:
            log.exception("could not change autostart")
        try:
            self._autostart.set(bool(self.hooks.is_autostart()))
        except Exception:
            pass

    def save(self) -> bool:
        try:
            cfg = config_from_form(self.hooks.get_config(), self._collect())
        except ValueError as e:
            messagebox.showerror("Invalid setting", str(e), parent=self.top)
            return False
        try:
            err = self.hooks.apply(cfg)
        except Exception as e:  # noqa: BLE001
            log.exception("apply failed")
            messagebox.showerror("Could not save", str(e), parent=self.top)
            return False
        self._snapshot = self._collect()
        self._refresh_files()
        if err:
            self._set_status(f"Saved, but: {err}")
        else:
            self._set_status("Saved.")
        return True

