# VibeTTS

Read selected text aloud on Windows with a local voice. Select text in any app, press **Alt+Win**, and it is spoken right away; press again (or **Esc**) to stop. Runs [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (English, Spanish, French, Hindi, Italian, Portuguese) and [Supertonic 3](https://huggingface.co/Supertone/supertonic-3) (31 languages, including Croatian), plus two optional engines, Higgs Audio v3 (about 100 languages) and [Kitten TTS 2 Mini](https://huggingface.co/KittenML/kitten-tts-2-mini) (15 languages, 68 voices), on the CPU through ONNX Runtime: no GPU, no account, no cloud.

Sister app of [VibeFlow](https://github.com/Tihi321/vibe-whisper-flow) (voice → text). VibeTTS goes the other way (text → voice); text translation is planned next.

## Features

- System-wide hotkey: reads the current selection, falls back to the clipboard when nothing is selected
- Streams sentence by sentence: the first audio plays about 0.4 s after the text is grabbed, the rest is generated while it speaks (Kokoro runs ~8x faster than real time on a Ryzen AI Max+ 395)
- Four engines, one voice per language: **Kokoro** (English, Spanish, French, Hindi, Italian, Portuguese), **Supertonic 3** (31 languages, 10 voices F1..F5 / M1..M5), the optional **Higgs Audio v3** (about 100 languages, presets F1 F2 M1 M2 plus your own voices; slower than real time on a CPU, see below) and the optional **Kitten TTS 2 Mini** (15 languages, 68 voices, about 6 to 11x real time). Voices from different engines can be mixed, one voice per language. The language of each read is detected from the text; a tray switch forces one language, and any language can be turned off
- All audio is 44.1 kHz mono (Supertonic natively, Kokoro resampled up from 24 kHz)
- Speed, pause between sentences, volume, output device
- Export to an audio file (WAV or MP3, 44.1 kHz): type or paste text, or open a .txt, .md, .html, .docx, .epub or .pdf document (Settings > Export)
- Book reader in your browser (.epub and .txt): chapters, the sentence being read is highlighted, your place is remembered; a Chrome extension reads web pages aloud the same way
- Local MCP server so AI agents (Claude Code and others) can speak text or turn text and documents into audio files (off by default)
- Cleans markdown before reading (no "asterisk asterisk", web addresses become "link")
- Restores your clipboard after copying the selection (text, images, files, rich text)
- Status pill while reading, tray icon with language, voice and speed menus, Settings window
- Portable Windows build (`VibeTTS.exe`): no Python needed on the target machine

## Requirements

- Windows 10 / 11, Python 3.11+ (to run from source)
- About 120 MB for the Kokoro int8 model and voices, downloaded from the Settings window
- Optional: about 400 MB for Supertonic 3 (most languages, and English if you prefer it), downloaded from **Settings > Supertonic**
- Optional: 3.85 GB for Higgs Audio v3 (about 100 languages) and 4 to 5 GB of free RAM while it is loaded, downloaded from **Settings > Higgs**
- Optional: 154 MB for Kitten TTS 2 Mini (15 languages, 68 voices) and about 0.8 GB of RAM while it is in use, downloaded from **Settings > Kitten**. Its licence is not confirmed, see License below

## Install

```powershell
git clone git@github.com:Tihi321/vibe-tts-flow.git
cd vibe-tts-flow
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# model + voices into .\models (or use the Download button in Settings > Kokoro)
python -m vibetts.model_setup            # add --model fp32 for the larger model
python -m vibetts.model_setup --supertonic   # optional: Supertonic 3 (most languages), ~400 MB into .\models\supertonic-3
python -m vibetts.model_setup --higgs        # optional: Higgs Audio v3 (~100 languages), 3.85 GB into .\models\higgs-audio-v3
python -m vibetts.model_setup --kitten       # optional: Kitten TTS 2 Mini (15 languages, 68 voices), 154 MB into .\models\kitten-tts-2-mini
```

## Run

```powershell
pythonw run.pyw            # background, no console window
python run.pyw --console   # prints the log to the terminal
python -m vibetts --say "Hello there"                 # speak once, no tray
python -m vibetts --say "Hello there" --out out.mp3   # write an audio file instead (.wav or .mp3; --wav still works)
python -m vibetts --doc C:\path\to\book.epub --out book.mp3   # a whole document to an audio file
python -m vibetts --say "Dobar dan" --voice higgs:F1 --lang hr   # --voice / --lang pick the voice and language (default: as the hotkey would)
python -m vibetts --open C:\path\to\book.epub        # open a book in the reader (starts the app if needed)
```

A speaker icon appears in the tray. Left-click it for Settings, right-click for the menu (language, voices, speed, stop, launch at login, quit). `--hidden` starts without opening the Settings window (used by launch at login). The first start opens Settings on the Kokoro tab when the model is missing: click **Download voice** (see below).

## Export to an audio file

Open **Settings > Export** (or tray > **Export audio…**). Type or paste text, or press **Open document…** to load a `.txt`, `.md`, `.html`, `.docx`, `.epub` or `.pdf` file. Only text-based PDFs work: scanned pages have no text to read. Pick a voice and speed. Then press **Export…** and choose where to save.

The file name's extension picks the format:

- `.mp3`: the default, 44.1 kHz mono (MPEG-1 Layer III), 64 kbps by default, about 0.5 MB per minute. Bitrates: 32, 48, 64, 96, 128, 160, 192, 256 or 320 kbps.
- `.wav`: 44.1 kHz 16-bit mono, about 5.3 MB per minute.

In the **Language** box pick `Auto` (the same detection as the hotkey) or one of the languages (Supertonic's 31 plus those only Higgs reads); the voice list then shows the voices that read it. The format, MP3 bitrate and default folder (`~\Documents\VibeTTS`) are saved in `[export]` in `config.toml`.

The export runs in the background with a progress bar and **Cancel**; a cancelled or failed export leaves no file behind. Reading aloud has priority: if you press the hotkey while an export runs, the export pauses until the reading ends. Only one export runs at a time, whether it comes from the window or from an agent. Export ignores the playback volume.

## Agents (MCP)

VibeTTS can run a small [MCP](https://modelcontextprotocol.io) server inside the app, so AI agents can use your local voices. Turn it on in **Settings > Agents (MCP)** and press **Save**. The tab shows the status and the command to connect Claude Code:

```powershell
claude mcp add --transport http vibetts http://127.0.0.1:7723/mcp
```

The same setting as `.mcp.json`: `{"mcpServers": {"vibetts": {"type": "http", "url": "http://127.0.0.1:7723/mcp"}}}`. Any client that supports the Streamable HTTP transport works. The server only runs while VibeTTS is running.

**Headless (for scripts and agents).** `python -m vibetts --mcp-only [--port N]` serves the same MCP tools with no tray, hotkey or window, with MCP forced on (the port comes from `[mcp] port` unless `--port` is given). Stop it with Ctrl+C. It does not use the single-instance lock, so it cannot run next to the normal app on the same port; `speak` is not available there (use `synthesize_to_file` / `synthesize_batch`).

| Tool | What it does |
|---|---|
| `synthesize_to_file` | Turns `text` or a document `path` into a 44.1 kHz `.wav` / `.mp3` file. Optional: `output`, `format`, `voice`, `lang`, `speed`, `overwrite`. Returns the path, duration, size, voice and language |
| `speak` | Reads text aloud on your speakers, like the hotkey, and replaces what is playing. Optional: `voice`, `lang`, `speed`. With `wait = true` it returns when it has finished |
| `synthesize_batch` | Many short clips in one call: `items` = `[{text, output, voice?, lang?, speed?}]` (absolute `output` paths ending in `.wav` / `.mp3`), optional `overwrite`. The model is loaded once and stays loaded; up to 500 items; runs in the same one-at-a-time export queue (it pauses while the app reads aloud). Returns one `{output, duration_s, ok, error}` per item; a failing item does not stop the others |
| `list_voices` | `voices` (`id`, `label`, `engine`, `languages`), the 31 `languages` (`code`, `name`), the configured `language_voices` (language code -> voice, empty = Off), `read_language`, `supertonic_installed` and `kitten_installed` |
| `stop` | Stops reading; `cancel_export = true` also cancels a running export |

`voice` takes a Kokoro id (`af_heart`, each reads one language: `a*`/`b*` English, `e*` Spanish, `f*` French, `h*` Hindi, `i*` Italian, `p*` Portuguese) a Supertonic id (`supertonic:F1` .. `supertonic:M5`, needs the Supertonic download) or a Higgs id (`higgs:F1`, `higgs:F2`, `higgs:M1`, `higgs:M2`, or `higgs:<name>` for your own voice; needs the Higgs download, and is slower than real time on a CPU), or a Kitten id (`kitten:giulia`; 15 languages, needs the Kitten download; `list_voices` shows the languages of each). `lang` is any code `list_voices` returns (the 31 Supertonic codes plus the Higgs ones such as `bs`, `sr`, `mk`, `ca`; Supertonic voices read only the 31, Higgs voices every code except `ja`). Leave both out to get what the hotkey would do: the language is detected from the text and read with that language's configured voice. A `lang` without a `voice` uses that language's configured voice; a Kokoro `voice` without `lang` reads its own language; a Kokoro `voice` with another `lang` is an error.

**Security.** The server is off by default.

- **Who can reach it.** It listens on `127.0.0.1` only, so other computers cannot reach it. Requests whose `Host` or `Origin` is not localhost are refused, which stops web pages from calling it through DNS rebinding.
- **No password.** Any program on this computer can use it while it is on.
- **Where files go.** An `output` path can be absolute; a bare file name goes into the export folder. Only `.wav` and `.mp3` are written, and an existing file is only replaced with `overwrite = true`.
- **Size limit.** `[mcp] max_chars` (default 200000) limits the text of one call.

## Book reader

VibeTTS serves a small reader page on your own computer (`http://127.0.0.1:7724/`, on by default). The browser only shows the text; the voice plays through VibeTTS on your speakers, like the hotkey.

- **Open it:** tray > **Open reader** (or Settings > Reader > **Open reader**).
- **Add books:** drag a `.epub`, `.txt` (or `.md`, `.html`, `.docx`, `.pdf`) file onto the page, or use the file picker. Books are copied into the `library` folder next to the app (`[reader] library_folder`); the same file is only stored once.
- **Read:** the book opens with its chapter list on the left. Press play, or click a sentence to start there. The sentence being read is highlighted and scrolled into view, and the next chapter starts when one ends.
- **Resume:** the chapter and sentence are saved as you go; reopening a book continues from there.
- **Controls:** play/pause, previous/next sentence and chapter, voice (default: as configured), speed, font size, light or dark theme.
- **Keyboard:** **Space** plays or pauses, **Left** / **Right** move one sentence, **Esc** stops.
- **Pause from the tray:** tray > **Pause** / **Resume** works for any reading, including the hotkey.
- Pressing the hotkey (or an agent using `speak`) while a book is playing replaces it; the page then shows that it is playing elsewhere.

## Open books from Windows

Settings > **Reader** > **Open books with VibeTTS**: tick `.epub` (and `.txt` if you want it), press **Register**. This only adds VibeTTS to the **Open with** list for your user (no admin rights, nothing outside your own registry). Windows does not allow an app to make itself the default, so then either:

- right-click a book in Explorer > **Open with** > **VibeTTS** > **Always**, or
- press **Choose default app…** and pick VibeTTS in Windows Settings.

The book is imported and opened in the reader, whether VibeTTS was running or not (`VibeTTS.exe --open "C:\books\story.epub"` does the same from a shell). **Remove** undoes the registration. Your `.txt` default is never changed by VibeTTS.

## Chrome extension

The extension in the `extension` folder (also `dist\VibeTTS-chrome-extension-<version>.zip` after a build) reads web pages aloud through the running VibeTTS app and highlights the sentence being read.

1. Open `chrome://extensions` and turn on **Developer mode**.
2. Choose **Load unpacked** and pick the `extension` folder (Settings > Reader > **Open extension folder** opens it).
3. VibeTTS must be running with the reader turned on. The extension id is fixed (`injaiiefkhoimpkeandbjfbnnjddaceh`) and is already allowed in `[reader] extension_ids`.

Use it from the right-click menu:

| Menu item | What it reads |
|---|---|
| **Read selection** | Only the selected text |
| **Read article from here** | The article, starting at the sentence you clicked or selected |
| **Read whole article** | The whole article (the main text of the page, without menus and sidebars) |

Shortcuts (change them at `chrome://extensions/shortcuts`): **Alt+Shift+R** reads the selection or the article, **Alt+Shift+P** pauses or resumes, **Alt+Shift+S** stops. The toolbar popup shows whether VibeTTS is reachable and has play/pause, stop, previous/next sentence, **Read this page**, voice, speed and the port.

Only the extension with an id in `[reader] extension_ids` and pages served by the reader itself can call the API (see Security below).

## How to use

| Action | Result |
|---|---|
| Select text, press **Alt+Win** | Reads the selection aloud |
| Press **Alt+Win** with nothing selected | Reads the clipboard text (turn off in Settings) |
| **Alt+Win** or **Esc** while reading | Stops |
| Tray > **Language** | `Auto (detect language)` or `Always <language>` for each enabled language |
| Tray > **Voices** / **Speed** | **Voices** has a submenu per enabled language (Off, its Kokoro voices, Supertonic voices, Higgs voices, Kitten voices); changes apply to the next read |

Pill colours: blue animated dots = starting / loading the model, violet = reading, green = done, red text = error.

## Reader settings

```toml
[reader]
enabled = true               # local book reader and Chrome extension API (127.0.0.1 only)
port = 7724                  # 1024 .. 65535
library_folder = "library"   # imported books; relative paths are next to the app
max_chars = 500000           # longest text one read request may carry; 0 = no limit
extension_ids = ["injaiiefkhoimpkeandbjfbnnjddaceh"]   # Chrome extensions allowed to call the API
```

**Security.** The reader listens on `127.0.0.1` only and refuses requests whose `Host` is not localhost (DNS rebinding). A request that carries an `Origin` header must come from the reader page itself or from `chrome-extension://<id>` with an id in `extension_ids`; changing requests without an allowed `Origin` are refused, except `POST /api/open`, which a second `VibeTTS --open` launch uses (browsers always send `Origin` on cross-site posts, so a web page cannot use it). There is no password: any program on this computer can use the API while it is on. Logs record lengths and counts, never the text. Set `enabled = false` to turn it off.

## Hotkey

Edit it in Settings > General or in `config.toml`:

```toml
[hotkey]
read = "alt+win"     # other examples: "ctrl+shift+r"  "f9"  "ctrl_r+r"
```

Chords use the same names as VibeFlow: `ctrl` `alt` `shift` `win`, sides like `ctrl_r` `lwin`, keys `a`..`z`, `0`..`9`, `f1`..`f24`, `space`, `vk:<number>`. The keyboard hook is passive, so the keys still reach the focused app. Chords with `win` inject a no-op key so the Start menu does not open. Avoid `ctrl+alt` on keyboards that use AltGr (it is the same as Ctrl+Alt). The default `alt+win` does not clash with VibeFlow's `ctrl+win`.

## How the selection is read

VibeTTS waits until you release the hotkey (and any other modifier), saves the clipboard, sends a copy shortcut to the focused app, waits up to 400 ms for the clipboard to change, reads the text, then puts the old clipboard back.

- **Terminals** (Windows Terminal, conhost, Git Bash/mintty, ConEmu, PuTTY, WezTerm, Alacritty) get **Ctrl+Insert** instead of Ctrl+C, because Ctrl+C with nothing selected would interrupt the running program. The terminal panel inside an editor (VS Code, Zed) cannot be told apart from the editor, so it gets Ctrl+C: select something before pressing the hotkey there.
- **Editors** such as VS Code and Zed copy the current line when nothing is selected, so the hotkey reads that line.
- **Clipboard history (Win+V)** keeps a copy of the selected text, because the app itself does the copy. The restore of your previous clipboard is marked so it does not appear in the history again.
- If an app is slow to answer, raise `[selection].copy_timeout_ms`.

## Engines, per-language voices and language detection

| Engine | Languages | Voices | Size | Speed |
|---|---|---|---|---|
| Kokoro-82M | English (American, British), Spanish, French, Hindi, Italian, Portuguese (Brazilian) | 41 (`af_heart`, `bf_emma`, `ef_dora`, `ff_siwis`, `pf_dora` ...) | 92 MB (int8) | ~8x real time |
| Supertonic 3 | 31: English, Croatian, German, Slovenian, Spanish, French, Russian, Japanese ... | 10: F1..F5, M1..M5 | ~400 MB | ~11x real time |
| Higgs Audio v3 (optional) | 100: 30 of Supertonic's 31 (not Japanese), plus Bosnian, Serbian, Macedonian, Albanian, Catalan and others | 4 presets (F1 F2 M1 M2) and your own clips | 3.85 GB | slower than real time on a CPU (see below) |
| Kitten TTS 2 Mini (optional) | 15: English, German, Spanish, Italian, Portuguese, Russian, French, Hindi, Danish, Finnish, Korean, Dutch, Swedish, Swahili, Turkish. No Croatian, no Japanese | 68 (`kitten:eleanor`, `kitten:giulia` ...) | 154 MB | about 6 to 11x real time |

Every language has its own voice, set in **Settings > Voice** (or `[speech.language_voices]` in `config.toml`): pick a language, then its engine (Supertonic, Kokoro where it reads that language, or Off) and voice. English defaults to Kokoro `af_heart`, every other language to Supertonic `F1`. A language set to **Off** is never read and never detected. Languages only Higgs reads (Bosnian, Serbian, Macedonian, Albanian, Catalan ...) start **Off** and offer Higgs or Off.

Every read decides its language once, up front, from the whole text, among the enabled languages (all 31 by default). Detection is local and offline ([py3langid](https://github.com/adbar/py3langid)); very short text (under 4 words) counts as English, so a Croatian name in an English sentence does not switch voices. **Read** in Settings > Voice (or tray > **Language**) sets `Auto (detect language)` or `Always <language>`. Without the Supertonic download, a language falls back to its Kokoro default voice, or Kokoro English, with a hint to download Supertonic. A language set to a Higgs voice falls back the same way when Higgs is not installed (or the custom voice was deleted): to its Supertonic voice if Supertonic is installed and reads it, else Kokoro. A language set to a Kitten voice also falls back when Kitten is not installed: to its Supertonic voice `F1` if Supertonic is installed and reads the language, else its Kokoro voice, else Kokoro English, with the hint "Download Kitten in Settings".

Detection only picks among languages py3langid knows. These enabled languages are never detected and are reached only through **Read > Always (language)**, tray > **Language**, or an explicit `lang` (CLI `--lang`, MCP `lang`): ast, ceb, ckb, kam, kea, luo, mhr, mi, ny, sd, umb. Closely related languages can be confused: Croatian text is still detected as Croatian with Bosnian and Serbian enabled in the samples tested here, but a Bosnian sample came out as Croatian, so use **Always Bosnian** for it.

Pick voices in the tray (**Voices** > language) or Settings > Voice. `af_heart` (American, female) is the default and the best rated Kokoro voice; `af_bella` and `bf_emma` are other well-rated English voices, `am_michael` and `bm_george` are good male ones. Old `voice`, `english_*`, `other_*` and `language_mode` settings are migrated automatically on the first start.

| Kokoro model | Size | Speed | Notes |
|---|---|---|---|
| `int8` (default) | 92 MB | ~8x real time | Same speed, nearly the same sound |
| `fp32` | 326 MB | ~8x real time | Original weights |

Kokoro files come from the [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) release `model-files-v1.0` and live in `models\` next to the app. `preload = true` loads the model(s) your language voices need at startup (about 1 s each; the running app uses about 260 MB of RAM) so the first read starts at once.

**Supertonic.** Download it once in **Settings > Supertonic** (about 400 MB from [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3), into `models\supertonic-3`, progress bar, resumable, Cancel) or with `python -m vibetts.model_setup --supertonic`. The same tab sets the quality (4 to 16 steps, default 8: fewer is faster, more sounds better) and deletes the files again. The Supertonic 3 model is released under the OpenRAIL-M license; read its terms before using the audio commercially.

**Higgs Audio v3.** An optional third engine ([Higgs Audio v3 TTS 4B](https://huggingface.co/onnx-community/higgs-audio-v3-tts-4b), community ONNX build, int4 `cpu_int4` graphs). Download it in **Settings > Higgs** (3.85 GB into `models\higgs-audio-v3`) or with `python -m vibetts.model_setup --higgs`. It works like the other engines (hotkey reads, export, MCP, tray, per-language voices), with these differences:

- *Speed.* In a measurement on a Ryzen AI Max+ 395 (CPU, 8 ONNX Runtime threads) it ran at 1.4 to 1.8 seconds of compute per second of audio (zero-shot 1.37 to 1.55, with a voice clip 1.65 to 1.78). Live reads therefore pause between chunks, and a one-minute export takes roughly two minutes. Other machines were not measured.
- *Memory.* About 4.4 to 4.8 GB of RAM while loaded (up to about 7.5 GB while encoding a new voice clip). The engine is unloaded when no language uses Higgs any more or its files are deleted.
- *Voices.* A voice is a reference clip (and its transcript) per language. The presets F1, F2, M1, M2 ship with the app; **Settings > Higgs > Voices > Add...** adds your own (a WAV of 3 to 30 seconds, its transcript, a name and a language) under `models\higgs-voices`. A clip in the language being read works much better than one in another language, so give a voice a clip for each language you read with it; a missing clip falls back to a related language, then English.
- *Not done.* Numbers and dates are not normalised (one Croatian amount with thousands separators was misread in the spike), and the speed slider only approximates speed (a prompt tag with a weak effect).
- *Licence.* The Higgs Audio v3 weights come under the Boson AI Higgs Audio v3 Research and Non-Commercial License: personal and hobbyist non-commercial use only. Distributing a product or app that uses them, or earning revenue from them, needs a commercial licence from Boson AI; this licence has no creator grant. VibeTTS only downloads the files on your request and does not redistribute them.

**Kitten TTS 2 Mini.** An optional fourth engine ([KittenML/kitten-tts-2-mini](https://huggingface.co/KittenML/kitten-tts-2-mini), int8 ONNX). Download it in **Settings > Kitten** (154 MB into `models\kitten-tts-2-mini`, every file checked by SHA-256) or with `python -m vibetts.model_setup --kitten`. It needs no new Python package. It works like the other engines (hotkey reads, export, book reader, Chrome extension, MCP, tray, `--voice kitten:<name>`), with these differences:

- *Languages and voices.* 15 languages (English, German, Spanish, Italian, Portuguese, Russian, French, Hindi, Danish, Finnish, Korean, Dutch, Swedish, Swahili, Turkish) and 68 voice names, ids like `kitten:giulia`. **There is no Croatian voice in Kitten**: Croatian stays with Supertonic or Higgs (Kokoro has none either). Japanese is not offered with Kitten either (it would need five more packages); Supertonic reads Japanese. Nine English names (eleanor, martha, serena, iris, grace, edith, diana, otis, vincent) have voice data in English, Spanish, Italian, Portuguese, German and Russian only; in the last five they are listed after a language's own voices: `kitten:eleanor` in the German row speaks German.
- *Speed and memory.* About 6 to 11x real time on a Ryzen AI Max+ 395; the model takes about 4 s to load and the engine about 0.8 GB of RAM while in use. It is unloaded when no language uses Kitten any more or its files are deleted.
- *Cleaned audio.* The model's start-of-text pause is capped and real silence at the start is trimmed, which removes a stray sound some voices made before the first word. Voice loudness is evened out so mixing engines does not jump in volume.
- *Not done.* Numbers and abbreviations are spelled out for English only (espeak reads digits in the other languages), no British English phonemes, and English words differ from the reference package on about 0.7 % of words. Nobody has listened to every voice yet; some quiet voices are boosted by 10 dB or more and may carry more hiss.
- *Licence.* Not confirmed, see License below.

**44.1 kHz.** Everything leaves the app at 44.1 kHz: Supertonic natively, Kokoro, Higgs and Kitten (all 24 kHz) resampled up with [soxr](https://github.com/dofuuz/python-soxr), so there is one output stream and one export format.

## Portable build (exe)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build.ps1             # -SkipTests to skip pytest
powershell -ExecutionPolicy Bypass -File scripts\build.ps1 -NoModel    # app-only zip, no model download
```

One run produces:

| Output | Size | Contents |
|---|---|---|
| `dist\VibeTTS\VibeTTS.exe` | | Ready to run, model included |
| `dist\VibeTTS-chrome-extension-<version>.zip` | small | The Chrome extension (also copied to `dist\VibeTTS\extension`) |
| `dist\VibeTTS-<version>-win64.zip` | ~56 MB | App only: the first start offers **Download voice** (about 121 MB); Supertonic is downloaded from Settings when you want it |
| `dist\VibeTTS-<version>-win64-with-model.zip` | ~140 MB | App + int8 model + voices, works offline |

The model files are downloaded once into `build\models` and reused by later builds. Unzip anywhere and run `VibeTTS.exe`. The exe is unsigned, so SmartScreen may warn: **More info**, then **Run anyway**. All data lives next to the exe: `config.toml`, `logs\`, `models\`. Each build deletes and recreates `dist\VibeTTS`, so copy the folder elsewhere before using it day to day.

## Getting the voice models from the app

Supertonic has its own **Supertonic** tab with the same download, delete and status controls (see above). When the Kokoro model is missing, the Settings window opens on the **Kokoro** tab with a **Voice model not installed** panel: click **Download voice** (progress bar, Cancel). The tray menu also shows **Download voice model…** until the engines your language voices need are installed. The **Model files** list on the same tab downloads or deletes single files (int8, fp32, voices) and **Open folder** shows the models folder. After a download the model loads straight away; no restart is needed.

## Permissions and caveats

- No special permission is needed for the keyboard hook, `SendInput` or the clipboard.
- **Elevated apps (UIPI):** the hotkey and the copy do not reach apps running as Administrator unless VibeTTS also runs elevated.
- **Antivirus / EDR** may flag keyboard hooks: allow-list `VibeTTS.exe` (or the venv's `python.exe` / `pythonw.exe`).
- **Esc** is observed passively, so it still reaches the app you are in.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Nothing selected" although text is selected | The app answered too slowly: raise `copy_timeout_ms`; or it is elevated (see above) |
| Reads the wrong thing in a terminal | Select the text first; terminals only copy a selection |
| No sound | Check Settings > Voice > Output device (blank = Windows default) and the log (`logs\vibetts.log`) |
| "Download the voice model" | Settings > Kokoro > Download voice, or `python -m vibetts.model_setup` |
| Croatian (or other) text is read by the English voice | Supertonic is not downloaded (Settings > Supertonic), or Tray > Language is set to `Always English` |
| Text is read in the wrong language | Detection is a guess for short or mixed text: set Tray > Language to `Always <language>`, or turn unwanted languages Off in Settings > Voice |
| Slow first read | Turn on "Load the model at startup" |
| "Kitten is not installed" or "The Kitten model file is not the expected version" | Settings > Kitten > Download (or `python -m vibetts.model_setup --kitten`); for the second message delete the Kitten files there and download them again |
| Croatian has no Kitten voice | Kitten does not read Croatian: use Supertonic `F1` or a Higgs voice for it (Kokoro has none either) |

## Privacy

Everything runs locally; the only network access is the optional model download from Hugging Face. Selected text is never written to disk (only its length goes to the log). Export writes only the audio file you choose; the text is not stored. The MCP server is off by default and only listens on 127.0.0.1. The book reader (on by default) also listens on 127.0.0.1 only and keeps your books and reading positions in the `library` folder next to the app. No telemetry.

## Project layout

```
run.pyw                  launcher (used by autostart)
config.example.toml      copied to config.toml on first run
scripts/build.ps1        builds the portable exe + zip
packaging/VibeTTS.spec   PyInstaller spec
vibetts/
  app.py                 wiring: hotkey -> selection -> speech; tray and settings hooks; export, MCP and reader bridges; --say/--doc/--open CLI
  export.py              streaming export to WAV / MP3 (lameenc), 44.1 kHz
  docload.py             text (and chapters) from .txt .md .html .docx .epub .pdf
  mcp_server.py          local MCP server (stdlib HTTP, JSON-RPC) and its tools
  reader_server.py       local reader API (stdlib HTTP): web reader files, playback, library, /api/open
  reading.py             reading session: items, current sentence, pause/seek, long-poll status
  library.py             book library: stored files, parsed chapters, reading positions
  fileassoc.py           "Open with VibeTTS" registration for .epub / .txt (HKCU)
  hotkeys.py             global hotkey listener (named bindings), chord parsing
  selection.py           copy the selection, snapshot and restore the clipboard
  langdetect.py          language detection (py3langid) among the enabled languages
  textprep.py            markdown cleanup, sentence chunking
  tts.py                 Kokoro engine (soxr resampling to 44.1 kHz), streaming speaker, audio output, voice labels
  supertonic.py          Supertonic 3 engine (ONNX, 31 languages)
  higgs.py               Higgs Audio v3 engine (ONNX, about 100 languages, reference-clip voices)
  kitten.py              Kitten TTS 2 Mini engine (ONNX, 15 languages, 68 voices; pinned download table)
  kitten_g2p.py          Kitten text-to-phoneme front end (English dictionaries and word model, espeak for the rest)
  model_setup.py         Kokoro, Supertonic, Higgs and Kitten model downloader (also a CLI)
  overlay.py             status pill (tkinter)
  tray.py                tray icon and menu
  settings_ui.py         Settings window (tkinter + sv-ttk)
  config.py              config handling, frozen-aware paths
  autostart.py           Run-key launch at login
  single_instance.py     one running copy; second launch shows the window
  web/                   the web reader (HTML, CSS, JS; no build step)
extension/               Chrome extension (Manifest V3, load unpacked)
models/                  downloaded voice models (kokoro files, supertonic-3, higgs-audio-v3, kitten-tts-2-mini)
tests/                   unit tests (test_kitten.py covers the Kitten engine and front end)
```

## License

MIT (placeholder). Kokoro-82M weights: Apache 2.0. Supertonic 3 model: OpenRAIL-M (downloaded separately; the inference code in `supertonic.py` is ported from the MIT-licensed `supertonic` SDK). Higgs Audio v3 weights: Boson AI Higgs Audio v3 Research and Non-Commercial License (downloaded separately, personal non-commercial use only; a commercial licence from Boson AI is needed for any product, app distribution or revenue).

**Kitten TTS 2 Mini: licence not confirmed.** Kitten's model files are NOT part of this repository and are not bundled in the exe or in any zip. They are downloaded from Hugging Face and GitHub only when you ask for them (Settings > Kitten or `--kitten`). Their licence is unclear: the model card says Apache-2.0, but the project README on GitHub says the models are licensed separately and points to the Stellon Labs Community License, and issue #203 on the KittenML repository asks for written confirmation and has no answer. The stricter licence allows personal and non-commercial use only; commercial use needs registration with KittenML and distributing a product that uses the model has further conditions. If you plan any commercial use, check with KittenML first. The code in `kitten.py` and `kitten_g2p.py` is ported from the Apache-2.0 `kittenml` package and `misaki` (credited in the file headers); the English word list is CMUdict (BSD 2-clause, Carnegie Mellon University).
