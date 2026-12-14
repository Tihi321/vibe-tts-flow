---
status: done
request: REQ-0003
repos: [vibe-tts-flow]
branch: none
updated: 2026-12-14
---
# VTF-10: Kitten TTS 2 Mini as a fourth, optional engine

Request: "ok add then both mini along side kokoro as another choice, then i can mix voices from 2 models, more options".

Reading agreed: Kitten voices can be picked per language wherever Kokoro, Supertonic and Higgs voices can, and they read aloud live, not only in exports. "Mix" means one voice per language from any engine, not blending two voices. Kokoro stays, and stays the default. Existing configs keep working unchanged.

**Git:** the user works directly on `master` in this repo. Do not create a ticket branch. Commit nothing until the user asks.

Evidence: `benchmark.md` in this folder, and the planning spikes in `.claude/temp/kitten-plan/` (git-ignored; keep it until this ticket is done, because workers port code from `spike/`). Nobody has listened to anything: every audio statement below is a measurement or a speech-recognition result.

## Scope

- New engine `vibetts/kitten.py` (ONNX Runtime and numpy, no PyTorch, no spaCy, **no new pip dependency**) and its text-to-phoneme front end `vibetts/kitten_g2p.py`.
- 15 languages, 113 language/voice pairs, 68 voice names.
- Voice ids `kitten:<name>`, usable in Settings > Voice, tray, hotkey reads, export, book reader, Chrome extension, MCP, `--voice`.
- A **Kitten** tab in Settings with download, delete and status, plus `python -m vibetts.model_setup --kitten`.
- Pinned download with SHA-256 checks.
- The stray sound and the opening silence removed; voice loudness evened out.
- README, `config.example.toml`, exe build.

## Out of scope

- Blending voices; changing any default voice; bundling Kitten files in the repo or in a zip.
- Japanese (see decision 3), Croatian (the model has none), British English phonemes.
- The int4 model (slower than int8 here: RTF 0.18 against 0.11) and other Kitten models.
- Number and abbreviation spelling for languages other than English (espeak reads digits itself, as in the package).
- Checksums for the Kokoro, Supertonic and Higgs downloads.

## Findings and decisions

### 1. Runtime without PyTorch

The `kittenml` package needs torch, transformers and spaCy, and only for English. The app can run the same model with what it already ships: `onnxruntime`, `numpy`, and espeak through `phonemizer` + `espeakng_loader` (both come with `kokoro-onnx`).

**The 14 other languages:** espeak, misaki's symbol map and a few symbol folds. A 60-line port running in the app's own `.venv` gave the same phonemes as the package on 62 of 63 sentences; the one difference is a single stress mark in French.

**English, three options measured against the package's phonemes** (46 sentences: 6 from the benchmark and 40 hard ones with numbers, dates, names and heteronyms; plus 2000 book sentences not used for tuning, 500 of them for B and C):

| Option | 46 sentences: phonemes / words differing / identical | Book sentences: phonemes / words |
|---|---|---|
| **A** misaki dictionary + CMUdict + the bundled small BART model run in numpy, with a 70-line rule tagger instead of spaCy | 0.34 % / 1.4 % / 39 of 46 | 0.16 % / 0.70 % (1812 of 2000 identical) |
| **B** same, but espeak for words not in the dictionary | 2.28 % / 5.3 % / 31 of 46 | 0.31 % |
| **C** espeak for everything + symbol map | 8.88 % / 34.8 % / 0 of 46 | 7.45 % / 33 to 34 % |

Whisper cannot tell the options apart on the same 46 sentences read by Eleanor. Character errors on the 35 sentences without digits: package 2.1 %, A 2.1 %, B 1.8 %, C 2.2 %. A's transcript equals the package's on 45 of 46 sentences, B's on 39, C's on 35. B and C got some rare names and acronyms right where A and the package did not (Siobhan, Aoife, "TOML", "PostgreSQL"); C got others wrong (Okonkwo, VRAM). Whisper does not judge stress or accent, which is where C differs most.

With spaCy's own tags replayed, the port is identical on all 2046 sentences, so the rule tagger is the only source of difference.

**Decision: option A.** It stays closest to what the voices were trained on. Option B is the fallback if the word model causes trouble: it saves 6.4 MB and about 60 lines. Pronunciation gets slightly worse than the package: about 7 words in 1000, mostly the stress on "that" and a few words spelled alike but said differently (dove, bass, use, invalid). Adding spaCy would remove that and cost about 85 MB of packages. Number words: a 40-line speller in the spike matched `num2words` on 20,000 whole numbers, ordinals and years and on 5,000 decimals, so `num2words` (LGPL) is not needed.

### 2. Stray sound and opening silence

**Cause.** The model gives its start token a long pause (up to 41 frames of 25 ms), and the decoder fills everything after roughly the 9th frame with noise. Loud pause (above -30 dB relative to speech) on 283 of 427 clips over all 113 pairs, mostly it, es, pt, de, ru and fr.

**Cutting the audio at the end of the pause is wrong,** and upstream PR #197 does that (it then adds silence back). With the noise removed, speech can be seen to start *before* that point: audible sound (above -20 dB) more than 10 ms early on 78 of 427 clips, more than 30 ms early on 38, up to 108 ms early. The worst case is the /s/ of "Sei pronto?". A blind cut would clip it.

**Decision: cap the pause inside the model, then trim real silence.**
1. At load, patch the ONNX bytes in memory so that the first duration is at most 10 frames. No `onnx` package: rename one tensor with a same-length name and append a few nodes. Proven in `spike/bytepatch.py` on onnxruntime 1.31; only the first duration changes, the others stay equal.
2. After synthesis, find the first sustained sound above -45 dB (four 5 ms windows) and keep 30 ms before it. Never cut later than the end of the pause.

| Sound before the first word, 6 sentences each | Raw | Capped |
|---|---|---|
| it Giulia (known bad) | 240 to 370 ms in 6 of 6 | 0 in 6 of 6 |
| it Marco (known bad) | 370 to 550 ms in 6 of 6 | 0 in 6 of 6 |
| es Javier (unclear) | 200 to 270 ms in 6 of 6 | 0 in 6 of 6 |
| es Serena (unclear) | 70 and 350 ms in 2 of 6 | 0 in 6 of 6 |
| pt Beatriz (unclear) | 0 in 6 of 6 | 0 in 6 of 6 |
| pt Rafael (unclear) | 30 and 40 ms in 2 of 6 | 0 in 6 of 6 |

"Sound" is level above -35 dB ending at least 120 ms before the first phoneme's slot. The start of speech moves from a median of 310 ms (maximum 550) to 30 ms (maximum 220) over 136 clips in all 15 languages. In 7 of 427 capped clips a faint residue (-27 to -40 dB) stays inside the pause; the trim keeps it rather than risk cutting speech.

Whisper on 136 clips per variant (15 languages, 31 voices):

| | Raw | Cut at the pause's end | Capped and trimmed |
|---|---|---|---|
| Character errors | 2.7 % | 3.1 % | **2.6 %** |
| First word correct | 128 of 136 | 126 of 136 | **129 of 136** |
| Finnish character errors | 0.8 % | 8.5 % | 0.8 % |

One capped clip got its first word wrong where raw had it right (ru Anastasia, "Ты готов?" heard as "Тюк"); the blind cut lost that word altogether. Whisper is weak on such two-word clips, so this one is on the listening list.

The model has a random noise input, so two runs are never sample-identical. Tests must not compare real audio exactly.

### 3. Languages and voices

Offer **15 of 16**: en de es it pt ru fr hi da fi ko nl sv sw tr. All are existing app languages, so there are no new codes. Swahili (`sw`) is read only by Higgs today; its default stays Off. Croatian does not exist in this model.

Japanese is left out: it needs five more packages (fugashi, unidic-lite, pyopenjtalk, jaconv, mojimoji). Supertonic reads Japanese.

| Lang | Own voices (f = female, m = male) |
|---|---|
| en | eleanor f, martha f, serena f, iris f, grace f, edith f, diana f, otis m, vincent m, max m, danny m |
| es | lucia f, carmen f, javier m, diego m, + shared |
| it | giulia f, chiara f, marco m, luca m, + shared |
| pt | beatriz f, camila f, rafael m, thiago m, + shared |
| de | lena f, greta f, jonas m, felix m, + shared |
| ru | anastasia f, natasha f, dmitri m, ivan m, + shared |
| fr | camille f, chloe f, manon f, louis m, antoine m, julien m, mathis m, etienne m |
| hi | priya f, ananya f, arjun m, vikram m |
| da | freja f, mads m, rasmus m |
| fi | aino f, helmi f, eero m, juho m, ville m |
| ko | seoyeon f, minjun m, jihoon m |
| nl | sanne f, fenna f, daan m, bram m, joris m |
| sv | astrid f, elsa f, oskar m |
| sw | zawadi f, neema f, baraka m, juma m |
| tr | elif f, zeynep f |

**Shared** = the nine English names eleanor, martha, serena, iris, grace, edith, diana, otis, vincent. Each language has its own voice data for them. They are offered after the language's own voices. The language of the read picks the data, so `kitten:eleanor` in the German row speaks German.

**Loudness:** voices differ by 23 dB (tr elif -32, de eleanor -9 dBFS of active speech; Kokoro sits at -12 to -22). One voice is steady between sentences (median 0.7 dB). Since the point is mixing voices, apply a fixed gain per pair that brings each to -18 dBFS, and scale a chunk down if its peak would pass 0.99. 29 of 113 pairs go above full scale as delivered, which is why the benchmark saw clipping.

Gains in dB (from two sentences per pair, `spike/level.py`):
- en: eleanor -4, martha -3, serena -6, iris +3, grace -3, edith -3, diana 0, otis -1, vincent -3, max +4, danny -1
- es: lucia +1, carmen +10, javier -5, diego +2, eleanor -9, martha -1, serena -7, iris -5, grace -5, edith 0, diana 0, otis -4, vincent -2
- fr: camille +8, chloe +7, manon +5, louis +4, antoine +2, julien -4, mathis +2, etienne +8
- hi: priya -1, ananya -3, arjun -5, vikram -6
- it: giulia -5, chiara +7, marco +6, luca +8, eleanor -8, martha +1, serena -6, iris -4, grace -4, edith 0, diana +1, otis -4, vincent -2
- pt: beatriz -2, camila -4, rafael +6, thiago -2, eleanor -8, martha +1, serena -7, iris -4, grace -5, edith -1, diana +2, otis -4, vincent -2
- de: lena 0, greta +1, jonas +4, felix +3, eleanor -9, martha +1, serena -7, iris -4, grace -4, edith 0, diana +1, otis -4, vincent -2
- ru: anastasia +12, natasha -4, dmitri 0, ivan +3, eleanor -9, martha +1, serena -7, iris -4, grace -4, edith 0, diana +1, otis -4, vincent -2
- da: freja +7, mads +1, rasmus +2
- fi: aino -1, helmi -3, eero -5, juho -5, ville +3
- ko: seoyeon +13, minjun 0, jihoon 0
- nl: sanne +1, fenna +10, daan +11, bram -5, joris 0
- sv: astrid -3, elsa -2, oskar +4
- sw: zawadi -1, neema -5, baraka -4, juma -7
- tr: elif +14, zeynep -3

### 4. Ids and names

- Id: `kitten:<name>`, lower case, e.g. `kitten:giulia`.
- Engine name in the UI: **Kitten**; in headings "Kitten TTS 2 Mini". Label: `Giulia (Kitten, female)`.
- A voice fits a language when that language's list holds its name.

### 5. Download

**154,303,394 bytes (154.3 MB), 23 files,** into `models/kitten-tts-2-mini`. Nothing is redistributed in the repo or the zips.

Base A: `https://huggingface.co/KittenML/kitten-tts-2-mini/resolve/8e89ae2a718ee4bb893c67d67657e520e6112faf/`
Base B: `https://raw.githubusercontent.com/hexgrad/misaki/fba1236595f2d2bf21d414ba6e57d25256afada3/misaki/data/` (saved under `g2p/`; byte-identical to the files in misaki 0.9.4)

| Path in the model folder | Bytes | SHA-256 |
|---|---|---|
| kitten_tts_2_mini.onnx | 82711386 | fa821c1cdd8f7fbfdbd5d1cae0a767673871d62696b85af7db059a9bd26b42d2 |
| vocab.json | 1324 | b007200ac2a7973ac25c509f8346815076b9d9f33758cb0bfe4de99e2f58f851 |
| config.json | 18475 | fb960637bf495a6cd363044ca4fb5d358cb7eba7fb3eb233c1914455f64e72fa |
| g2p/cmu_misaki_us.json | 3418388 | ae564e1a76df3501058a5ec99d135d016759c9475042fb6c3811374daee1ef04 |
| g2p/g2p_bart_en_us/config.json | 1257 | 8deb3537fb29c63cd9f20d75515ae06e4c92f1b6db0703a2d45bca95b33a53a4 |
| g2p/g2p_bart_en_us/model.safetensors | 3011692 | dc4a02e62d4fcb4bb4097ecf00db89b8e1a12a549a52ab6adfbba220b80a55c5 |
| g2p/us_gold.json (base B, `us_gold.json`) | 3000469 | dc414872a49a28ae6c141463d502fd945f3b2fde040484fdc47d00cc4612686f |
| g2p/us_silver.json (base B, `us_silver.json`) | 3099517 | de8f67be911bb6c659187b4a65fd966b6a30e56350e0f790d763210b053ac475 |
| voices_da.npz | 1567468 | a4d191e87175519bab110aed747ccdb48586455b9c4896aa74c2d269766d8eef |
| voices_de.npz | 6792294 | b33f8c44a7f3968ed53aca31666bed9110d5ab0023a75dc69125f3e3218e9a9d |
| voices_en.npz | 5747328 | 5c18573d075f53f6f218c2056dfc84ad10e976e81e23d55e5a7a6adc6e9135a4 |
| voices_es.npz | 6792300 | 3de943ddab5eeced04a42c732d39152802df01fd94f194181a7bc5bd60d52c3b |
| voices_fi.npz | 2612426 | 7764dec2e1e21cae23d623e9b9ccb5d15122f1fbbc582e40fbd57c53e3ce2c73 |
| voices_fr.npz | 4179894 | df2f679a9b3b73b6b3cf14003a782804db1a22985f68f3912859598249dcd79e |
| voices_hi.npz | 2089954 | ce6d14445f10b16347daa9385f411d87f8cc73d989f5467c0fd975abdf906329 |
| voices_it.npz | 6792298 | 1c9d98962dd50e240450d5316a1ad80f32d67f9b2919c9419422359d1c4333d6 |
| voices_ko.npz | 1567476 | d3d5295000153ad90f7a321769cd4647b8db42612feaf6e3d6e765f1c35b9daf |
| voices_nl.npz | 2612428 | d1862bfe3554d1c47d22dc44ed943335ba695cbbe6d5324a129365fadf22238d |
| voices_pt.npz | 6792306 | 83dc34bca3e2c454548d8d63cda7830aa22748cc1a0643fa5bdac445fe8f4f57 |
| voices_ru.npz | 6792308 | f998f1fce7b19a0714c47b99aaaa06c8ab94be13e1dfb3acf8a6a6c2b97a05f2 |
| voices_sv.npz | 1567468 | 73c6b92a0be1c970bd0334b0099a57354057930c40911d17c6dfc0347c6b1cba |
| voices_sw.npz | 2089952 | 809450b8dc88cae0e042ad935c1e5751b9a2448a2251c51f29285cc6d3f46e09 |
| voices_tr.npz | 1044986 | d2af4c7636381c26ad3252002021cbacef130b401e45ed5d4ee079f901b61920 |

The app checks only sizes today. The patch in decision 2 depends on exact bytes, so this set is also checked by SHA-256 after each file downloads. Presence checks stay size-only, because they run often.

### 6. Licences

| Item | Licence | How it reaches the user |
|---|---|---|
| Kitten weights and voice data | Model card: Apache-2.0. **Not settled** (below) | Downloaded |
| `kittenml` code (front end, engine) | Apache-2.0 | Ported; credit in the module header |
| misaki code and its US dictionaries | Apache-2.0 | Code ported, dictionaries downloaded |
| BART word model (`PeterReid/graphemes_to_phonemes_en_us`) | Apache-2.0 according to the package; the card covers "the bundled G2P files" | Downloaded |
| CMUdict (the `cmu_misaki_us.json` data) | BSD 2-clause (Carnegie Mellon University); keep the notice | Downloaded |
| espeak-ng, phonemizer | GPL-3 | Already shipped with Kokoro; no change |

**Open:** the model card says Apache-2.0 for "the models, voice packs and the bundled G2P files", but the project's GitHub README says the models are licensed separately and that KittenTTS 2 is under the Stellon Labs Community License. Issue #203 asks for written confirmation for exactly this revision and has no reply. The stricter licence allows personal and non-commercial use; commercial use requires registering and is barred above USD 1 million in revenue or funding; distributing a product that uses the model requires a licence copy, a notice and "Powered by KittenML". The app only links to the files, and the README and the Kitten tab say the licence is unconfirmed.

### 7. Start-up, memory, unloading

Torch-free prototype in the app's `.venv` (onnxruntime 1.31, files already in the disk cache; another CPU-heavy job may have been running, so real times may be a little lower):

| Step | Time | Process memory after |
|---|---|---|
| Load the model (with the onnxruntime import) | 3.3 to 3.7 s | 166 MB |
| Warm-up read | 0.3 s | 283 MB |
| espeak, first non-English text | 0.3 s | 297 MB |
| English dictionaries and word model | 0.4 s | about +83 MB |
| After reads of up to 14 s of audio | RTF 0.09 to 0.18 | 706 MB |
| After unloading | | 82 MB |

So about 4.5 s from nothing to the first English read, covered by preloading, and about 0.8 GB while in use. The package needed 6.0 s for its first English call and 1.6 GB. Short sentences take 0.3 s.

- **Preload:** keep today's rule: at start, load one engine per family that an enabled language uses, one after another in the background. Kitten loads only when a language uses it.
- **Unload:** drop Kitten when no language uses a Kitten voice any more, and before its files are deleted, as Higgs does.
- **English data** (dictionaries, word model) loads on the first English read, or in the warm-up when the first voice is read in English. Other languages never load it.

### 8. When Kitten is chosen but not installed

Same chain as Higgs: the language's Supertonic voice `supertonic:F1` if Supertonic is installed and reads the language, else that language's Kokoro voice, else Kokoro English. `Route.missing` is `"kitten"` and the overlay says "Download Kitten in Settings".

## Files and modules to touch

| File | Change |
|---|---|
| `vibetts/config.py` | Ids, voice table, `voice_fits_language`, `kitten_dir` |
| `vibetts/kitten.py` (new) | File table, engine |
| `vibetts/kitten_g2p.py` (new) | English and espeak front ends |
| `vibetts/model_setup.py` | Download, delete, checksum, `--kitten` |
| `vibetts/tts.py` | `voice_supported`, `voice_label` |
| `vibetts/app.py` | Routing, holder, hooks, MCP bridge, CLI text |
| `vibetts/tray.py`, `vibetts/mcp_server.py` | Voice menu; descriptions |
| `vibetts/settings_ui.py` | Kitten tab, Voice tab, About |
| `packaging/VibeTTS.spec` | Hidden imports `vibetts.kitten`, `vibetts.kitten_g2p`. No new data files: espeak data is already collected and the models are downloaded |
| `scripts/build.ps1` | No change expected; its zips must not contain Kitten files |
| `pyproject.toml` | Description only. `requirements*.txt`: no change |
| `README.md`, `config.example.toml` | Docs |
| `tests/test_{config,model_setup,tts,app,settings_ui,mcp_server}.py`, `tests/test_kitten.py` (new) | See Acceptance |

No change expected in `reading.py`, `langdetect.py`, `textprep.py`, `export.py`, `web/app.js`, `extension/`: they take voices and languages from `route_request` and `/api/voices`.

## Tasks for workers

Order: **T1**, then **T2 to T6 in parallel** (no two touch the same file), then **T7**.

### T1. Shared names (sequential, first): `config.py`, `config.example.toml`, `kitten.py` file table, `tests/test_config.py`

In `vibetts/config.py`:
```python
KITTEN_PREFIX = "kitten:"
KITTEN_SHARED = ("eleanor", "martha", "serena", "iris", "grace", "edith", "diana", "otis", "vincent")
KITTEN_VOICES: dict[str, tuple[str, ...]]      # language -> names, own voices first, in the order of decision 3
KITTEN_LANGUAGES = tuple(KITTEN_VOICES)        # 15 codes
KITTEN_MALE: frozenset[str]                    # every male name; the rest are female
def is_kitten_voice(voice: str) -> bool        # "kitten:" + a known name
def kitten_voice_name(voice: str) -> str       # "kitten:giulia" -> "giulia"
def kitten_voice_languages(voice: str) -> tuple[str, ...]   # codes whose list holds the name; () if unknown
def kitten_voice_ids(lang: str | None = None) -> list[str]  # ids of one language, or all 68 without repeats
```
- `voice_fits_language`: for a Kitten id, `lang in kitten_voice_languages(voice)`.
- `SpeechConfig.kitten_dir: str = "models/kitten-tts-2-mini"`. Defaults in `DEFAULT_LANGUAGE_VOICES` do not change.
- `config.example.toml`: `kitten_dir`, one sentence on `kitten:` voices, one commented example (`# it = "kitten:giulia"`). `test_example_matches_defaults` compares this file with the defaults, so it belongs to this task.

Create `vibetts/kitten.py` with `SAMPLE_RATE = 24000`, `REPO`, `REVISION`, `MODEL_FILES: tuple[tuple[str, int], ...]` (path, size), `SHA256: dict[str, str]`, `FILE_URLS: dict[str, str]` (full URL for each path), `DOWNLOAD_BYTES`, `models_present(model_dir) -> bool` (as in `supertonic.py`).

### T2. Engine (parallel): `kitten.py`, `kitten_g2p.py`, `tests/test_kitten.py`

Port from `.claude/temp/kitten-plan/spike/`: `men.py` + `mtoken.py` (dictionary lookup), `tts_norm.py` (English numbers, dates, money), `heur.py` (rule tagger), `bart.py`, `numspell.py` (replaces `num2words`; `mtoken.py` imports `addict`, so replace its `Underscore` with a small class whose missing attributes are None), `mini.py` (espeak part and inference), `bytepatch.py`, the `trim`, `tail` and `fade` functions in `synth.py`, and `cmp.py` (`FB` and `clean` show how the English parts connect). Package originals for reference: `.claude/temp/kitten-bench/venv/kitten/Lib/site-packages/kittenml/kittentts2_tiny/`. Credit kittenml, misaki and CMUdict in the headers.

```python
# kitten_g2p.py
def to_phonemes(text: str, lang: str, model_dir: Path) -> str   # symbols outside the vocabulary already removed
def release() -> None                                           # drop the cached English data
# kitten.py
def patch_model(data: bytes) -> bytes                           # caps the first duration at 10 frames
class KittenEngine:
    def __init__(self, model_dir: Path) -> None
    def voices(self) -> list[str]
    def synth(self, text: str, voice: str, speed: float, lang: str = "en") -> np.ndarray   # 44.1 kHz float32 mono
```
Rules:
- **Import cost:** importing `vibetts.kitten` must not import onnxruntime, phonemizer or `kitten_g2p` (as in `supertonic.py`).
- **Espeak:** hold `kokoro_onnx.tokenizer._espeak_lock` around library setup and every phonemize call, because espeak state is shared with Kokoro. Cache one `EspeakBackend` per language (each copies the DLL to a temp folder). Options: `preserve_punctuation=True, with_stress=True, tie="^", language_switch="remove-flags"`. Voices: fr `fr-fr`, pt `pt-br`, the others equal the language code.
- **Tokens:** `[0] + ids + [10, 0]`. Style row: `pack[min(len(tokens) - 1, len(pack) - 1)]`, shape `[1, 256]`. Inputs `input_ids` int64, `style` float32, `speed` float32 `[1]`, clamped to 0.5..2.0. Outputs: waveform at 24 kHz, durations with 600 samples per frame.
- **Length:** at most 350 phonemes per run. Split longer text at sentence ends, then at spaces, with 0.15 s of silence between the parts. (`textprep` chunks of up to 400 characters rarely reach this.)
- **Patch:** rename the 14-byte `/Clip_output_0` at offset 378974 to `/Clip_output_R`, then append the nodes from `bytepatch.py`. If those bytes are not there, raise `RuntimeError("The Kitten model file is not the expected version: delete it and download it again in Settings > Kitten")`.
- **End:** remove `(last duration - 1) * 600` samples, trim the start as in decision 2, fade 5 ms at both ends, apply the gain of decision 3, limit the peak to 0.99, then `tts.resample(samples, 24000)`.
- **Errors:** `ValueError` for an unknown voice or a language the voice does not read. Empty phonemes return an empty array. One lock per engine around inference.

### T3. Download (parallel): `model_setup.py`, `tests/test_model_setup.py`

- `download(..., sha256: str | None = None)`: hash the `.part` file before the rename. On a mismatch raise `SetupError` and leave no file behind.
- `_download_set(..., urls: dict[str, str] | None = None, sha256: dict[str, str] | None = None)`: `urls[rel]` wins over `base_url + rel`.
- `kitten_files()`, `kitten_missing(dest)`, `download_kitten(dest, progress=None, cancel=None)` (checks free space), `delete_kitten(dest)`, CLI `--kitten` (default folder `models/kitten-tts-2-mini`). Copy the Supertonic and Higgs shape. Other engines behave as before.

### T4. Routing and surfaces (parallel): `app.py`, `tts.py`, `tray.py`, `mcp_server.py` and their tests

- `tts.py`: `voice_supported` accepts Kitten ids; `voice_label` gives `Giulia (Kitten, female)`.
- `app.py` constants: `MISSING_KITTEN = "Kitten is not installed: download it in Settings > Kitten"`, `KITTEN_HINT = "Download Kitten in Settings"`. Functions `_kt()`, `kitten_dir(s)`, `kitten_present(s)`.
- Extend `voice_ready`, `missing_message`, `setup_tab` (`"kitten"`), `fallback_hint`, `note_fallback` (own once-per-session flag), `_on_speak_done` (opens the tab for `MISSING_KITTEN`), and the `say()` error and note texts (they name the engine and the `--kitten` flag).
- `route_for(s, text, lang=None, supertonic_ok=None, higgs_ok=None, kitten_ok=None)` with the chain of decision 8. `profile_routes` passes `kitten_ok`.
- `route_request` with a Kitten voice: an explicit `lang` must fit; without `lang`, a voice with one language uses it; a shared name uses the detected language if it fits. Otherwise `ValueError("Kitten voice '<id>' reads <languages> only")`. The existing messages that suggest "a supertonic: voice" stay.
- `RoutingEngine(kokoro, supertonic, higgs, kitten=None)`; `EngineHolder._ensure_kitten` (key: the folder; warm up with `"Ready."` in the first language of the voice) and `unload_kitten`.
- `_unload_unused_kitten(s)` next to both `_unload_unused_higgs` calls. `_kitten_changed` copies `_supertonic_changed`.
- `_voices()` appends `kitten_voice_ids()` when installed.
- `AgentBridge`: `_check_voice` for Kitten; `list_voices` entries with `engine: "kitten"`, `languages: kitten_voice_languages(id)`, plus `kitten_installed`.
- `SettingsHooks(...)` call: pass `kitten_dir`, `kitten_present`, `kitten_changed`. `TrayHooks.kitten_available`.
- `tray.py` `_language_voice_menu`: keep Kitten ids out of the Kokoro branch. Add them after the Kokoro voices, in the order of `KITTEN_VOICES[lang]`, as `Giulia (Kitten, female)`.
- `mcp_server.py`: instructions, the `voice` and `lang` descriptions and the `list_voices` description mention `kitten:` voices and `kitten_installed`.

### T5. Settings (parallel): `settings_ui.py`, `tests/test_settings_ui.py`

- `TABS` gains `"kitten"` after `"supertonic"`, title "Kitten". `ENGINE_KITTEN = "Kitten"`.
- `SettingsHooks`: `kitten_dir`, `kitten_present`, `kitten_changed`, with defaults like Supertonic's.
- `engine_choices(code)`: Kitten after Kokoro for `KITTEN_LANGUAGES`. `engine_of`: Kitten ids. `_kt_memory` per language; the first pick is `KITTEN_VOICES[code][0]`.
- `_sync_voice_rows` and the Export voice list show the Kitten voices. `_load_voices` keeps Kitten ids out of the Kokoro list.
- Kitten tab: a copy of the Supertonic tab without the steps slider (`_build_kitten`, `_refresh_kitten`, `_set_kt_busy`, `_kt_download`, `_kt_delete`). The note says: 15 languages, 154 MB, a shared English name in another row speaks that row's language, and the licence sentence of decision 6.
- `show(download=True)` on the Kitten tab starts the download. Voice hint: "Download Kitten in the Kitten tab". About text names Kitten.

### T6. Docs and packaging (parallel): `README.md`, `packaging/VibeTTS.spec`, `pyproject.toml`

- README: intro, features ("Four engines"), the engine table (15 languages, 68 voices, 154 MB, about 6 to 11x real time), fallback paragraph, `--kitten`, file tree, licence section with the open question, troubleshooting row. State plainly that no Croatian voice exists in Kitten.
- Spec: the two hidden imports. `pyproject.toml`: description.

### T7. Integration (sequential, last)

Run everything under Verification, fix what fails, then write `changelog.md` in this folder.

## Acceptance criteria and the test that proves each

Follow `test-discipline`: one test per row, no near-duplicates, table-driven where it helps. Fake sessions; no model files and no network in unit tests.

| # | Criterion | Test |
|---|---|---|
| A1 | An old config loads unchanged and no default moves; a Kitten id is kept only in a row its voice can read | Extend the tables in `test_config.py` (`test_old_config_loads_unchanged`, `test_valid_language_voices_are_kept`, `test_invalid_language_voice_falls_back`) |
| A2 | The first duration is capped and the rest untouched | `test_kitten.py`: `patch_model` raises the clear error on foreign bytes. The real cap is checked in V3 |
| A3 | Trimming removes opening silence, never sound | `test_kitten.py`, table: speech starting 110 ms before the pause ends, exactly at its end, and 60 ms after; every sample of the speech survives |
| A4 | English phonemes match the package | `test_kitten.py`, about 8 sentences with phonemes from `out/hard_ref.json`, using a tiny dictionary fixture: one number, one date, one heteronym, one unknown word |
| A5 | `synth` uses the language's voice data, splits at 350 phonemes, returns 44.1 kHz with the gain and peak limit applied | `test_kitten.py`, one fake-session test |
| A6 | Wrong checksum: error and no file left; the two misaki files come from their own URL | `test_model_setup.py`, one test |
| A7 | Routing: installed, missing (three fallbacks), shared name with and without `lang`, a language it cannot read | `test_app.py`, one parametrised test |
| A8 | Kitten is preloaded only when used, and unloaded when the last Kitten row changes | `test_app.py`, one test |
| A9 | `list_voices` and the tray menu show the right voices per language | Extend `test_bridge_list_voices_and_check_voice_with_higgs` and `test_tray_voices_menu_lists_higgs_voices_that_fit` |
| A10 | Settings: the engine choice per language, picking Kitten, and save round trip; download and delete from the tab | Extend `test_engine_choices_per_language`; one new test for the tab |

## Verification

Rules for every check: do not write to the user's `config.toml`, and use a copy of the app folder or a scratch config. **Starting `TTSApp` rewrites the Windows autostart entry to the development build:** any end-to-end script must replace `vibetts.autostart.sync` with a no-op first, and HKCU `Run\VibeTTS` must be the same before and after. Temporary files go to `.claude/temp/`.

- V1. `.venv\Scripts\python.exe -m pytest -q tests`: all green.
- V2. `python -m vibetts.model_setup --kitten --dest .claude/temp/vtf10/models`: 154,303,394 bytes, all checksums pass; a second run downloads nothing.
- V3. In `.venv` with the real files: the 36 clips of decision 2 (`spike/flag.py`, adapted to the app engine) show 0 ms of stray sound; phonemes equal the package on `out/langs_pkg.json` (62 of 63 or better) and `out/hard_ref.json` (39 of 46 or better).
- V4. `python -m vibetts --say ... --voice kitten:<name> --lang <code>` exports one sentence in each of the 15 languages; Whisper transcripts are readable. Also one read with Kokoro and Kitten alternating, to exercise the shared espeak lock.
- V5. App with patched autostart: set Italian to Kitten and English to Kokoro; read one text in each. Check the tray menu, export, book reader and MCP `list_voices`. Set Italian back and check in the log that Kitten is unloaded.
- V6. `scripts\build.ps1`: the exe exports one English and one Italian Kitten sentence; the zips contain no Kitten files.

**Only the user can judge (nobody has listened):**
- whether the start of a read is clean, especially it Giulia, Marco and Luca, es Javier and Serena, and one German and one Russian voice;
- whether the first sound is complete ("Sei pronto?" with Marco and Luca);
- whether loudness matches when a text switches between Kokoro and Kitten, especially the voices raised by 10 dB or more: tr elif, ko seoyeon, ru anastasia (also "Ты готов?"), nl daan and fenna, es carmen (background hiss rises with them);
- whether the shared English names sound acceptable in other languages, and which voices are worth using.

## Risks

| Risk | Handling |
|---|---|
| The model licence is contradictory (decision 6) | Download only, state it in the README and the tab, watch issue #203. Ask KittenML before any commercial use |
| The patch depends on exact bytes | Pinned revision, SHA-256, clear error. A new model version needs a new offset |
| The start-up cap is ours, not upstream's | Upstream has not merged a fix; drop ours if a fixed model appears |
| English differs from the package on about 0.7 % of words | Accepted; the tagger can be refined later |
| espeak is shared with Kokoro | One lock for both; V4 tests it |
| Hugging Face or GitHub removes a pinned file | The download fails with a clear message; installed copies keep working |
| More memory with several engines in use | Kitten is unloaded when unused; numbers in decision 7 |

## Decisions by the user (2026-12-14)

The user approved the plan and left the three choices to the director, who took the recommendation each time: 1 yes, download only, marked licence not confirmed; the repo is public and open source, not commercial, so the README must tell users to check the licence before commercial use. 2 yes, shared English names after the native ones. 3 yes, even out loudness. Also approved: remove en_core_web_sm 3.8.0 from the app's .venv (left there by the benchmark).

Original questions, kept as asked:

1. **Licence.** Go ahead with a download-only engine marked "licence not confirmed"? Recommendation: yes for personal use.
2. **Shared English names.** Show the nine English names in the de, es, it, pt and ru lists, after the native ones? Recommendation: yes, you asked for more options. The other choice is native names only.
3. **Loudness.** Even out voice loudness as in decision 3? Recommendation: yes, otherwise some voices are 23 dB quieter than others.

## Checklist

- [x] T1 shared names: `config.py` (KITTEN_*, helpers, `kitten_dir`), `config.example.toml`, `kitten.py` file table, `tests/test_config.py` (pytest tests/test_config.py and full tests run; see worker report)
- [x] T5 settings: `vibetts/settings_ui.py` (Kitten tab, engine choice, memory, voice lists, hint, About, `show(download=True)`), `tests/test_settings_ui.py` (tabs, engine_choices, Recorder kitten hooks, `test_kitten_voice_pick_and_save_round_trip`, `test_kitten_tab_download_and_delete`; `test_engine_choices_depend_on_language` expectations gained "Kitten"). `.venv/Scripts/python.exe -m pytest -q tests/test_settings_ui.py`: 117 passed.
- [x] T6 docs and packaging: `README.md` (intro, features, requirements, install command, tray text, engine table, fallback, Kitten section, troubleshooting, file tree, licence), `packaging/VibeTTS.spec` (hidden imports `vibetts.kitten`, `vibetts.kitten_g2p`), `pyproject.toml` (description). Verified: pyproject parses, spec parses as Python; no tests apply
- [x] T3 download: `model_setup.py` (`download(sha256=)`, `_download_set(urls=, sha256=)`, `kitten_files/kitten_missing/download_kitten/delete_kitten`, CLI `--kitten`), `tests/test_model_setup.py` (A6 test); `pytest -q tests/test_model_setup.py` 27 passed; no real download run (V2 is the orchestrator's)
- [x] T4 routing and surfaces: `app.py`, `tts.py`, `tray.py`, `mcp_server.py`, `tests/test_app.py`, `tests/test_tts.py`, `tests/test_mcp_server.py`. pytest tests/test_app.py tests/test_tts.py tests/test_mcp_server.py: 211 passed (then +kitten wiring lines, 14 kitten/higgs-wiring tests passed). Deviation: none. Warm-up uses the first language of the voice as the plan says (a shared name warms up in English, which loads the English data).
- [x] T2 engine: `vibetts/kitten.py` (engine, patch, trim, gains), `vibetts/kitten_g2p.py`, `tests/test_kitten.py` (A2 to A5). `pytest -q tests/test_kitten.py`: 6 passed. Real files in `.venv`: phonemes equal the package on 62 of 63 (other languages) and 39 of 46 (English); same output as the spike on 4046 English sentences; first duration = min(10, raw) and the others equal on 106 of 106 runs; stray sound 0 ms on the 36 clips; 226 clips (113 pairs): peak 0.990, level -20.4 to -15.6 dBFS, RTF 0.12 to 0.16 (0.26 on a 1 s sentence). Deviations: the peak limit runs after resampling (soxr can raise a peak); long text is split in the phoneme string, not phonemized again per sentence; text without any letter sound ("...") returns an empty array; misaki's currency branch is left out, because the normaliser has already spelled out amounts.
- [x] T7 integration: orchestrator added `kitten_g2p.release()` to `EngineHolder.unload_kitten` (found by T2), README MCP lines name `kitten:` ids and `kitten_installed`.
- [x] V1 `pytest -q tests`: 777 passed, 1 skipped (baseline before the ticket: 747 passed, 1 skipped). en_core_web_sm 3.8.0 removed from `.venv` first (uv pip uninstall); tests still green.
- [x] V2 `python -m vibetts.model_setup --kitten --dest .claude/temp/vtf10/models`: 23 files, 154,303,394 bytes, all 23 sizes and SHA-256 re-checked independently (0 bad); second run: "0 file(s) to download". Note: `--dest` is the model folder itself.
- [x] V3 (T2, real files, repo .venv): phonemes equal the package on 62 of 63 (`langs_pkg.json`) and 39 of 46 (`hard_ref.json`); 1777 and 1812 of 2000 book sentences identical; first duration is min(10, raw) on 106 of 106 runs, other durations unchanged (raw max 41); stray sound before the first word 0 ms on all 36 clips (it Giulia/Marco, es Javier/Serena, pt Beatriz/Rafael; raw 240-550 ms on it/es); 226 clips over all 113 pairs are 44.1 kHz mono float32, peak <= 0.990, level -20.4 to -15.6 dBFS (median -18.0); RTF 0.12-0.16 median 0.135; load 4.2 s.
- [x] V4 `python -m vibetts --say ... --voice kitten:<name> --lang <code>`: all 15 languages exported (`.claude/temp/vtf10/v4/`, scratch config, own Kitten folder). Whisper large-v3-turbo transcripts equal the text for 10 of 15 (en es it pt de da fi nl sv tr; the three Kokoro/Kitten control clips also match); near misses: fr "pret" heard as "prets", hi "taiyar" as "teyar", ko "junbidwaesseoyo" as "junbidoeseoyo", sw "Uko tayari" as "Ukotayari"; ru "Ty gotov?" heard as "Tyuk gotov" (the known case, on the listening list). Kokoro and Kitten on the shared espeak lock: 6 Kokoro + 6 Kitten reads on two threads at once, 0 errors in 4.3 s; 4 sequential alternations fine.
- [x] V5 app (TTSApp, `autostart.sync` patched, own config, MCP port 7798, reader port 7797, single-instance skipped): Italian = kitten:giulia, English = Kokoro; both preloaded; MCP `list_voices` 68 Kitten voices and `kitten_installed` true; default Italian text exported with kitten:giulia, English with af_heart; kitten:marco/it and kitten:eleanor/de exported; kitten:giulia with lang de refused ("Kitten voice 'kitten:giulia' reads Italian only."); reader `/api/voices` lists 68 Kitten ids; tray Italian menu lists Off, Kokoro, Supertonic, Higgs, then Giulia, Chiara, Marco, Luca, then the shared names (Kitten label format); after `apply_config` with Italian back to default `EngineHolder._kitten` is None. UNTESTED in V5: the Settings window and Export tab by eye, the book reader reading aloud (would play sound), real hotkeys.
- [~] V6: PyInstaller build with the project spec into `.claude/temp/vtf10/dist` (not `scripts/build.ps1`, which would overwrite the user's `dist/` release of Oct 30 and `build/`); exe exported an English (kitten:eleanor, 6.1x real time) and an Italian (kitten:giulia, 5.8x) sentence from `.claude/temp/vtf10/v6/`. The new exe folder holds no Kitten files (no .npz, onnx, safetensors, us_gold); `build.ps1` was NOT run, so the three zips were not rebuilt and checked (the script copies only README, extension and Kokoro model, so they cannot hold Kitten files). UNTESTED: build.ps1 itself.
- [x] Listening clips: 14 wavs plus `index.html` in `.claude/temp/vtf10/listen/` (UNTESTED by ear; nobody has listened).
- [x] Polish round 1 (checker findings): F1+F3 the English data (dictionaries and word model, read eagerly) now belongs to the `KittenEngine` instance (`kitten_g2p.English`, `to_phonemes(..., english=)`), the voice pack is read whole on first use and at the start of `synth`; `release()` and the module cache are gone, `unload_kitten` just drops the engine. Real files: an English export (8100 chars, 529 s audio) and an Italian export (9000 chars, 637 s) both finish after `delete_kitten` + `_kitten_changed` was run 8 s in (before: FileNotFoundError us_gold.json); after unloading during a read nothing reloads and 0 `KittenEngine` objects stay alive after the read stops. F2 README and config comment: shared names exist in en, es, it, pt, de, ru; Croatian "stays with Supertonic or Higgs (Kokoro has none either)"; other README Kitten statements checked against `KITTEN_VOICES`. F4 `EngineHolder.get(..., lang=)` and `_kitten_warmup_language`: requested language, else the row that uses the voice. F5 wrong-model error now starts "Re-download Kitten in Settings > Kitten: ..." (`kitten.REDOWNLOAD_KITTEN`) and `_on_speak_done` opens the Kitten tab for it. F6 tests extended in `test_app.py` (A8 test: German warm-up, unload after `apply_config`; the missing-helpers test: tab opens for both errors, `--say` "Kitten files missing"), `test_kitten.py` (data survives a delete: English phonemes and the voice pack). F7 `DISK_MARGIN = 64`, `kitten status failed` log, duplicate `ja` assertion removed, MCP `list_voices` text names Kitten.
- [x] Polish round 1 verification: `pytest -q tests` 777 passed, 1 skipped; V3 rerun: phonemes 62 of 63 and 39 of 46 (book sets 1777 and 1812 of 2000, as before), stray sound rerun (see changelog).
- [x] Polish round 2: N1 `KittenEngine.prepare(voice, lang)` (voice pack and, for English, dictionaries and word model, read under its own load lock, not the inference lock); `EngineHolder.get` calls it outside the holder lock for every Kitten job, also when the engine is already loaded; `OSError` there becomes `MISSING_KITTEN`. Real files: Kitten loaded and reading Italian, an English export (2700 chars, 176 s audio) waiting behind the read, Kitten deleted: the export finished. With `voices_en.npz` already gone when the job starts: "Kitten is not installed: download it in Settings > Kitten". N2 existing tests extended (no new test functions): `test_kitten.py::test_synth_voice_data_split_rate_gain_and_peak` (English data passed on, word model read up front, a delete after the first read, another voice of the pack), `test_app.py::test_kitten_preloads_only_when_used_and_unloads_with_the_last_row` (prepare also on a loaded engine, files gone gives the message, requested language wins in the warm-up). Mutation check in a scratch copy (`.claude/temp/vtf10/mut`): each of the four breaks, plus "prepare not called" and "raw error instead of the message", fails a test. N3 `_kt()` docstring corrected. Results: `pytest -q tests` 777 passed, 1 skipped; phonemes 62 of 63 and 39 of 46 (books 1777, 1812 of 2000); scratch exe rebuilt in `.claude/temp/vtf10/dist3`, exported English (7.0x real time) and Italian (6.2x) Kitten sentences to `.claude/temp/vtf10/v6b/`, no Kitten data files in the build.
