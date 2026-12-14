# Changelog VTF-10 Kitten TTS 2 Mini

## 2026-12-14 (polish round 2) VTF-10: N1 to N3

- N1: `vibetts/kitten.py` (`KittenEngine.prepare(voice, lang)`, own load lock), `vibetts/app.py` (`EngineHolder.get` prepares every Kitten job outside the holder lock, also on an already loaded engine; missing files give `MISSING_KITTEN`). Real files: an English export waiting behind an Italian read finished after Kitten was deleted (2700 chars, 176 s of audio); with the English voice pack gone before the job starts the message is "Kitten is not installed: download it in Settings > Kitten".
- N2: existing tests extended (`tests/test_kitten.py`, `tests/test_app.py`, no new test functions). In a scratch copy, each break makes a test fail: English data not passed on, word model not read up front, one voice of a pack read, `lang` ignored in `_kitten_warmup_language` (plus: `prepare` not called, raw error instead of the message).
- N3: `_kt()` docstring corrected (`vibetts/app.py`).
- Verification: `pytest -q tests` 777 passed, 1 skipped; phonemes 62 of 63 and 39 of 46 (books 1777 and 1812 of 2000); scratch exe rebuilt into `.claude/temp/vtf10/dist3` with the PyInstaller spec (not `scripts/build.ps1`), exported an English (7.0x real time) and an Italian (6.2x) Kitten sentence, no Kitten data files in it.
- Not run: by ear; `scripts/build.ps1` and the zips.
- Commit status: uncommitted.

## 2026-12-14 (polish round 1) VTF-10: checker findings F1 to F7

- F1 + F3: `vibetts/kitten_g2p.py` (module cache and `release()` removed; public `English` class; `to_phonemes(..., english=)`), `vibetts/kitten.py` (the engine owns its English data, read eagerly with the word model; the voice pack is read whole at the start of `synth`), `vibetts/app.py` (`unload_kitten` only drops the engine). Real files: English export (8100 chars) and Italian export (9000 chars) both finish after the Kitten files were deleted 8 s in; unloading during a read reloads nothing and leaves no engine alive.
- F2: `README.md` (shared names exist in en, es, it, pt, de, ru; Croatian stays with Supertonic or Higgs), comment in `vibetts/config.py`.
- F4: `vibetts/app.py` (`get(..., lang=)`, `_kitten_warmup_language`): a shared name used only for German warms up in German.
- F5: `vibetts/kitten.py` (`REDOWNLOAD_KITTEN`, error starts with it), `vibetts/app.py` (`_on_speak_done` opens the Kitten tab for it).
- F6: tests extended, none added as near-duplicates: `tests/test_app.py` (A8 test: German warm-up and unload after `apply_config`; missing-helpers test: Kitten tab for both errors, `--say` "Kitten files missing"), `tests/test_kitten.py` (data survives a delete; error text).
- F7: `DISK_MARGIN = 64` (`vibetts/model_setup.py`), `kitten status failed` log (`vibetts/settings_ui.py`), duplicate `ja` assertion removed (`tests/test_settings_ui.py`), MCP `list_voices` text names Kitten (`vibetts/mcp_server.py`).
- Verification: `pytest -q tests` 777 passed, 1 skipped. V3 rerun on the downloaded files: phonemes 62 of 63 and 39 of 46 (books 1777 and 1812 of 2000), first duration capped on 106 of 106 runs, stray sound 0 ms on all 36 clips, 226 clips peak at most 0.990, level -20.3 to -15.6 dBFS, RTF median 0.118.
- Not run: anything by ear; the Settings window by eye; `scripts/build.ps1`.
- Older issues not fixed, now in `discoveries.md`: flaky `test_json_content_type_411_413`, engine left loaded when a row is toggled during preload, README `list_voices` row without `higgs_installed`.
- Commit status: uncommitted.

## 2026-12-14 VTF-10: Kitten TTS 2 Mini added as a fourth, optional engine (request REQ-0003)

Repo vibe-tts-flow, branch master (no ticket branch, by the user's rule). Uncommitted.

Files:
- `vibetts/config.py`: `KITTEN_*` tables (15 languages, 113 pairs, 68 names), helpers, `voice_fits_language`, `SpeechConfig.kitten_dir`.
- `vibetts/kitten.py` (new): pinned file table with SHA-256 and URLs, `patch_model` (first duration capped at 10 frames), `KittenEngine` (gain per voice, start trim, fades, 0.99 peak limit, 44.1 kHz output).
- `vibetts/kitten_g2p.py` (new): English front end (misaki dictionary, CMUdict, BART word model in numpy, rule tagger, number speller) and espeak front end for the other 14 languages, under the shared espeak lock.
- `vibetts/model_setup.py`: `download(sha256=)`, `_download_set(urls=, sha256=)`, `kitten_files/missing/download/delete`, `--kitten`.
- `vibetts/app.py`, `tts.py`, `tray.py`, `mcp_server.py`: routing, fallback chain (Supertonic F1, Kokoro, Kokoro English), preload and unload (also releases the English data), labels, tray menu, MCP/bridge voices.
- `vibetts/settings_ui.py`: Kitten tab, engine choice and per-language memory, voice lists, hints, About.
- `README.md`, `config.example.toml`, `packaging/VibeTTS.spec`, `pyproject.toml`: docs (licence unconfirmed, Croatian absent), hidden imports, description.
- Tests: `tests/test_kitten.py` (new), `test_config`, `test_model_setup`, `test_tts`, `test_app`, `test_settings_ui`, `test_mcp_server`.

Deviations from the plan: peak limit applied after resampling; over-long text is split in the phoneme string; text with no letter sounds returns empty audio; misaki currency/link code left out (the text normaliser spells those); numbers too large to name are read digit by digit; the word model loads only for words in no dictionary; `kitten_g2p.release()` is called from `unload_kitten` (added during integration); V6 built with PyInstaller into `.claude/temp/vtf10/dist` instead of `scripts/build.ps1`, to keep the user's `dist/`. `en_core_web_sm` removed from `.venv` as approved.

Verification: see the checklist in `plan.md`. V1 777 passed, 1 skipped. V2 154,303,394 bytes, 23 checksums, second run downloads nothing. V3 phonemes 62/63 and 39/46, stray sound 0 ms on 36 clips. V4 15 languages exported. V5 app run with patched autostart. V6 exe exports English and Italian Kitten sentences.
Not run: `scripts/build.ps1` and the zips; the Settings window and Export tab by eye; real hotkeys and book reading aloud; anything by ear. 14 clips for the user are in `.claude/temp/vtf10/listen/index.html`.

Known limits: English differs from the package on about 0.7 % of words; the model licence is unconfirmed (README and Kitten tab say so).
Commit status: uncommitted.
