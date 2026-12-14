# VTF-10: Kitten TTS 2 Mini against Kokoro-82M, measured

All numbers below are produced by `.claude/temp/kitten-bench/scripts/make_report.py` from `.claude/temp/kitten-bench/results.json`.
I cannot hear audio. Nothing here says how either engine sounds; it states only what was measured. The blind listening page
`.claude/temp/kitten-bench/listen.html` exists so a person can judge that part.

## Short answer (measurements only)

- Throughput on this CPU is similar. Real-time factor over all clips: Kokoro 0.13, Mini int8 0.11, Mini int4 (English) 0.18 (slower than int8).
- Start-up latency is worse for Mini in this release. (1) Synthesising a very short sentence takes 0.33 s for Mini int8 against 0.20 s for Kokoro. (2) Mini's audio starts with about 0.24 s of near-silence (below -60 dBFS) against 0.03 s for Kokoro (Kokoro's app path trims; see Method). Synthesis time plus energy onset for the very short items: Kokoro 0.24 s, Mini int8 0.65 s. (3) The first English sentence in a fresh Mini process costs 5.96 s extra, because the English path imports PyTorch, transformers and spaCy at that moment.
- Mini needs far more RAM and disk: peak working set 1643.2 MB against 995.4 MB; installed with its dependencies about 1492 MB (torch alone 517 MB), against Kokoro's 115 MB of model files.
- Whisper-measured intelligibility (CER) is about equal and close to zero for en/es/fr/it/pt on this small set; Hindi is about 6.6 % for Mini and 6.1 % for Kokoro and is dominated by Whisper's Hindi spelling.
- Start defect reported in issue #196: in the released package, 12 of 52 viewed Mini int8 clips show a stray sound before the text (all 12 Italian clips: Giulia and Marco, six each), 12 are unclear (Spanish Javier and Serena, Portuguese Beatriz and Rafael), and none of the viewed Kokoro or Mini int4 (English) clips does. Where the stray sound is clear, the real first word starts 0.66-1.42 s into the clip (median 0.84 s), later than the energy onset used in the latency figure above. 26 Mini int8 clips were not viewed. I found no spurious leading "e" in Spanish (issue #194): none of the 6 Serena clips or any other clip has an extra leading token in the transcript (Whisper can ignore a very short sound, so this is not proof; Serena s1 and s2 are among the unclear clips).

## Method

**Texts.** Six items per language, written in each language (`scripts/texts.json`): two very short ones (2-4 words; the second is a
question starting with a vowel sound), one first-sentence-length sentence, one normal sentence, one long sentence (35-45 words) and one
with a date, a title abbreviation and numbers. Same texts for both engines.

**Voices.** Kokoro: the app's defaults from `vibetts/config.py` DEFAULT_KOKORO_VOICES (af_heart, ef_dora, ff_siwis, hf_alpha, if_sara, pf_dora; all female).
Mini int8: first female and first male voice of each language by the model card (Eleanor/Otis, Lucia/Javier, Camille/Louis, Priya/Arjun, Giulia/Marco, Beatriz/Rafael)
plus Serena for Spanish (the voice named in issue #194). Mini int4: English only, Eleanor and Otis. 126 clips in total.

**Engines.** Kokoro: `kokoro-onnx` 0.6.1 with `models/kokoro-v1.0.int8.onnx` and `models/voices-v1.0.bin`, called like `KokoroEngine.synth` does
(`create(text, voice, speed=1.0, lang=voice_lang(voice))`, default trim). The app's resampling to 44.1 kHz is not included. Mini: `kittenml` 0.9.9,
`KittenTTS("KittenML/kitten-tts-2-mini")` (int8, default) and `weights="int4"`, `generate(text, voice=..., language=...)` with default speed 1.0. Hugging Face was set to offline after the files were downloaded.

**Timing.** One process per engine, run one after the other (never in parallel), default thread settings: Kokoro's ONNX Runtime session has intra_op_num_threads = 0 (ONNX Runtime default); Mini passes no thread count (`threads=None`, ONNX Runtime default); the machine has 16 cores / 32 logical.
ONNX Runtime 1.31.0 (Kokoro, the app's venv) and 1.32.0 (Mini venv); the versions differ because the two venvs are separate. For every language: one cold call, one warm-up call, then every item three times; the table values are medians of the three. RTF = synthesis time / audio duration; the aggregate is total median time over total audio.
"Very short" = median over the two 2-4 word items, "first sentence" = the 8-word item, "long" = the 40-word item. Peak RAM = Windows peak working set of the process (GetProcessMemoryInfo) at the end of the run. Model load and cold start were measured again in 5 fresh processes per engine (`scripts/cold.py`).

**Leading non-speech.** Per clip, 10 ms frame levels in dBFS. (a) first sample with |x| >= 0.001 (-60 dBFS) = end of near-silence; (b) energy onset = first run of 5 frames (50 ms) above [95th-percentile frame level - 25 dB]; (c) first harmonic frame = first 3 consecutive 32 ms frames whose normalised autocorrelation has a peak above 0.7 at a lag for 70-400 Hz after the first zero crossing and a level above [speech level - 35 dB]; the gap between (b) and (c) is a screen for "energy that is not harmonic speech". Whisper word timestamps were tried and rejected: they snap to 0.0 s for most clips. Screen 1 is crude and misses voiced stray sounds. Screen 2 (independent of harmonicity, `scripts/island.py`): 10 ms frames, active = level above [95th-percentile level - 35 dB], active runs less than 100 ms apart merged, island = first merged segment of at least 50 ms; flagged if the island ends before 1.0 s, lasts at most 0.8 s, and the next segment starts at least 0.10 s later and before 1.5 s. A pause after a real short first word, or a stop closure, looks the same, so every flagged clip, every Mini s1, s2 and s6 clip (also Kokoro's s1, s2, s6) and the clips flagged by screen 1 were viewed as spectrograms (79 clips, `figs/review/sheet00-06.png`, island edges drawn as dashed lines) and compared with the first word of the sentence and with Kokoro's clip of the same text. Each viewed clip is classified: stray sound before the text / normal speech start / unclear (verdicts in `scripts/verdicts.json`, merged into `results.json` as `island_verdict`). The Italian Giulia clips were classified stray because the same island of about 0.3 s plus a near-silent gap precedes six different first words; the first word of Kokoro's clip of the same text does not show that split. Earlier figures `figs/spec1.png`, `figs/spec2.png`, `figs/sheet_it_es.png`, `figs/sheet_other.png` were drawn while developing screen 1. Spectrograms show energy and harmonic stripes; they do not say whether something would be heard as noise.

**Intelligibility.** All clips transcribed by the same model: large-v3-turbo (deepdml/faster-whisper-large-v3-turbo-ct2), faster-whisper 1.2.1, CTranslate2 4.9.3, CPU, int8, beam 5, language forced per clip, no VAD, temperature 0.
Reference = the input text. Both sides: NFKC, case-folded, punctuation removed, "p.m." to "pm", title abbreviations expanded (Dr to doctor etc.), digit groups spelled out with num2words (English, Spanish, French, Italian, Portuguese; Hindi digits are left as digits on both sides because num2words failed for them), French "15h" expanded to "15 heures", Hindi nukta removed. CER = Levenshtein distance over characters, micro-averaged over the clips (sum of edits / sum of reference characters).
CER measures how well Whisper recovered the text. It is not a naturalness or quality score. The numbers item has legitimate alternatives (e.g. "2025" read as "twenty twenty-five"), so a column without it is given too.

**Blind test.** `listen.html`: 36 pairs (every item, per language, Kokoro default voice against the first Mini int8 voice, which is female), sides shuffled with a fixed seed, both clips scaled to -23 LUFS integrated (pyloudnorm; both get the same extra attenuation if one would exceed 0.95 peak), nothing trimmed. Buttons "A better / B better / same"; the reveal button shows the engine behind each side and a tally. The male Mini voices are not in the page (no male Kokoro default to pair with).

## Hardware and versions

AMD Ryzen AI MAX+ 395 w/ Radeon 8060S, 16 cores / 32 logical, 63.6 GB RAM, Windows 11 Pro 10.0.26300, CPU only (no GPU provider used). Python 3.13.12.
Kokoro: kokoro-onnx 0.6.1, onnxruntime 1.31.0 (the repo's `.venv`, read-only). Mini: kittenml 0.9.9, onnxruntime 1.32.0, torch 2.15.0+cpu, transformers 5.27.1, spacy 3.8.21 with en_core_web_sm 3.8.0 (full dependency list: `uv pip install kittenml` in `.claude/temp/kitten-bench/venv/kitten`).
Mini repo revision 8e89ae2a718ee4bb893c67d67657e520e6112faf. Whisper venv: faster-whisper 1.2.1, ctranslate2 4.9.3.

## Results

### Speed (median of 3 repeats, warm, seconds)

| Language | Kokoro RTF | Mini int8 RTF | Kokoro very short (s) | Mini int8 very short (s) | Kokoro first sentence (s) | Mini int8 first sentence (s) | Kokoro long (s) | Mini int8 long (s) |
|---|---|---|---|---|---|---|---|---|
| English | 0.13 | 0.11 | 0.23 | 0.30 | 0.39 | 0.44 | 1.43 | 1.16 |
| Spanish | 0.12 | 0.11 | 0.17 | 0.32 | 0.36 | 0.44 | 1.43 | 1.07 |
| French | 0.13 | 0.12 | 0.19 | 0.36 | 0.38 | 0.48 | 1.42 | 1.19 |
| Hindi | 0.13 | 0.11 | 0.26 | 0.36 | 0.50 | 0.46 | 1.79 | 1.48 |
| Italian | 0.13 | 0.11 | 0.21 | 0.34 | 0.43 | 0.49 | 1.62 | 1.32 |
| Portuguese | 0.12 | 0.11 | 0.20 | 0.32 | 0.33 | 0.45 | 1.43 | 1.21 |
| All six | 0.13 | 0.11 | 0.20 | 0.33 | 0.38 | 0.45 | 1.43 | 1.19 |

Reading the table: lower is better everywhere; RTF below 1 is faster than real time. "Very short" is what the user waits for before the first sentence is ready (synthesis only; leading silence is separate, below).

English with int4 (the same two voices as int8, six items each):

| Engine (English only) | RTF | very short (s) | first sentence (s) | long (s) | peak RAM (MB) |
|---|---|---|---|---|---|
| Kokoro int8 | 0.13 | 0.23 | 0.39 | 1.43 | 995.4 (whole run, all languages) |
| Mini int8 | 0.11 | 0.30 | 0.44 | 1.16 | 1643.2 (whole run, all languages) |
| Mini int4 | 0.18 | 0.61 | 0.75 | 1.49 | 1126.3 (English only run) |

### Load and cold start

| Step (median of 5 fresh processes) | Kokoro int8 | Mini int8 |
|---|---|---|
| import of the package | 0.33 s | 0.37 s |
| construct the model object | 0.76 s | 0.08 s |
| first synthesis of a short English sentence in the process | 0.33 s | 5.96 s |
| first synthesis of a short Spanish sentence in the process | 0.27 s | 0.52 s |
| first synthesis of a short French sentence in the process | 0.29 s | 0.45 s |
| first synthesis of a short Hindi sentence in the process | 0.35 s | 0.49 s |
| first synthesis of a short Italian sentence in the process | 0.30 s | 0.47 s |
| first synthesis of a short Portuguese sentence in the process | 0.32 s | 0.48 s |
| process start to first English audio (import + construct + first English call) | 1.44 s | 6.41 s |

- Mini's constructor only reads the config; the ONNX session and the G2P are created on the first call. The 5.96 s English first call is the import of PyTorch, transformers and spaCy (`scripts/prof_en.py`: torch and transformers imports dominate the profile). In a fresh process, `torch`, `transformers` and `spacy` were not in `sys.modules` after the first call in es, fr, hi, it and pt (`results/torch_check.json`: {"torch": false, "transformers": false, "spacy": false}), and were all present after the first English call ({"torch": true, "transformers": true, "spacy": true}). So the English path of the ONNX backend needs PyTorch installed.
- Peak working set of one Mini process: after load 53 MB, after all non-English items 1078 MB, after English as well 1529 MB (`results/ram_split_mini.json`). The full benchmark runs: Kokoro 995.4 MB, Mini int8 1643.2 MB, Mini int4 (English only) 1126.3 MB. Kokoro after load: 186.7 MB.
- Time until audio is audible for the very short items (synthesis median + energy onset): Kokoro 0.24 s, Mini int8 0.65 s, Mini int4 0.94 s. For the 8-word first-sentence item: Kokoro 0.42 s, Mini int8 0.77 s.

### Leading non-speech (start defects)

| Language | Kokoro first sample above -60 dBFS (s, median / max) | Mini int8 first sample above -60 dBFS (s, median / max) | Kokoro energy onset (s, median) | Mini int8 energy onset (s, median / max) |
|---|---|---|---|---|
| English | 0.03 / 0.04 | 0.29 / 0.39 | 0.04 | 0.39 / 0.55 |
| Spanish | 0.04 / 0.04 | 0.23 / 0.24 | 0.03 | 0.24 / 0.33 |
| French | 0.04 / 0.15 | 0.32 / 0.34 | 0.04 | 0.32 / 0.33 |
| Hindi | 0.03 / 0.04 | 0.30 / 0.32 | 0.04 | 0.32 / 0.37 |
| Italian | 0.02 / 0.03 | 0.22 / 0.23 | 0.05 | 0.23 / 0.30 |
| Portuguese | 0.04 / 0.04 | 0.24 / 0.29 | 0.03 | 0.35 / 0.38 |
| All | 0.03 / 0.15 | 0.24 / 0.39 | 0.04 | 0.32 / 0.55 |

- Near-silence at the start: in every Mini clip the first 0.24 s (median; max 0.39 s) stays below -60 dBFS. The peak amplitude in the first 0.2 s of any Mini int8 or int4 clip is at most 0.000031 (full scale 1.0), i.e. digital silence of one 16-bit step; Kokoro (app path, trimmed) reaches 1.00 in its first 0.2 s in at least one clip (it starts speaking at about 0.03 s). This comes from the package keeping the model's start pause on the first chunk of each text (`keep_start=True` in `kittentts2_tiny/model.py`). It is silence, not noise, and an app can cut it. Mini int4, English: first sample above -60 dBFS median 0.30 s, energy onset median 0.39 s.
- Stray sounds before the text (issue #196): counts per engine, voice and language below. Screen 1 (energy that is not harmonic) flagged 21 of 90 Mini clips and 0 Kokoro clips; screen 2 (island, gap, main speech) flagged 25 clips in total (6 Kokoro, 17 Mini int8, 2 Mini int4). The first screen alone had classed the Giulia clips as false positives; that was wrong, because it only looks for non-harmonic energy and the Giulia island has harmonic structure.

| Engine | clips | viewed | stray | normal | unclear | not viewed |
|---|---|---|---|---|---|---|
| kokoro | 36 | 21 | 0 | 21 | 0 | 15 |
| mini-int8 | 78 | 52 | 12 | 28 | 12 | 26 |
| mini-int4 | 12 | 6 | 0 | 6 | 0 | 6 |

| Engine / language / voice | clips | screen 1 flagged (harmonic gap) | screen 2 flagged (island + gap) | spectrograms viewed | stray sound before the text | normal speech start | unclear | not viewed (flagged by neither screen, not s1/s2/s6) |
|---|---|---|---|---|---|---|---|---|
| kokoro / en / af_heart | 6 | 0 | 2 | 3 | 0 | 3 | 0 | 3 |
| kokoro / es / ef_dora | 6 | 0 | 2 | 4 | 0 | 4 | 0 | 2 |
| kokoro / fr / ff_siwis | 6 | 0 | 1 | 4 | 0 | 4 | 0 | 2 |
| kokoro / hi / hf_alpha | 6 | 0 | 0 | 3 | 0 | 3 | 0 | 3 |
| kokoro / it / if_sara | 6 | 0 | 0 | 3 | 0 | 3 | 0 | 3 |
| kokoro / pt / pf_dora | 6 | 0 | 1 | 4 | 0 | 4 | 0 | 2 |
| mini-int8 / en / Eleanor | 6 | 0 | 1 | 3 | 0 | 3 | 0 | 3 |
| mini-int8 / en / Otis | 6 | 2 | 1 | 5 | 0 | 5 | 0 | 1 |
| mini-int8 / es / Lucia | 6 | 0 | 0 | 3 | 0 | 3 | 0 | 3 |
| mini-int8 / es / Javier | 6 | 6 | 1 | 6 | 0 | 2 | 4 | 0 |
| mini-int8 / es / Serena | 6 | 0 | 3 | 4 | 0 | 2 | 2 | 2 |
| mini-int8 / fr / Camille | 6 | 0 | 0 | 3 | 0 | 3 | 0 | 3 |
| mini-int8 / fr / Louis | 6 | 2 | 1 | 4 | 0 | 4 | 0 | 2 |
| mini-int8 / hi / Priya | 6 | 1 | 0 | 3 | 0 | 3 | 0 | 3 |
| mini-int8 / hi / Arjun | 6 | 0 | 2 | 3 | 0 | 3 | 0 | 3 |
| mini-int8 / it / Giulia | 6 | 3 | 6 | 6 | 6 | 0 | 0 | 0 |
| mini-int8 / it / Marco | 6 | 6 | 2 | 6 | 6 | 0 | 0 | 0 |
| mini-int8 / pt / Beatriz | 6 | 0 | 0 | 3 | 0 | 0 | 3 | 3 |
| mini-int8 / pt / Rafael | 6 | 1 | 0 | 3 | 0 | 0 | 3 | 3 |
| mini-int4 / en / Eleanor | 6 | 0 | 1 | 3 | 0 | 3 | 0 | 3 |
| mini-int4 / en / Otis | 6 | 0 | 1 | 3 | 0 | 3 | 0 | 3 |

Stray clips (stray duration and time from clip start to the real first word, where it is clear):

| Clip | stray sound starts (s) | stray sound ends / real speech begins (s) | stray duration (s) | clip start to real first word (s) | how measured |
|---|---|---|---|---|---|
| Giulia s1_very_short | 0.23 | 0.70 | 0.30 (island), then 0.17 gap | 0.70 | screen 2 island and next segment |
| Giulia s2_very_short_q | 0.23 | 0.68 | 0.31 (island), then 0.14 gap | 0.68 | screen 2 island and next segment |
| Giulia s3_normal | 0.23 | 0.73 | 0.30 (island), then 0.20 gap | 0.73 | screen 2 island and next segment |
| Giulia s4_long | 0.23 | 0.80 | 0.37 (island), then 0.20 gap | 0.80 | screen 2 island and next segment |
| Giulia s5_numbers | 0.23 | 0.73 | 0.30 (island), then 0.20 gap | 0.73 | screen 2 island and next segment |
| Giulia s6_first_sentence | 0.23 | 0.66 | 0.29 (island), then 0.14 gap | 0.66 | screen 2 island and next segment |
| Marco s1_very_short | 0.23 | 0.99 | 0.76 | 0.99 | screen 1 first harmonic frame (checked by eye on s1, s2, s6: about 0.9-0.97 s) |
| Marco s2_very_short_q | 0.23 | 0.98 | 0.75 | 0.98 | screen 1 first harmonic frame (checked by eye on s1, s2, s6: about 0.9-0.97 s) |
| Marco s3_normal | 0.23 | 1.03 | 0.80 | 1.03 | screen 1 first harmonic frame (checked by eye on s1, s2, s6: about 0.9-0.97 s) |
| Marco s4_long | 0.23 | 0.88 | 0.65 | 0.88 | screen 1 first harmonic frame (checked by eye on s1, s2, s6: about 0.9-0.97 s) |
| Marco s5_numbers | 0.23 | 1.42 | 1.19 | 1.42 | screen 1 first harmonic frame (checked by eye on s1, s2, s6: about 0.9-0.97 s) |
| Marco s6_first_sentence | 0.23 | 1.04 | 0.81 | 1.04 | screen 1 first harmonic frame (checked by eye on s1, s2, s6: about 0.9-0.97 s) |

Marco (it): broadband non-harmonic energy until harmonic speech starts, lead-region RMS 14-18 dB under the speech level in the three clips where I measured it (`results.json` `visual_checks`). Giulia (it): an island of about 0.3 s at a level below the following speech, a near-silent gap of roughly 0.1-0.2 s, then the sentence. Unclear clips (12): Javier s1_very_short; Javier s3_normal; Javier s4_long; Javier s5_numbers; Serena s1_very_short; Serena s2_very_short_q; Beatriz s1_very_short; Beatriz s2_very_short_q; Beatriz s6_first_sentence; Rafael s1_very_short; Rafael s2_very_short_q; Rafael s6_first_sentence; these show faint or short pre-speech energy that could be a first syllable or a stray sound. Whisper's first-word times were not used. Clips not viewed are not verified either way; Kokoro's 21 viewed clips all look like normal speech starts (its flagged cases are word gaps).

- Spanish leading "e" (issue #194): in all 18 Mini Spanish clips (Lucia, Javier, Serena; six items each) Whisper's transcript has no extra leading token (0 clips flagged by the check "first hyp token differs from the reference and is followed by the reference's first token"). Serena's transcripts: 'Buenos días a todos.'; '¿Estás listo?'; 'Esta mañana he escuchado una noticia muy interesante.'. A short vowel before the real speech could be ignored by Whisper, so absence here does not prove it is absent. Serena's spectrograms (`figs/sheet_it_es.png`) show energy from about 0.23 s with harmonic stripes, nothing separate in front. I did not install the open PR #197 and did not test its fix.

### Output level observations (not asked for, measured on the way)

Peak sample values of the saved 24 kHz clips (16-bit files written from the engines' float output, before any loudness matching). A sample at full scale means the engine's output reached or passed the limit; whether that is audible as distortion is not something I can say.

| Engine / language / voice | clips | highest peak | clips with samples at >= 0.999 | such samples |
|---|---|---|---|---|
| kokoro / en / af_heart | 6 | 0.679 | 0 | 0 |
| kokoro / es / ef_dora | 6 | 0.887 | 0 | 0 |
| kokoro / fr / ff_siwis | 6 | 0.863 | 0 | 0 |
| kokoro / hi / hf_alpha | 6 | 1.000 | 3 | 24 |
| kokoro / it / if_sara | 6 | 1.000 | 6 | 72 |
| kokoro / pt / pf_dora | 6 | 0.677 | 0 | 0 |
| mini-int8 / en / Eleanor | 6 | 0.887 | 0 | 0 |
| mini-int8 / en / Otis | 6 | 0.849 | 0 | 0 |
| mini-int8 / es / Lucia | 6 | 0.934 | 0 | 0 |
| mini-int8 / es / Javier | 6 | 1.000 | 6 | 665 |
| mini-int8 / es / Serena | 6 | 1.000 | 6 | 220 |
| mini-int8 / fr / Camille | 6 | 0.425 | 0 | 0 |
| mini-int8 / fr / Louis | 6 | 0.722 | 0 | 0 |
| mini-int8 / hi / Priya | 6 | 0.999 | 0 | 0 |
| mini-int8 / hi / Arjun | 6 | 1.000 | 1 | 15 |
| mini-int8 / it / Giulia | 6 | 1.000 | 4 | 293 |
| mini-int8 / it / Marco | 6 | 0.366 | 0 | 0 |
| mini-int8 / pt / Beatriz | 6 | 0.949 | 0 | 0 |
| mini-int8 / pt / Rafael | 6 | 0.395 | 0 | 0 |

### Intelligibility (CER %, Whisper large-v3-turbo)

| Language | Kokoro (voice) | Mini int8 (all voices) | Kokoro excl. numbers item | Mini int8 excl. numbers item |
|---|---|---|---|---|
| English | 0.2 | 0.2 | 0.3 | 0.3 |
| Spanish | 0.0 | 0.0 | 0.0 | 0.0 |
| French | 0.0 | 0.3 | 0.0 | 0.4 |
| Hindi | 6.1 | 6.6 | 5.5 | 5.8 |
| Italian | 0.7 | 0.7 | 0.0 | 0.0 |
| Portuguese | 1.0 | 0.0 | 1.4 | 0.0 |
| All six | 1.2 | 1.0 | 1.1 | 0.9 |

Per voice:

| Engine / voice | CER % (all six items) | CER % (without numbers item) | clips |
|---|---|---|---|
| kokoro en af_heart | 0.2 | 0.3 | 6 |
| kokoro es ef_dora | 0.0 | 0.0 | 6 |
| kokoro fr ff_siwis | 0.0 | 0.0 | 6 |
| kokoro hi hf_alpha | 6.1 | 5.5 | 6 |
| kokoro it if_sara | 0.7 | 0.0 | 6 |
| kokoro pt pf_dora | 1.0 | 1.4 | 6 |
| mini-int8 en Eleanor | 0.2 | 0.3 | 6 |
| mini-int8 en Otis | 0.2 | 0.3 | 6 |
| mini-int8 es Javier | 0.0 | 0.0 | 6 |
| mini-int8 es Lucia | 0.0 | 0.0 | 6 |
| mini-int8 es Serena | 0.0 | 0.0 | 6 |
| mini-int8 fr Camille | 0.6 | 0.8 | 6 |
| mini-int8 fr Louis | 0.0 | 0.0 | 6 |
| mini-int8 hi Arjun | 7.0 | 6.4 | 6 |
| mini-int8 hi Priya | 6.1 | 5.2 | 6 |
| mini-int8 it Giulia | 0.7 | 0.0 | 6 |
| mini-int8 it Marco | 0.7 | 0.0 | 6 |
| mini-int8 pt Beatriz | 0.0 | 0.0 | 6 |
| mini-int8 pt Rafael | 0.0 | 0.0 | 6 |
| mini-int4 en Eleanor | 0.2 | 0.3 | 6 |
| mini-int4 en Otis | 0.2 | 0.3 | 6 |

Mini int4, English: CER 0.2 % (same as int8 on the same texts).

Worst 16 transcripts of all clips (Hindi dominates; the others are small spelling differences):

| CER % | Engine / voice / item | Reference (normalised) | Whisper (normalised) | Verdict |
|---|---|---|---|---|
| 11.8 | kokoro hf_alpha s2_very_short_q | क्या आप तैयार हैं | क्या आप तेयार है | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |
| 9.5 | mini-int8 Priya s5_numbers | डॉक्टर शर्मा 14 मार्च 2025 को 25 मेहमानों के साथ आएँगे और बैठक दोपहर 3 बजे शुरू होगी | डौशर्मा 14 मार्च 2025 को 25 महमानों के साथ आएंगे और बैठक दोपहर 3 बजे शुरू होगी | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |
| 9.5 | mini-int8 Arjun s5_numbers | डॉक्टर शर्मा 14 मार्च 2025 को 25 मेहमानों के साथ आएँगे और बैठक दोपहर 3 बजे शुरू होगी | दो शर्मा 14 मार्च 2025 को 25 महमानों के साथ आएंगे और बैठक दोपहर 3 बजे शुरू होगी | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |
| 9.2 | kokoro hf_alpha s3_normal | पुस्तकालय नौ बजे खुलता है लेकिन पढने का कमरा दोपहर तक बंद रहता है | पुस्तकाले नो बजी खुलता है लीकिन पढनी का कमरा दूपहर तक बंद रहता है | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |
| 8.3 | kokoro hf_alpha s5_numbers | डॉक्टर शर्मा 14 मार्च 2025 को 25 मेहमानों के साथ आएँगे और बैठक दोपहर 3 बजे शुरू होगी | डौ शर्मा 14 मार्च 2025 को 25 मेहमानों के साथ आएंगे और बैठक दोपर 3 बजे शुरू होगी | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |
| 7.1 | mini-int8 Camille s2_very_short_q | êtes vous prêt | êtes vous prêts | see note |
| 6.8 | mini-int8 Arjun s4_long | जब तूफान आखिरकार थम गया तो गाँव के लोग बंदरगाह तक गए क्षतिग्रस्त नावों को एक एक करके गिना और तय किया कि अगर सब मदद करें तो मछली पकडने का बेडा महीने के अंत से पहले फिर से समुद्र में उतर सकता है | जब दूफान आहिरकार थम गया तो गान के लोग बंदरगा तक गए शतिग्रस्त नावों को एक एक करके गिना और तै किया कि अगर सब मदद करे तो मचली पकरने का बेरा महीने के अंत से पहले फिर से समुद्र में उतर सकता है | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |
| 6.2 | kokoro hf_alpha s1_very_short | सुप्रभात दोस्तों | सुप्रभाद दोस्तों | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |
| 6.2 | mini-int8 Priya s1_very_short | सुप्रभात दोस्तों | सुप्रभाद दोस्तों | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |
| 6.2 | mini-int8 Priya s4_long | जब तूफान आखिरकार थम गया तो गाँव के लोग बंदरगाह तक गए क्षतिग्रस्त नावों को एक एक करके गिना और तय किया कि अगर सब मदद करें तो मछली पकडने का बेडा महीने के अंत से पहले फिर से समुद्र में उतर सकता है | जब तूफान आखिरकार थम गया तो गान के लोग बंदरगाह तक गये शतिग्रस्त नावों को एक एक करके गिना और तै किया कि अगर सब मदद करे तो मचली पकरने का बेरा महीने के अंत से पहले फिर से समुद्र में उतर सकता है | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |
| 6.2 | mini-int8 Arjun s1_very_short | सुप्रभात दोस्तों | सुप्रभाथ दोस्तों | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |
| 6.2 | mini-int8 Arjun s3_normal | पुस्तकालय नौ बजे खुलता है लेकिन पढने का कमरा दोपहर तक बंद रहता है | पुस्तकाले 9 बजे खुलता है लेकिन पडने का कमरा दोपहर तक बंद रहता है | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |
| 5.9 | mini-int8 Priya s2_very_short_q | क्या आप तैयार हैं | क्या आप तेयार हैं | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |
| 5.9 | mini-int8 Arjun s2_very_short_q | क्या आप तैयार हैं | क्या आप तेयार हैं | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |
| 5.3 | mini-int8 Arjun s6_first_sentence | आज सुबह मैंने एक बहुत दिलचस्प खबर सुनी | आज सुबा मैंने एक बहुत दिलिचस्प खबर सुनी | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |
| 4.6 | mini-int8 Priya s3_normal | पुस्तकालय नौ बजे खुलता है लेकिन पढने का कमरा दोपहर तक बंद रहता है | पुस्तकाले 9 बजे खुलता है लेकिन पढने का कमरा दोपहर तक बंद रहता है | Hindi: whisper spelling variants (vowel signs, nasal marks) vs real mispronunciation cannot be separated without a Hindi listener |

Worst non-Hindi transcripts, so real errors can be told from Whisper's:

| CER % | Engine / voice / item | Reference | Whisper |
|---|---|---|---|
| 7.1 | mini-int8 Camille s2_very_short_q | êtes vous prêt | êtes vous prêts |
| 3.2 | kokoro if_sara s5_numbers | il dottore rossi arriverà il quattordici marzo duemilaventicinque con venticinque invitati e la riunione inizia alle quindici | il dot rossi arriverà il quattordici marzo duemilaventicinque con venticinque invitati e la riunione inizia alle quindici |
| 3.2 | mini-int8 Giulia s5_numbers | il dottore rossi arriverà il quattordici marzo duemilaventicinque con venticinque invitati e la riunione inizia alle quindici | il dot rossi arriverà il quattordici marzo duemilaventicinque con venticinque invitati e la riunione inizia alle quindici |
| 3.2 | mini-int8 Marco s5_numbers | il dottore rossi arriverà il quattordici marzo duemilaventicinque con venticinque invitati e la riunione inizia alle quindici | il dot rossi arriverà il quattordici marzo duemilaventicinque con venticinque invitati e la riunione inizia alle quindici |
| 2.4 | kokoro pf_dora s4_long | quando a tempestade finalmente passou os moradores desceram até o porto contaram um por um os barcos danificados e concordaram que se todos ajudassem a frota pesqueira poderia voltar a navegar antes do fim do mês | quando a tempestade finalmente passou os moradores desceram até o porto contaram o por uns barcos danificados e concordaram que se todos ajudassem a frota pesqueira poderia voltar a navegar antes do fim do mês |
| 0.9 | mini-int8 Camille s4_long | quand la tempête s est enfin calmée les villageois sont descendus au port ont compté un par un les bateaux endommagés et ont convenu que si tout le monde aidait la flottille de pêche pourrait reprendre la mer avant la fin du mois | quand la tempête s est enfin calmée les villageois sont descendus au port ont compté un par un les bateaux endommagés et ont convenu que si tout le monde aidait la flottie de pêche pourrait reprendre la mer avant la fin du mois |

Notes on the worst non-Hindi lines: single-letter differences of the kind shown ("prêt" against "prêts", "9h"-style spellings, a dropped comma-like variant) are Whisper's choices on a correctly spoken sentence as far as can be told from text; I cannot tell from text alone whether the engine pronounced them differently. The set is small (6 items per voice), so CER values near zero do not separate the engines; they show only that neither produced text Whisper failed to recover.
For Hindi, differences such as "तैयार" against "तेयार", "आख़िरकार" against "आहिरकार" or "बंदरगाह" against "बंदरगा" are partly Whisper's Hindi spelling and partly possible real mispronunciation (Kokoro's Hindi shows the same kind). I did not find a way to separate those without a Hindi speaker.

## Failures, workarounds and Windows install problems

- `pip install kittenml` pulls torch, torchaudio, transformers, diffusers, librosa, s3tokenizer, resemble-perth, hydra-core and others (119 packages in the environment in total) although the ONNX path is meant to be "no PyTorch needed" (model card). With uv on Windows the PyPI wheel of torch is the CPU build (2.15.0+cpu). Install time 28 s with a warm uv cache.
- First English call failed: `OSError: [E050] Can't find model 'en_core_web_sm'`. misaki tries `spacy.cli.download`, which needs pip inside the environment; a `uv venv` has none. Workaround: `uv pip install` the wheel from the spacy-models GitHub release (en_core_web_sm 3.8.0). In a frozen app (PyInstaller) this download-at-first-use would also fail, so the spaCy model would have to be bundled.
- Hugging Face cache warns that symlinks are unavailable on this Windows setup (no Developer Mode); it falls back to copies. Harmless, but the model files then use real disk space.
- The first Mini int4 run failed with `LocalEntryNotFoundError` because I had set Hugging Face to offline before the int4 file was ever downloaded; downloading it once and re-running fixed it (my mistake, not the package's; the `weights="int4"` file is fetched on first use).
- faster-whisper 1.2.1 with PyAV 19.1.0 failed on every file (`TypeError: open() got an unexpected keyword argument 'metadata_errors'`). Workaround: decode the wav with soundfile, resample to 16 kHz with scipy and pass the array.
- Writing Hindi transcripts to a Windows console raised `UnicodeEncodeError` (cp1252); fixed with `python -X utf8`.
- num2words raises NotImplementedError for Hindi (lang="hi"), so Hindi digits are left unexpanded on both sides.
- No language failed to synthesise. Nothing was skipped except the items listed under "Not tested".

## Installed size of Mini with its dependencies

- Python environment after `uv pip install kittenml soundfile psutil` plus the spaCy model: 1330 MB (torch 517, llvmlite 116, scipy 93, transformers 66, onnxruntime 49, sympy 42, perth 36, sklearn 30, diffusers 30; numbers are MB of top-level folders in `site-packages`). soundfile and psutil are the benchmark's own helpers, a few MB.
- Hugging Face cache for the model: 162 MB (int8 graph 82.7 MB, int4 graph 47.5 MB, voice packs for the six languages 28 MB in total, English G2P model 3.0 MB, config and vocab).
- Total about 1492 MB. For the same job Kokoro is 115 MB of model files plus kokoro-onnx and onnxruntime (onnxruntime is 48 MB in the repo's venv).
- Separate and not part of Mini: Whisper venv 219 MB, Whisper model 1547 MB.

## Not tested

- Real listening quality or naturalness (cannot be judged from here; use `listen.html`).
- The app itself (it was not started), the app's text chunking, resampling to 44.1 kHz and sentence streaming; Mini's own chunker splits long text at sentence ends and inserts 0.15 s gaps, and I fed whole items as single calls.
- Other thread settings, GPU, the PyTorch backend, int4 outside English, other Mini voices than listed, speeds other than 1.0, German, Russian and the other Mini languages.
- The fix in PR #197 for issue #196, and any package version other than kittenml 0.9.9.
- A stripped install (`pip install --no-deps` plus only the ONNX needs): English G2P imports torch/transformers, so I did not try to drop them.
- Cold start with a cold disk cache (all files were already in the OS cache), and cold start inside a packaged exe.
- A Hindi-speaker review of the Hindi results; Whisper normalisation for Hindi digits.
- Each clip was synthesised three times but the saved audio is the last repeat; I did not check that repeats are identical.

## How to rerun

All paths under `.claude/temp/kitten-bench/` (git-ignored). Use `-I -X utf8` for Python so folders with downloaded files cannot inject modules.

```
uv venv venv/kitten --python 3.13
uv pip install --python venv/kitten/Scripts/python.exe kittenml soundfile psutil
uv pip install --python venv/kitten/Scripts/python.exe https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
uv venv venv/whisper --python 3.13
uv pip install --python venv/whisper/Scripts/python.exe faster-whisper soundfile numpy scipy matplotlib num2words pyloudnorm
# models: Mini downloads on first use (set HF_HOME=dl/hf-kitten; fetch kitten_tts_2_mini_int4.onnx once with hf_hub_download);
# Whisper: scripts/dl_whisper.py dl/whisper-large-v3-turbo  (deepdml/faster-whisper-large-v3-turbo-ct2)
set HF_HUB_OFFLINE=1 and HF_HOME=<bench>/dl/hf-kitten, then one after the other:
<repo>/.venv/Scripts/python.exe -I scripts/bench_tts.py kokoro <bench> <repo>
venv/kitten/Scripts/python.exe -I scripts/bench_tts.py mini-int8 <bench>
venv/kitten/Scripts/python.exe -I scripts/bench_tts.py mini-int4 <bench>
scripts/cold.py (5 runs each, outputs results/cold_*.jsonl), scripts/ram_split.py, scripts/torch_check.py
venv/whisper/Scripts/python.exe -I -X utf8 scripts/transcribe.py <bench> <bench>/dl/whisper-large-v3-turbo
venv/whisper/Scripts/python.exe -I -X utf8 scripts/analyze.py <bench>        # writes results.json
venv/whisper/Scripts/python.exe -I -X utf8 scripts/finalize_results.py <bench>
venv/whisper/Scripts/python.exe -I -X utf8 scripts/island.py <bench>          # screen 2; needs scripts/verdicts.json (my manual verdicts)
venv/whisper/Scripts/python.exe -I -X utf8 scripts/review_sheets.py <bench>   # spectrogram sheets to review (figs/review)
venv/whisper/Scripts/python.exe -I -X utf8 scripts/make_listen.py <bench>    # listen/ and listen.html
venv/whisper/Scripts/python.exe -I -X utf8 scripts/make_report.py <bench> <repo>/.claude/tickets/VTF-10-kitten-tts-2-mini/benchmark.md
```

`results.json` holds every row (per clip: three timings, RTF, duration, lead metrics, Whisper text, normalised reference and hypothesis, edits) plus summary, environment, cold-start runs and the manual spectrogram verdicts.
Run nothing else CPU-heavy while the three synthesis runs execute; the timings in this document were taken with the machine otherwise idle (not controlled beyond that).
