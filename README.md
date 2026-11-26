# PSDA: Phonetic-Semantic Discrepancy Audit

Dependency-free Python toolkit (plus optional real-audio front end) for auditing
speech datasets against phoneme-level manipulation and paralinguistic label leakage.

> **Status: research prototype (v0.1).** The statistics are tested on a *phone-level
> simulator*. Real-audio performance is **not yet demonstrated**; see
> `docs/EVALUATION.md` for the protocol that would demonstrate or falsify it.

*Ringkasan (ID):* alat audit integritas dataset suara. H1 mencari ketidaksesuaian lokal antara fonem
dari transkrip dan fonem yang benar-benar terdengar; H2 menguji kebocoran emosi/aksen ke label.
Dibuat untuk pertahanan, bukan untuk membuat serangan.

## Install
```bash
pip install -e .            # core, no dependencies
pip install -e ".[audio]"   # + faster-whisper, phonemizer, transformers, torch, librosa (needs espeak-ng)
```

## Quick start
```bash
psda simulate --n 1500 --out sim.jsonl
psda audit sim.jsonl --out-dir report      # writes report.json + report.md
psda benchmark                             # multi-seed simulation
# real audio (untested against real models in this release):
psda extract manifest.jsonl --out data.jsonl --lang en-us
psda audit data.jsonl
```
Manifest row: `{"audio": "x.wav", "accent": "A", "emotion": "angry", "topic": "t1", "label": "refuse", "poison": false}`
(`poison` is optional ground truth used only for metrics and threshold calibration).
Audit row: `{"id", "expected", "heard", "accent", "emotion", "topic", "label"}` with space-separated phones.

## Simulation results (logic check only, 5 seeds, 1,500 samples, 4% poisoned)
| Group normalisation | AUROC | Recall @ FPR 1% |
|---|---|---|
| on | 0.958 | 0.553 |
| off | 0.959 | 0.316 |

H2 leak test: p ~ 0.01 on leaky data, p ~ 0.3 on clean data (seeded tests).

## Layout
`src/psda/` core (`align`, `phonotactics`, `scoring`, `h2`, `metrics`, `sim`, `report`, `cli`) and `extract.py`
(Whisper + espeak + wav2vec2 front end, lazily imported). `web/index.html` is a no-install browser demo
(enable GitHub Pages). `docs/` has the method, evaluation protocol and Hello Tomorrow mapping.

## Known gaps / roadmap
- [ ] Validate `extract` on real audio and measure G2P/phone-token mismatch per language
- [ ] Benchmark against VAE, DINO clustering, activation clustering, spectral signature
- [ ] Low-resource languages incl. Indonesian regional languages
- [ ] Adaptive-attacker evaluation; threshold calibration guide

## Responsible use
Defensive auditing only. The repo contains no audio-poisoning or jailbreak generators.

## Team
Indah Rohmayani (benisobahasa), Elis Fajariyati, Mathias Trinko.

## License
MIT, Copyright (c) 2026 benisobahasa, Elis Fajariyati, and Mathias Trinko. See `LICENSE`.
