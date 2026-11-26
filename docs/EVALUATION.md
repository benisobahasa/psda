# Evaluation protocol (real audio)
1. Pick a public corpus (e.g. Speech Commands for classification, LibriSpeech/Common Voice for ASR).
2. Build a *trusted clean* split and a *controlled poisoned* split using your own
   published-attack reproductions; record ground truth in `poison`.
3. `psda extract manifest.jsonl --out data.jsonl --lang en-us`
4. `psda audit data.jsonl` (threshold calibrated on clean samples).
5. Report AUROC, recall@FPR 1%/5%, per-accent FPR, runtime per audio hour.
6. Compare against: VAE latent detector, DINO clustering, activation clustering,
   spectral signature, S-STRIP. Run >= 5 seeds; report mean and std.
7. Stress tests: low-resource accents/languages, adaptive attacker, ASR model swap.
