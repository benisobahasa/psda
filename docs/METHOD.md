# Method

## Threat model (defensive)
A speech corpus (ASR, speaker-verification or audio-LLM fine-tuning data) may contain
samples whose *articulated phones* differ locally from what the *words* say
(e.g. phoneme-substitution or rearrangement triggers), or whose paralinguistic
attributes (emotion, accent) are statistically coupled to the behaviour label.

## Signals
Per sample we compute two phone streams:
- `expected`: transcript (ASR) -> G2P. Language-model decoding tends to "autocorrect" local anomalies.
- `heard`: phone recognizer on raw audio. Reflects what was actually articulated.

**H1 (discrepancy).** Poisoned samples have a localised burst of expected/heard
mismatch (max windowed phone-error-rate, window 6) and elevated bigram phonotactic
surprisal of `heard` (window 4). Score = robust-z(PER) + 0.5 * robust-z(surprisal),
computed **within accent groups** (median/MAD) so minority accents with a higher
baseline error rate are not over-flagged.
- H0: windowed PER of poisoned samples is not larger than that of clean samples in the same accent group.

**H2 (leakage).** In clean data, behaviour labels are independent of emotion/accent
given semantic topic: I(emotion; label | topic) ~ 0. Tested with a stratified
permutation test (labels shuffled within topic).
- H0: observed CMI is consistent with the permutation distribution.

## Falsification criteria
H1 is rejected if, on real audio with controlled poisoning, AUROC <= baseline
(VAE / DINO clustering / activation clustering / spectral signature) or recall at
FPR 1% does not exceed the best baseline. H2 is rejected if CMI is not
significantly higher in poisoned than clean corpora.

## Known limitations
- Phone-recognizer accuracy drops on low-resource languages and dialects.
- An adaptive attacker may optimise against this audit.
- espeak G2P tokens and wav2vec2 phone tokens may not match 1:1; this raises the baseline PER
  (absorbed by normalisation) but should be quantified per language.
- A threshold must be calibrated on a trusted clean subset (`--fpr`).
