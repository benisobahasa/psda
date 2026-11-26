"""Real-audio front end: audio -> (expected phones, heard phones).

expected = Whisper transcript -> espeak G2P   (what the words say)
heard    = wav2vec2 phoneme CTC on the raw audio (what was articulated)

Heavy dependencies are imported lazily (install with `pip install psda[audio]`
and system package `espeak-ng`). All three stages are injectable so the
pipeline can be tested without models.
"""
import json
import re
from typing import Callable, Dict, Iterable, List, Optional

from .data import Sample

_STRIP = re.compile(r"[ˈˌːˑ͡‿|\u0361\u035c]")


def normalize_phones(s: str) -> List[str]:
    """Strip stress/length/tie marks and split into phone tokens.
    Both streams go through the same normaliser so residual vocabulary
    mismatch only shifts the baseline PER, which scoring normalises away."""
    return [t for t in _STRIP.sub("", s).split() if t]


def build_asr(model_size: str = "small", device: str = "cpu", language: Optional[str] = None):
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device=device,
                         compute_type="int8" if device == "cpu" else "float16")

    def asr(path: str) -> str:
        segments, _ = model.transcribe(path, language=language)
        return " ".join(seg.text.strip() for seg in segments)
    return asr


def build_g2p(language: str = "en-us"):
    from phonemizer import phonemize
    from phonemizer.separator import Separator

    def g2p(text: str) -> List[str]:
        out = phonemize(text, language=language, backend="espeak",
                        separator=Separator(phone=" ", word=" "), strip=True)
        return normalize_phones(out)
    return g2p


def build_recognizer(model_name: str = "facebook/wav2vec2-lv-60-espeak-cv-ft",
                     device: str = "cpu"):
    import librosa
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    proc = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device).eval()

    def recognize(path: str) -> List[str]:
        wav, _ = librosa.load(path, sr=16000)
        inputs = proc(wav, sampling_rate=16000, return_tensors="pt").to(device)
        with torch.no_grad():
            ids = model(**inputs).logits.argmax(-1)
        return normalize_phones(proc.batch_decode(ids)[0])
    return recognize


def extract_dataset(manifest: Iterable[Dict], asr: Callable[[str], str],
                    g2p: Callable[[str], List[str]],
                    recognize: Callable[[str], List[str]]) -> List[Sample]:
    """manifest rows: {audio, id?, accent?, emotion?, topic?, label?, poison?}"""
    out = []
    for i, row in enumerate(manifest):
        path = row["audio"]
        out.append(Sample(
            id=str(row.get("id", i)), expected=g2p(asr(path)), heard=recognize(path),
            accent=str(row.get("accent", "_")), emotion=str(row.get("emotion", "_")),
            topic=str(row.get("topic", "_")), label=str(row.get("label", "_")),
            poison=row.get("poison")))
    return out


def read_manifest(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]
