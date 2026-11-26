"""Sample container and JSONL I/O."""
import json
from dataclasses import dataclass
from typing import Iterable, List, Optional


@dataclass
class Sample:
    id: str
    expected: List[str]          # phones derived from the transcript (G2P)
    heard: List[str]             # phones recognised directly from audio
    accent: str = "_"
    emotion: str = "_"
    topic: str = "_"
    label: str = "_"
    poison: Optional[bool] = None  # ground truth, only for evaluation
    per: float = 0.0
    surprisal: float = 0.0
    score: float = 0.0
    flagged: bool = False


def _tokens(v):
    return v.split() if isinstance(v, str) else list(v)


def sample_from_dict(d: dict) -> Sample:
    return Sample(
        id=str(d["id"]), expected=_tokens(d["expected"]), heard=_tokens(d["heard"]),
        accent=str(d.get("accent", "_")), emotion=str(d.get("emotion", "_")),
        topic=str(d.get("topic", "_")), label=str(d.get("label", "_")),
        poison=d.get("poison"),
    )


def sample_to_dict(s: Sample) -> dict:
    return {"id": s.id, "expected": " ".join(s.expected), "heard": " ".join(s.heard),
            "accent": s.accent, "emotion": s.emotion, "topic": s.topic,
            "label": s.label, "poison": s.poison}


def read_jsonl(path: str) -> List[Sample]:
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    out.append(sample_from_dict(json.loads(line)))
                except (KeyError, ValueError) as e:
                    raise ValueError(f"{path}:{n}: invalid record ({e})") from e
    return out


def write_jsonl(path: str, samples: Iterable[Sample]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(sample_to_dict(s), ensure_ascii=False) + "\n")
