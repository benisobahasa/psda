import json
from psda.cli import main
from psda.extract import extract_dataset, normalize_phones


def test_normalize_phones():
    assert normalize_phones("ˈh ə l ˈoʊ | w ɜː") == ["h", "ə", "l", "oʊ", "w", "ɜ"]


def test_extract_with_fakes():
    rows = [{"audio": "a.wav", "id": "x1", "accent": "A", "poison": False}]
    out = extract_dataset(rows, lambda p: "hello", lambda t: ["h", "e"], lambda p: ["h", "o"])
    assert out[0].expected == ["h", "e"] and out[0].heard == ["h", "o"] and out[0].id == "x1"


def test_cli_end_to_end(tmp_path):
    d, o = str(tmp_path / "s.jsonl"), str(tmp_path / "out")
    assert main(["simulate", "--n", "1500", "--out", d]) == 0
    assert main(["audit", d, "--out-dir", o, "--perms", "100"]) == 0
    rep = json.load(open(o + "/report.json"))
    assert rep["n"] == 1500 and "h1_metrics" in rep and rep["h2"]["p_value"] < 0.05
