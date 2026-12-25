"""The report on made-up logs: final step only, nothing filled in."""
import json
import xml.etree.ElementTree as ET

import pytest

from quietink import report
from quietink.sweep import SETTINGS, name

SHEETS = ("0009B-1", "0139-2", "0814-3")


def val(false_ink, back=0.2):
    m = {"auc": 0.8, "false_ink": false_ink, "back_at_level": back}
    return {s: m for s in (*SHEETS, "mean")}


def add_run(sweep, backs, protect, steps):
    run = sweep / name(backs, protect)
    run.mkdir(parents=True)
    (run / "args.json").write_text(json.dumps({"backs": backs, "protect": protect}))
    rows = [{"step": 25, "ink_loss": 1.0}] + [{"step": s, "val": val(f)} for s, f in steps.items()]
    (run / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def add_base(project):
    (project / "runs/val-argus").mkdir(parents=True)
    sheets = {s: {"auc": 0.9, "false_ink": f} for s, f in zip(SHEETS, (0.1, 0.2, 0.6))}
    (project / report.BASE).write_text(json.dumps({"results": {"argus-v3": sheets}}))


def test_final_step_only_and_nothing_filled_in(project):
    add_run(project / "runs/sweep", 0.25, 1.0, {250: 0.111, 1000: 0.333})      # the better early step must not show
    add_run(project / "runs/sweep", 0.10, 1.0, {250: 0.222})
    report.main(["out"])
    md = (project / "out/sweep.md").read_text()
    assert "| 25% | on | 33.3% | 0.8000 | 20.0% |" in md
    assert "| 10% | on | unfinished, at step 250 of 1000 |" in md
    assert "| 50% | off | not started |" in md
    assert "11.1%" not in md and "22.2%" not in md
    assert "Argus V3 is missing" in md
    svg = (project / "out/tradeoff.svg").read_text()
    assert svg.count("<circle") == 2 and "backs10-protect" in svg and "stroke-dasharray" not in svg


def test_full_sweep_with_baseline(project):
    for i, (backs, protect) in enumerate(SETTINGS):
        add_run(project / "runs/sweep", backs, protect, {1000: 0.30 + i / 100})
    add_base(project)
    report.main(["out"])
    md = (project / "out/sweep.md").read_text()
    assert "| Argus V3 | - | 30.0% | 0.9000 | - | 10.0% | 20.0% | 60.0% |" in md
    assert "unfinished" not in md and "not started" not in md
    assert len({line.count("|") for line in md.splitlines() if line.startswith("|")}) == 1
    svg = (project / "out/tradeoff.svg").read_text()
    ET.fromstring(svg)
    assert svg.count("<circle") == 6 and svg.count('height="9"') == 6          # three settings, two panels
    assert svg.count("<path") == 2 and svg.count("stroke-dasharray") == 1      # one control; Argus V3 on the left only


def test_no_runs_yet(project):
    report.main(["out"])
    assert (project / "out/sweep.md").read_text().count("not started") == len(SETTINGS)
    ET.parse(project / "out/tradeoff.svg")
