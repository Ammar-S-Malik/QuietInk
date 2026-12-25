import json
import xml.etree.ElementTree as ET

from quietink.study import compare, figure, read_scores, read_validation


def scores(control, ours):
    return {(0.0, s): v for s, v in enumerate(control)} | {(0.1, s): v for s, v in enumerate(ours)}


def test_a_clear_difference_needs_agreement_and_size():
    assert compare(scores([.30, .31, .30], [.35, .36, .34]))[0.1]["says"] == "more false ink"
    assert compare(scores([.30, .31, .30], [.25, .26, .24]))[0.1]["says"] == "less false ink"
    assert compare(scores([.30, .31, .30], [.35, .30, .34]))[0.1]["says"] == "no clear difference"      # seeds disagree
    assert compare(scores([.28, .32, .30], [.29, .33, .31]))[0.1]["says"] == "no clear difference"      # within control's spread


def test_a_missing_seed_gives_no_result():
    got = scores([.30, .31, .30], [.35, .36, .34])
    del got[0.0, 2]
    assert compare(got)[0.1]["says"] == "not finished"


def test_reads_runs_and_test_scores(tmp_path):
    for name, protect, step in [("a", 1.0, 1000), ("b", 0.0, 1000), ("c", 1.0, 750)]:
        d = tmp_path / name
        d.mkdir()
        (d / "args.json").write_text(json.dumps({"backs": 0.1, "protect": protect, "seed": 2 if name == "c" else 1}))
        val = {"s": {"false_ink": .2}, "t": {"false_ink": .4}, "mean": {"false_ink": 9}}
        (d / "log.jsonl").write_text(json.dumps({"step": step, "val": val}))
    assert {k: round(v, 6) for k, v in read_validation([tmp_path]).items()} == {(0.1, 1): .3}
    f = tmp_path / "scores.json"
    f.write_text(json.dumps({"results": {"argus-v3": {"s": {"false_ink": .1}}, "backs50-seed2": {"s": {"false_ink": .5}}}}))
    assert read_scores(f) == {(0.5, 2): .5}


def test_figure_draws_every_seed():
    svg = figure([("a", scores([.30, .31, .30], [.35, .36, .34]), .299), ("b", scores([.25, .26, .25], [.27, .28]), None)])
    assert len(ET.fromstring(svg).findall("{*}circle")) == 11 and svg.count("Argus V3") == 1
