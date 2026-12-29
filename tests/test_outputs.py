import json
from pathlib import Path

from decision_lab import __main__ as cli
from decision_lab import charts, experiments

ROOT = Path(__file__).resolve().parent.parent


def saved():
    return {p.stem: json.loads(p.read_text("utf-8")) for p in (ROOT / "results").glob("*.json")}


# 1- Saved results stay consistent with the code
def test_uncertainty_and_check_reproduce():
    r = saved()
    assert experiments.uncertainty() == r["uncertainty"]
    assert experiments.lab_world() == r["lab_world"]
    assert experiments.tolerance() == r["tolerance"]
    assert experiments.price() == r["price"]


def test_price_of_a_wrong_model():
    rows = saved()["price"]["rows"]
    assert rows[0]["price"] == 0
    assert all(r["price_discounted"] >= 0 for r in rows)  # the aware planner is optimal for what it maximises
    assert [r["price"] for r in rows[3:]] == sorted(r["price"] for r in rows[3:])


def test_saved_numbers_used_in_the_readme():
    r, readme = saved(), (ROOT / "README.md").read_text("utf-8")
    last = r["uncertainty"]["rows"][-1]
    assert f"{last['naive']['pit_probability']:.0%}" in readme and f"{last['aware']['pit_probability']:.0%}" in readme
    assert f"{r['check']['simulated_mean']:.2f}" in readme
    best = next(s for s in r["learning"]["settings"] if s["p_success"] == 0.8 and s["gamma"] == 0.9)
    assert f"{best['episodes_to_best_median']:g} episodes" in readme


# 2- Charts and the command line
def test_charts_are_svg(tmp_path):
    charts.write_all(saved(), tmp_path)
    for name in ("risk", "routes", "learning", "check", "values"):
        text = (tmp_path / f"{name}.svg").read_text("utf-8")
        assert text.startswith("<svg") and 'role="img"' in text


def test_plan_command(capsys):
    assert cli.main(["plan", str(ROOT / "configs/world.json")]) == 0
    assert "route: 18 moves" in capsys.readouterr().out
    assert cli.main(["nonsense"]) == 2
