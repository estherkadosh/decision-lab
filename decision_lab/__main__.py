"""python -m decision_lab          runs every experiment and writes results/ and docs/ charts
python -m decision_lab plan CONFIG  prints the planner's route and exact measures for one world"""
import sys

from decision_lab import charts, experiments, planning, world


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["plan"] and len(argv) == 2:
        m = world.load(argv[1])
        U, _ = planning.value_iteration(m)
        policy = planning.best_policy(m, U)
        path = planning.route(m, policy)
        print(f"route: {len(path) - 1} moves, expected steps {planning.expected_steps(m, policy):.2f}, "
              f"pit probability {planning.pit_probability(m, policy):.4f}")
        return 0
    if argv:
        print(__doc__)
        return 2
    results = experiments.run_all()
    charts.write_all(results)
    print("results/ and docs/ written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
