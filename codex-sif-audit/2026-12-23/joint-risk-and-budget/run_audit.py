"""Audit stagewise risk calibration and replay a hard call cap on archived scores."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from scipy.stats import beta


ALPHA = 0.05
BUDGET = 0.20
BLOCK_SIZE = 20
MAX_CALLS = int(BUDGET * BLOCK_SIZE)
SEED = 20261223
VIEWS = ("native", "recode", "webp")
ROUND9 = Path("codex/experiments/selective-image-forensics/2026-12-19/false-alarm-controlled-review/bank")
DZ = Path("antigravity2/2026-12-22/deadzone-cal-and-cascade")
BASE = "fcdf09a53556eb9bd9f4de8476e90e5d9f7f2a68"


def conformal(scores):
    n = scores.shape[-1]
    k = math.ceil((n + 1) * (1 - ALPHA))
    if k > n:
        return np.full(scores.shape[:-1], np.inf)
    return np.partition(scores, k - 1, axis=-1)[..., k - 1]


def synthetic():
    # U is uniform. The second stage is a shifted uniform with wraparound.
    # The two stagewise false-positive regions are disjoint under this gate.
    def scores(first):
        second = (first + 0.10) % 1.0
        gate = (first >= 0.75) & (first < 0.95)
        return second, gate, np.where(gate, second, first)

    grid = (np.arange(100_000) + 0.5) / 100_000
    second, gate, routed = scores(grid)
    population = {
        "call_rate": float(gate.mean()),
        "first_fpr": float((grid > 0.95).mean()),
        "second_fpr": float((second > 0.95).mean()),
        "separate_fpr": float((routed > 0.95).mean()),
        "joint_fpr": float((routed > 0.975).mean()),
    }
    assert list(population.values()) == [0.20, 0.05, 0.05, 0.10, 0.05]

    rng = np.random.default_rng(SEED)
    trials, n = 50_000, 200
    first = rng.random((trials, n))
    second, _, routed = scores(first)
    test1 = rng.random(trials)
    test2, test_gate, test_routed = scores(test1)
    separate = np.where(test_gate, test2 > conformal(second), test1 > conformal(first))
    joint = test_routed > conformal(routed)
    return {
        "population": population,
        "trials": trials,
        "calibration_size": n,
        "first_fpr": float((test1 > conformal(first)).mean()),
        "second_fpr": float((test2 > conformal(second)).mean()),
        "separate_fpr": float(separate.mean()),
        "joint_fpr": float(joint.mean()),
        "joint_exact_marginal_fpr": (n + 1 - math.ceil((n + 1) * (1 - ALPHA))) / (n + 1),
    }


def load_round9(repo):
    bank = repo / ROUND9
    with (bank / "r.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    ids = [row["id"] for row in records]
    assert len(set(ids)) == len(ids) == 2400
    scores = []
    for detector in ("drct", "bfree"):
        with (bank / f"r-{detector}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        table = {(row["view"], row["id"]): float(row["p"]) for row in rows}
        assert len(table) == len(rows) == len(ids) * len(VIEWS)
        prob = np.array([[table[view, item] for item in ids] for view in VIEWS])
        assert np.isfinite(prob).all() and ((0 <= prob) & (prob <= 1)).all()
        prob = np.clip(prob, 1e-6, 1 - 1e-6)
        scores.append(np.log(prob / (1 - prob)))
    return records, scores


def test_batches(records, test):
    rng = np.random.default_rng(SEED)
    test_rows = [records[i] for i in np.flatnonzero(test)]
    true_by_scene = {row["scene"]: i for i, row in enumerate(test_rows) if row["y"] == "0"}
    scenes = sorted(true_by_scene)
    families = sorted({row["src"] for row in test_rows if row["y"] == "1"})
    fake_by_scene = {
        (row["src"], row["scene"]): i for i, row in enumerate(test_rows) if row["y"] == "1"
    }
    assert len(scenes) == 400 and len(families) == 3 and len(fake_by_scene) == 1200
    real = np.array([true_by_scene[s] for s in scenes])
    fake = np.array([[fake_by_scene[f, s] for s in scenes] for f in families])
    balanced = [rng.permutation(np.r_[real, family]) for family in fake]
    low_prevalence = []
    for _ in range(200):
        selected = rng.choice(len(scenes), size=20, replace=False)
        family = rng.integers(len(families), size=len(selected))
        low_prevalence.append(rng.permutation(np.r_[real, fake[family, selected]]))
    return {
        "balanced": np.array(balanced).reshape(-1, BLOCK_SIZE),
        "low_prevalence": np.array(low_prevalence).reshape(-1, BLOCK_SIZE),
    }


def measure(predicted, called, real):
    n_real, n_fake = int(real.sum()), int((~real).sum())
    false_alarms, detections = int((predicted & real).sum()), int((predicted & ~real).sum())
    calls = int(called.sum())
    return {
        "real_exposures": n_real, "fake_exposures": n_fake,
        "false_alarms": false_alarms, "detections": detections, "calls": calls,
        "fpr": false_alarms / n_real, "tpr": detections / n_fake,
        "call_rate": calls / real.size, "max_calls_per_block": int(called.sum(axis=1).max()),
    }


def replay(repo):
    records, (first, second) = load_round9(repo)
    real = np.array([row["y"] == "0" for row in records])
    pilot, cal, test = (np.array([row["role"] == role for row in records])
                        for role in ("pilot", "cal", "test"))
    scene_sets = [{row["scene"] for row, keep in zip(records, mask) if keep}
                  for mask in (pilot, cal, test)]
    assert [len(scenes) for scenes in scene_sets] == [300, 500, 400]
    assert len(set.union(*scene_sets)) == 1200
    assert int(pilot.sum()) == 300 and int(cal.sum()) == 500 and int(test.sum()) == 1600
    assert real[pilot | cal].all()
    batches = test_batches(records, test)

    def normalize(scores):
        q75, q95 = np.quantile(scores[0, pilot], [0.75, 0.95])
        return (scores - q95) / max(q95 - q75, 0.25)

    first, second = normalize(first), normalize(second)
    width = float(np.quantile(np.abs(first[0, pilot]), BUDGET))
    thresholds = []
    for c1, c2 in zip(first[:, cal], second[:, cal]):
        gate = np.abs(c1) <= width
        thresholds.append({
            "first": float(conformal(c1)),
            "second": float(conformal(c2)),
            "joint": float(conformal(np.where(gate, c2, c1))),
            "envelope": float(conformal(np.where(gate, np.maximum(c1, c2), c1))),
        })

    rows = []
    for i, view in enumerate(VIEWS):
        for calibration in dict.fromkeys((0, i)):
            t = thresholds[calibration]
            for mixture, indices in batches.items():
                s1, s2, authentic = first[i, test][indices], second[i, test][indices], real[test][indices]
                distance = np.abs(s1)
                gate = distance <= width
                order = np.argsort(np.where(gate, distance, np.inf), axis=1, kind="stable")
                admitted = np.zeros_like(gate)
                np.put_along_axis(admitted, order[:, :MAX_CALLS], True, axis=1)
                admitted &= gate
                capped_score = np.where(admitted, s2, s1)
                envelope = np.where(gate, np.maximum(s1, s2), s1)
                assert np.all(capped_score <= envelope)
                assert np.all(admitted.sum(axis=1) <= MAX_CALLS)
                options = (
                    ("first_only", s1 > t["first"], np.zeros_like(gate)),
                    ("second_only", s2 > t["second"], np.ones_like(gate)),
                    ("stagewise", np.where(gate, s2 > t["second"], s1 > t["first"]), gate),
                    ("joint", np.where(gate, s2, s1) > t["joint"], gate),
                    ("capped_joint_threshold", capped_score > t["joint"], admitted),
                    ("capped_envelope_threshold", capped_score > t["envelope"], admitted),
                )
                for policy, predicted, called in options:
                    rows.append(dict(view=view, calibration_view=VIEWS[calibration], mixture=mixture,
                                     policy=policy, **measure(predicted, called, authentic)))
    return {"gate_width": width, "thresholds": dict(zip(VIEWS, thresholds)), "rows": rows}


def audit_wechat(repo):
    base = repo / DZ
    with (base / "local_dz95_wechat_cascade.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    triage = json.loads((base / "asymmetric_triage_cascade_results.json").read_text(encoding="utf-8-sig"))
    webp = {row["name"]: row["webp50_call"] for row in triage["head_to_head_b20"]}
    for row in rows:
        rate = float(row["wechat_fpr_unadapted"])
        count = round(99 * rate)
        assert math.isclose(count / 99, rate)
        row["wechat_false_alarms"] = count
        row["wechat_fpr_ci95"] = [
            float(beta.ppf(0.025, count, 100 - count)) if count else 0.0,
            float(beta.ppf(0.975, count + 1, 99 - count)) if count < 99 else 1.0,
        ]
        row["webp50_call"] = webp[row["config"]]
        row["within_empirical_fpr5_and_both_call30"] = (
            rate <= ALPHA and max(row["webp50_call"], float(row["wechat_call_pi5"])) <= 0.30
        )
    with (base / "local_dz95_wechat_exact.csv").open(encoding="utf-8-sig", newline="") as stream:
        methods = {
            row["method"]: float(row["expected_tpr"]) for row in csv.DictReader(stream)
            if row["n_platform"] == "40" and row["ascending_rank"] == "39"
        }
    assert len(methods) == 6
    return {
        "cascade_rows": rows, "adapted_tpr": methods,
        "adapted_tpr_range_pp": 100 * (max(methods.values()) - min(methods.values())),
    }


def source_hashes(repo):
    paths = [
        *(ROUND9 / name for name in ("r.csv", "r-drct.csv", "r-bfree.csv")),
        *(DZ / name for name in ("local_dz95_wechat_cascade.csv", "asymmetric_triage_cascade_results.json",
                                 "local_dz95_wechat_exact.csv", "run_local_dz95_wechat_and_30split.py.txt",
                                 "main_dz_diffcal_cvpr2027.tex.txt")),
    ]
    hashes = {}
    for path in paths:
        source = subprocess.check_output(["git", "show", f"{BASE}:{path.as_posix()}"], cwd=repo)
        assert (repo / path).read_bytes() == source, f"Input differs from the source commit at {path}"
        hashes[path.as_posix()] = sha256(source).hexdigest()
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results.json"))
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    result = {
        "source_commit": BASE,
        "source_sha256": source_hashes(repo),
        "settings": {"alpha": ALPHA, "budget": BUDGET, "block_size": BLOCK_SIZE, "seed": SEED},
        "synthetic": synthetic(),
        "round9_replay": replay(repo),
        "archived_wechat": audit_wechat(repo),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {len(result['round9_replay']['rows'])} replay rows and 5 historical cascade checks to {args.output}")


if __name__ == "__main__":
    main()
