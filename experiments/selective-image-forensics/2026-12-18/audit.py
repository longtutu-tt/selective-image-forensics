"""Replay a confidence cascade on archived scores only. Python 3.10+, standard library."""
import csv
import hashlib
import argparse
from pathlib import Path

INPUTS = {
    "B-Free": ("bfree-across-datasets", "official_1x"),
    "DRCT": ("drct-across-datasets", "center_1x"),
}


def read_scores(root):
    by_id = {}
    for j, (model, (folder, column)) in enumerate(INPUTS.items()):
        f = root / folder / "scores.csv"
        print(model, "sha256 LF", hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest())
        seen = set()
        with f.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["rgb512_sha256"]
                assert key not in seen and len(key) == 64
                seen.add(key)
                meta = (row["dataset"], int(row["label"]), row["source"], row["locator"])
                if j == 0:
                    by_id[key] = dict(meta=meta)
                assert by_id[key]["meta"] == meta
                score = float(row[column])
                assert 0 <= score <= 1
                by_id[key][model] = score
        assert len(seen) == 4000 and seen == set(by_id)
    groups = sorted({r["meta"][0] for r in by_id.values()})
    assert len(groups) == 4
    for g in groups:
        for y in (0, 1):
            assert sum(r["meta"][:2] == (g, y) for r in by_id.values()) == 500
    return by_id, groups


def evaluate(rows, groups):
    for first, second in (("B-Free", "DRCT"), ("DRCT", "B-Free")):
        for group in ["pooled", *groups]:
            data = []
            for key, r in rows.items():
                g, y, _, _ = r["meta"]
                if group != "pooled" and g != group:
                    continue
                a, b = r[first], r[second]
                data.append((abs(a - 0.5), key, y, int(a >= 0.5) != y, int(b >= 0.5) != y))
            data.sort()
            n = len(data)
            bad = sum(d[3] for d in data)
            second_bad = sum(d[4] for d in data)
            for policy in [*(f"{i}%" for i in range(101)), "margin<=0.1", "margin>=0.45"]:
                if policy == "margin>=0.45":
                    split = sum(d[0] < 0.45 for d in data)
                    subset, rest = data[split:], data[:split]
                else:
                    split = (sum(d[0] <= 0.1 for d in data) if policy == "margin<=0.1"
                             else n * int(policy[:-1]) // 100)
                    subset, rest = data[:split], data[split:]
                k = len(subset)
                missed = sum(d[3] for d in subset)
                fixed = sum(a and not b for _, _, _, a, b in subset)
                broken = sum(b and not a for _, _, _, a, b in subset)
                fp0 = sum(y == 0 and a for _, _, y, a, _ in data)
                fp1 = fp0 + sum(int(b) - int(a) for _, _, y, a, b in subset if y == 0)
                after = bad - fixed + broken
                assert after == sum(d[4] for d in subset) + sum(d[3] for d in rest)
                assert 0 <= fp1 <= after
                yield dict(first=first,second=second,group=group,policy=policy,n=n,k=k,
                           max_margin=round(subset[-1][0], 8) if k else "",
                           errors=bad,inside=missed,outside=bad-missed,
                           fixed=fixed,broken=broken,net=fixed-broken,errors_after=after,
                           random_expected_net=round(k*(bad-second_bad)/n, 4),
                           fp_before=fp0,fp_after=fp1,fn_before=bad-fp0,fn_after=after-fp1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_dir", type=Path, help="path to experiments/detector-baselines")
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    results = list(evaluate(*read_scores(args.baseline_dir)))
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for r in results:
        if r['group'] == 'pooled' and r['policy'] in ('20%', 'margin<=0.1','margin>=0.45'):
            print(*(r[key] for key in results[0] if key != 'second'))
