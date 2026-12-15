"""Match two tune.py results by workflow, reference, candidate and seed."""
import argparse
import json
from pathlib import Path
from statistics import median


def read(path):
    source = path / "results.json" if path.is_dir() else path
    data = json.loads(source.read_text(encoding="utf-8"))
    if not data.get("runs"):
        raise ValueError(f"No successful benchmark in {source}")
    return data


options = ("mode", "steps", "tile", "guidance", "kv_dtype", "reuse", "protect",
           "anima_recipe", "last_sigma", "group_size")


def settings(run):
    return (*[run.get(k) for k in options],
            run.get("decoder", "native"), run.get("fuse", False), run.get("trajectory", "original"))


def compare(first, second):
    a, b = first["plan"], second["plan"]
    if not a.get("workflow_sha256") or a["workflow_sha256"] != b.get("workflow_sha256"):
        raise ValueError("The workflow SHA-256 hashes differ or are unavailable")
    if a.get("burst_images") != b.get("burst_images"):
        raise ValueError("The number of images per timed burst differs")
    if settings(first["runs"][0]) != settings(second["runs"][0]):
        raise ValueError("The reference settings differ")
    other = {settings(row): row for row in second["runs"]}
    rows = []
    for run in first["runs"]:
        key = settings(run)
        if key not in other:
            continue
        left = {r["seed"]: r for r in run["samples"]}
        right = {r["seed"]: r for r in other[key]["samples"]}
        seeds = sorted(left.keys() & right.keys())
        if not seeds:
            continue
        result = {k: run[k] for k in options if k in run}
        if "trajectory" in run:
            result["trajectory"] = run["trajectory"]
        result["decoder"] = run.get("decoder", "native")
        result["fuse"] = run.get("fuse", False)
        result["seeds"] = seeds
        for label, group in (("A", left), ("B", right)):
            samples = [group[s] for s in seeds]
            result[label] = {
                "median_s": median(r["seconds"] for r in samples),
                "max_mae": max(r["mae"] for r in samples),
                "min_ssim": min(r["ssim"] for r in samples) if all("ssim" in r for r in samples) else None,
                "peak_mib": max(r["peak_mib"] for r in samples)
                if all(r.get("peak_mib") is not None for r in samples) else None,
            }
        result["delta_seconds"] = median(right[s]["seconds"] - left[s]["seconds"] for s in seeds)
        result["saved_percent"] = median(100 * (1 - right[s]["seconds"] / left[s]["seconds"]) for s in seeds)
        rows.append(result)
    if not rows:
        raise ValueError("No matching seeds")
    return {"A": a, "B": b, "pairs": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    try:
        result = compare(read(args.first), read(args.second))
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
    for label in ("A", "B"):
        plan = result[label]
        print(label, plan.get("profile"), plan.get("os"), plan.get("torch"), plan.get("hardware"))
    print("Candidate | N | A/B median s | paired savings | A/B peak MiB | A/B minimum SSIM vs own reference")
    for row in result["pairs"]:
        name = " ".join(str(v) for v in settings(row) if v is not None)
        a, b = row["A"], row["B"]
        ssim = "/".join("-" if r["min_ssim"] is None else f'{r["min_ssim"]:.4f}' for r in (a, b))
        print(f'{name} | {len(row["seeds"])} | {a["median_s"]:.3f}/{b["median_s"]:.3f} | '
              f'{row["saved_percent"]:+.2f}% | {a["peak_mib"]}/{b["peak_mib"]} | {ssim}')
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
