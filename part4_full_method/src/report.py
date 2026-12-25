"""Turn results/eval/*.json into the comparison table and the trade-off plot.

A weak edit always preserves more, so methods are compared at equal strength:
each face's metrics are interpolated to the strength where the method's mean
change inside the target region equals one common value.
"""

from __future__ import annotations

import csv
import json

import numpy as np

from .common import RESULTS

NAMES = {
    "sefa": "SeFa (all layers)",
    "sefa_layers": "SeFa (best layer range)",
    "warm": "Mean difference (start)",
    "lelsd": "LELSD",
    "id": "LELSD + identity loss",
    "fixed": "Fixed mask",
    "fixed_id": "Fixed mask + identity loss",
    "mask": "Dynamic mask",
    "full": "Ours (mask + identity)",
    "part3": "Ours, eyes in mask",
}
METRICS = ["inside", "outside", "lpips", "id_arcface", "id_facenet", "gain", "present"]
PRESENT_MIN = 0.003  # Part 2: a face has glasses above 0.3% of the pixels


def load(folder="eval"):
    runs = {}
    for path in (RESULTS / folder).glob("*.json"):
        d = json.loads(path.read_text())
        strengths = sorted(d["grid"], key=float)
        faces, part = {}, "hat" if d["attribute"] == "hat" else "glasses"
        for key in METRICS:
            rows = []
            for s in strengths:
                r = d["grid"][s]
                if key == "gain":
                    rows.append(np.subtract(r["attr_after"], r["attr_before"]))
                elif key == "present":
                    rows.append((np.array(r[f"{part}_after"]) > PRESENT_MIN).astype(float))
                else:
                    rows.append(r[key])
            faces[key] = np.array(rows, dtype=float)  # strengths x faces
        d["faces"], d["alphas"] = faces, np.array([float(s) for s in strengths])
        d["had"] = np.array(d["grid"][strengths[0]][f"{part}_before"]) > PRESENT_MIN
        runs[d["attribute"], d["method"]] = d
    return runs


def at_strength(run, target, curve=None):
    """Per-face metrics where the mean inside change reaches ``target``; None if out of range."""
    if curve is None:
        curve = np.sqrt(run["faces"]["inside"]).mean(1)
    if not curve[0] <= target <= curve.max():
        return None
    hi = int(np.argmax(curve >= target))
    lo = max(hi - 1, 0)
    t = 0.0 if hi == lo else (target - curve[lo]) / (curve[hi] - curve[lo])
    out = {k: (1 - t) * v[lo] + t * v[hi] for k, v in run["faces"].items()}
    out["alpha"] = (1 - t) * run["alphas"][lo] + t * run["alphas"][hi]
    return out


def bootstrap(diff, n=5000):
    rng = np.random.RandomState(0)
    means = diff[rng.randint(0, len(diff), (n, len(diff)))].mean(1)
    return diff.mean(), *np.percentile(means, [2.5, 97.5])


def at_share(run, target):
    """Per-face metrics where ``target`` of the faces that lacked the attribute got it."""
    f = run["faces"]
    share = np.concatenate([[0.0], f["present"][:, ~run["had"]].mean(1)])  # strength 0 adds nothing
    padded = {k: np.vstack([np.full(v.shape[1], float(k.startswith("id_"))), v]) for k, v in f.items()}
    return at_strength(dict(faces=padded, alphas=np.concatenate([[0.0], run["alphas"]])), target, share)


def paired(ours, other):
    out = []
    for key, scale in (("outside", 1000), ("id_facenet", 1), ("id_arcface", 1)):
        out.append("{:+.3f} [{:+.3f}, {:+.3f}]".format(*bootstrap(scale * (ours[key] - other[key]))))
    return " | ".join(out)


def equal_result(runs, attribute, suffixes=("",)):
    """Compare at the same achieved result: CLIP gain for smile, added share otherwise."""
    lines = []
    for tag in suffixes:
        for level in (0.05, 0.10, 0.15) if attribute == "smile" else (0.25, 0.50):
            for m in ("mask", "full"):
                for other in ("sefa", "sefa_layers", "warm", "lelsd", "fixed"):
                    pair = [runs.get((attribute, x + tag)) for x in (m, other)]
                    if None in pair:
                        continue
                    if attribute == "smile":
                        a, b = (at_strength(r, level, r["faces"]["gain"].mean(1)) for r in pair)
                        label = f"CLIP gain {level:.2f}"
                    else:
                        a, b = (at_share(r, level) for r in pair)
                        label = f"{100 * level:.0f}% added"
                    if a is not None and b is not None:
                        lines.append(f"| {label} | {NAMES[m]} - {NAMES[other]} | {paired(a, b)} |")
    return lines


HEAD = ["| Level | Difference | Outside (x1000) | FaceNet | ArcFace |", "| --- | --- | ---: | ---: | ---: |"]


def repeat(runs):
    """LELSD and ours again with the second seed, next to the first."""
    lines = ["\n### Second training seed\n",
             "| Attribute | Method | Seed | Highest added share | FaceNet @50% added | Outside @50% (x1000) | FaceNet @ gain 0.10 |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for attribute in ("smile", "eyeglasses", "hat"):
        for m in ("lelsd", "full"):
            for tag, seed in (("", "first"), ("_s2", "second")):
                run = runs.get((attribute, m + tag))
                if run is None:
                    return []
                f = run["faces"]
                if attribute == "smile":
                    p = at_strength(run, 0.10, f["gain"].mean(1))
                    cells = ["n/a", "n/a", "n/a", "-" if p is None else f"{p['id_facenet'].mean():.3f}"]
                else:
                    p = at_share(run, 0.5)
                    top = 100 * f["present"][:, ~run["had"]].mean(1).max()
                    cells = [f"{top:.0f}%"] + (["-", "-"] if p is None else
                             [f"{p['id_facenet'].mean():.3f}", f"{1000 * p['outside'].mean():.2f}"]) + ["n/a"]
                lines.append(f"| {attribute} | {NAMES[m]} | {seed} | " + " | ".join(cells) + " |")
    lines += ["\nSecond seed, paired difference at the same result:\n"] + HEAD
    for attribute in ("smile", "eyeglasses", "hat"):
        lines += [x.replace("| ", f"| {attribute}, ", 1) for x in equal_result(runs, attribute, ("_s2",))]
    return lines


def main(folder="eval", suffix=""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs, table, lines = load(folder), [], []
    attributes = [a for a in ("smile", "eyeglasses", "hat") if any(k[0] == a for k in runs)]
    fig, axes = plt.subplots(len(attributes), 3, figsize=(13, 4 * len(attributes)), squeeze=False)
    for r, attribute in enumerate(attributes):
        methods = [m for m in NAMES if (attribute, m) in runs]
        curves = {m: np.sqrt(runs[attribute, m]["faces"]["inside"]).mean(1) for m in methods}
        low, high = max(c[0] for c in curves.values()), min(c.max() for c in curves.values())
        target = low + 0.6 * (high - low)
        lines.append(f"\n### {attribute}: every method at the same inside-region change (RMS {target:.3f})\n")
        lines.append("| Method | Outside change (MSE x1000) | LPIPS | ArcFace sim | FaceNet sim | CLIP gain | Added (parser) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        picked = {}
        for m in methods:
            p = picked[m] = at_strength(runs[attribute, m], target)
            if p is None:
                lines.append(f"| {NAMES[m]} | not reachable | | | | | |")
                continue
            bare = ~runs[attribute, m]["had"]
            new = float("nan") if attribute == "smile" else 100 * p["present"][bare].mean()
            row = {k: p[k].mean() for k in METRICS[:6]}
            table.append(dict(attribute=attribute, method=m, alpha=p["alpha"], added_pct=new, **row))
            lines.append(f"| {NAMES[m]} | {1000 * row['outside']:.2f} | {row['lpips']:.3f} | {row['id_arcface']:.3f} | "
                         f"{row['id_facenet']:.3f} | {row['gain']:+.3f} | {'n/a' if np.isnan(new) else f'{new:.0f}%'} |")
        for other in ("sefa", "sefa_layers", "warm", "lelsd", "id", "fixed", "mask"):
            if picked.get("full") is None or picked.get(other) is None:
                continue
            lines.append(f"\nOurs minus {NAMES[other]}, paired over faces, 95% bootstrap interval:")
            for key in ("outside", "id_arcface", "id_facenet", "gain"):
                scale = 1000 if key == "outside" else 1
                mean, lo, hi = bootstrap(scale * (picked["full"][key] - picked[other][key]))
                lines.append(f"- {key}{' (x1000)' if scale > 1 else ''}: {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        if attribute != "smile":
            lines.append("\nIdentity when the attribute was added to the same share of faces that lacked it (parser):\n")
            lines.append("| Method | FaceNet @25% | FaceNet @50% | ArcFace @50% | Outside change @50% (x1000) | Highest share |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for m in methods:
                run = runs[attribute, m]
                share = run["faces"]["present"][:, ~run["had"]].mean(1)
                a, b = at_share(run, 0.25), at_share(run, 0.5)
                f = lambda p, k, s=1: "-" if p is None else f"{s * p[k].mean():.3f}"
                lines.append(f"| {NAMES[m]} | {f(a, 'id_facenet')} | {f(b, 'id_facenet')} | {f(b, 'id_arcface')} | "
                             f"{f(b, 'outside', 1000)} | {100 * share.max():.0f}% |")
        lines.append("\nPaired difference at the same achieved result, 95% bootstrap interval:\n")
        lines += HEAD + equal_result(runs, attribute)
        for m in methods:
            f = runs[attribute, m]["faces"]
            for ax, key in zip(axes[r], ("outside", "id_facenet", "gain")):
                ax.plot(curves[m], f[key].mean(1), "o-", ms=4, label=NAMES[m], color=f"C{list(NAMES).index(m)}")
        for ax, title in zip(axes[r], ("Change outside the region (MSE)", "FaceNet identity similarity", "CLIP attribute gain")):
            ax.set(title=f"{attribute}: {title}", xlabel="change inside the region (RMS)", xlim=(0, 1.1 * high))
            ax.axvline(target, c="gray", ls=":", lw=1)
            ax.grid(alpha=0.3)
        axes[r][0].set_yscale("log")
        axes[r][1].legend(fontsize=7, loc="lower left")
    lines += repeat(runs)
    fig.tight_layout()
    fig.savefig(RESULTS / f"tradeoff{suffix}.png", dpi=130)
    with open(RESULTS / f"comparison{suffix}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    (RESULTS / f"comparison{suffix}.md").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
    if any((RESULTS / "eval_real").glob("*.json")):
        main("eval_real", "_real")
