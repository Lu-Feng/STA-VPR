#!/usr/bin/env python3
"""Compare the lines printed by run_stavpr.py with Table IV of the paper."""
import re
import sys

# dataset: (DenseNet, VGG, DenseNet GRP+RA, VGG GRP+RA, DenseNet and VGGpool4
#           without alignment, allowed difference), written before the first run
PAPER = {
    "nordland": (0.977, 0.994, 0.971, 0.994, 0.919, 0.987, 0.03),
    "synth-nord": (0.904, 0.985, 0.863, 0.979, 0.116, 0.114, 0.03),
    "gp-dldr": (0.972, 0.979, 0.960, 0.978, 0.898, 0.847, 0.02),
    "gp-dlnr": (0.969, 0.979, 0.947, 0.953, 0.834, 0.738, 0.02),
    "ua": (0.968, 0.991, 0.963, 0.990, 0.955, 0.979, 0.02),
    "berlin": (0.873, 0.857, 0.857, 0.801, 0.714, 0.683, 0.05),
}
LINE = re.compile(r"\[stavpr\] (\S+?)_(densenet|vgg)_(stavpr|noalign|vanilla)(_grp)?"
                  r"(_identity)?(_released)?(_nonumba)? F1_sequence=([\d.]+) F1_single=([\d.]+)"
                  r".* device=(\w+)")


def main():
    failed = 0
    default = {}
    with open(sys.argv[1]) as handle:
        found = [LINE.match(line) for line in handle]
    print("[demo] {:<12}{:<10}{:<10}{:>8}{:>8}{:>8}  device".format(
        "dataset", "backbone", "method", "F1", "paper", "diff"))
    for match in filter(None, found):
        dataset, model, variant, grp, identity, _, _, sequence, single, device = match.groups()
        if variant == "vanilla" or identity:
            continue
        column = int(model == "vgg") + (4 if variant == "noalign" else 2 if grp else 0)
        # the paper's "no alignment" matches single images
        value = float(single if variant == "noalign" else sequence)
        paper, allowed = PAPER[dataset][column], PAPER[dataset][6]
        note = ""
        if variant == "stavpr" and not grp:
            good = abs(value - paper) <= allowed
            failed += not good
            default[(dataset, model)] = value
            note = "ok" if good else "outside +-{}".format(allowed)
        elif dataset == "synth-nord" and variant == "noalign" and (dataset, model) in default:
            good = default[(dataset, model)] - value >= 0.5
            failed += not good
            note = "alignment gains {:.3f}".format(default[(dataset, model)] - value)
        method = "no-align" if variant == "noalign" else "GRP+RA" if grp else "STA-VPR"
        print("[demo] {:<12}{:<10}{:<10}{:8.3f}{:8.3f}{:+8.3f}  {:<8}{}".format(
            dataset, model, method, value, paper, value - paper, device, note))
    if not default:
        print("[demo] baseline only, no pass criterion")
        return 0
    print("[demo] cpu: the authors' CPU version of the matching; gpu: their GPU version with one repair")
    print("[demo] (the released GPU version gave 0.177 on synth-Nord with DenseNet on a small GPU)")
    print("[demo] {} of the 12 STA-VPR cells of Table IV evaluated".format(len(default)))
    print("[demo] RESULT: " + ("FAIL" if failed else "PASS"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
