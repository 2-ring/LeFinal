"""Recalculate paper tables from published rates or score independent physical trials."""
import argparse
import csv
from pathlib import Path

TASKS = [
    ("Red tape, center", "Clear bin, left", "Seen"),
    ("Purple cube, left", "Green plate, right", "Seen"),
    ("Blue tape, center", "Clear bin, left", "Novel object"),
    ("Purple cube, left", "Green plate, center", "Novel target position"),
    ("Red tape, diagonal left", "Green plate, right", "Novel object position"),
    ("Red tape and purple cube, center", "Clear bin, left", "Distractor object"),
]
# Published percentages, in task order. No individual trial outcomes are inferred.
TABLE1 = {
    "Base": (0, 0, 0, 0, 0, 0),
    "FT-1": (80, 0, 0, 0, 0, 0),
    "FT-2": (20, 0, 20, 0, 0, 0),
    "FT-3": (60, 0, 0, 40, 40, 0),
}
TABLE3 = {
    "Harness": (80, 0, 80, 0, 80, 60),
    "Human FT + harness": (60, 20, 60, 0, 60, 60),
    "Astra FT + harness": (80, 20, 100, 0, 100, 40),
}
# Sections 4.2 and 4.3 report only the overall rates of these controls.
CONTROLS = {"Direct Astra": 0, "Corrective prompts": 0}
TRIALS = 5


def groups(rates):
    return sum(rates[:2]) / 2, sum(rates[2:]) / 4, sum(rates) / 6


def score(path):
    """Reject duplicate, malformed or incomplete sets rather than treating missing trials as failures."""
    methods = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"method", "task", "trial", "success"}.issubset(reader.fieldnames or []):
            raise ValueError("Expected method,task,trial,success columns")
        for row in reader:
            name = row["method"]
            if name not in TABLE1 | TABLE3 | CONTROLS:
                raise ValueError(f"Unknown method {name!r}")
            task, trial = int(row["task"]), int(row["trial"])
            if not (1 <= task <= 6 and 1 <= trial <= TRIALS and row["success"] in ("0", "1")):
                raise ValueError(f"Invalid record on line {reader.line_num}")
            trials = methods.setdefault(name, {})
            if (task, trial) in trials:
                raise ValueError(f"Duplicate {name} task {task} trial {trial}")
            trials[task, trial] = int(row["success"])
    if not methods or any(len(t) != 6 * TRIALS for t in methods.values()):
        raise ValueError("Each submitted method requires six tasks with five trials each")
    return {name: tuple(100 * sum(t[i, j] for j in range(1, TRIALS + 1)) / TRIALS
                        for i in range(1, 7)) for name, t in methods.items()}


def results(title, rates):
    print(f"\n## {title} (%)\n")
    print("| Task | " + " | ".join(rates) + " |")
    print("| --- |" + " ---: |" * len(rates))
    for i, label in enumerate(["1", "2", "3", "4", "5", "6", "Seen", "Unseen", "Overall"]):
        cells = [f"{(*r, *groups(r))[i]:.1f}".removesuffix(".0") for r in rates.values()]
        print(f"| {label} | " + " | ".join(cells) + " |")


def figure(path, rates):
    """Write the grouped success-rate chart as a standalone vector graphic."""
    colors = ["#375776", "#138271", "#bb5c26", "#75539f"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 390" width="780" height="390">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial, sans-serif" font-size="14" fill="#182c40">',
           '<text x="24" y="32" font-size="19" font-weight="bold">Task success (%)</text>']
    for tick in range(0, 101, 20):
        y = 338 - tick * 2.8
        svg.append(f'<path d="M56 {y}H752" stroke="#d7e0e5"/><text x="18" y="{y+5}">{tick}</text>')
    for i, label in enumerate(("Seen", "Unseen", "Overall")):
        svg.append(f'<text x="{172+i*232}" y="370" text-anchor="middle">{label}</text>')
    for j, (method, color) in enumerate(zip(TABLE1, colors)):
        svg.append(f'<rect x="{342+j*104}" y="20" width="14" height="14" fill="{color}"/>'
                   f'<text x="{363+j*104}" y="32">{method}</text>')
        for i, value in enumerate(groups(rates[method])):
            x, h = 92 + i * 232 + j * 42, value * 2.8
            svg.append(f'<rect x="{x}" y="{338-h}" width="34" height="{h}" fill="{color}"/>'
                       f'<text x="{x+17}" y="{330-h}" text-anchor="middle">{value:.1f}</text>')
    path.write_text("\n".join(svg + ["</g></svg>"]), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, help="Score a separate CSV instead of published rates")
    parser.add_argument("--figure", type=Path, help="Write Figure 1 as SVG (requires all four Table 1 methods)")
    args = parser.parse_args()
    if args.trials:
        rates = score(args.trials)
        results("Independent trials", rates)
    else:
        rates = TABLE1
        print("# Professor Astra · published results")
        results("Table 1 · MolmoAct2", TABLE1)
        print("\n## Table 2 · Benchmark\n\n| Task | Object | Target | Variation |\n| --- | --- | --- | --- |")
        for i, row in enumerate(TASKS, 1):
            print(f"| {i} | " + " | ".join(row) + " |")
        results("Table 3 · Astra harness", TABLE3)
        for name, rate in CONTROLS.items():
            print(f"\n{name} overall success {rate}%")
    if args.figure:
        if not TABLE1.keys() <= rates.keys():
            parser.error("Figure 1 requires Base, FT-1, FT-2 and FT-3")
        figure(args.figure, rates)


if __name__ == "__main__":
    main()
