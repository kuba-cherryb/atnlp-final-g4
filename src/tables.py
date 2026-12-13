"""Print a results CSV as a Markdown table (README) or a LaTeX table (report).

    python -m src.tables results/qa_val.csv
    python -m src.tables results/qa_val.csv --columns model condition EM F1
    python -m src.tables results/qa_val.csv --latex
"""
import argparse
import csv


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_number(value):
    try:
        float(value)
        return True
    except ValueError:
        return False


def markdown(rows, columns):
    lines = ["| " + " | ".join(columns) + " |",
             "|" + "---|" * len(columns)]
    for r in rows:
        lines.append("| " + " | ".join(r[c] for c in columns) + " |")
    return "\n".join(lines)


def latex(rows, columns):
    """booktabs tabular; numeric columns right-aligned, underscores escaped."""
    esc = lambda s: s.replace("_", r"\_")
    align = "".join("r" if all(is_number(r[c]) for r in rows) else "l" for c in columns)
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(esc(c) for c in columns) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(" & ".join(esc(r[c]) for c in columns) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--columns", nargs="+", help="columns to show, in this order (default: all)")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    rows = read_csv(a.csv)
    columns = a.columns or list(rows[0])
    print(latex(rows, columns) if a.latex else markdown(rows, columns))