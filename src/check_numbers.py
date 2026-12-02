"""Fail if the paper states a result that was typed by hand instead of produced by analyze.py.

    usage: python -I src/check_numbers.py paper/main.tex

Every result in the paper must reach it as a macro from paper/numbers.tex (\\nName), a table
written by analyze.py (\\input{...}) or a figure. This script removes those, along with
citations, references and learning rates written as a\\times10^{b}, and then looks for numbers
that look like results: decimals (3.78), percentages (28\\%) and token or parameter counts
(60.7M). Each one must be a setting from the list below, matched together with a word on the
same line (or the line before or after, since sentences wrap) that says which setting it
is. Anything else is reported and the exit code is 1.
"""
import re
import sys

# (number as written, a word that must be on the same or a neighbouring line, why it may be typed)
SETTINGS = [
    ("0.9", "beta", "AdamW beta_1, a setting"),
    ("0.95", "beta", "AdamW beta_2, a setting"),
    ("0.1", "weight", "weight decay, a setting"),
    ("1.0", "clipping", "gradient clipping, a setting"),
    ("10\\%", "decay", "cosine decay floor, a setting"),
    ("10\\%", "parameters", "a cited paper's result, not ours"),
    ("0.8\\%", "hash", "share of titles held out, a setting"),
    ("25\\%", "13-token", "near-copy filter threshold, a setting"),
    ("25\\%", "replay", "replay share, a setting"),
    ("25\\%", "micro-batches", "replay share, a setting"),
    ("25\\%", "pretraining data", "replay share, a setting"),
    ("25\\%", "FineWeb-Edu data", "replay share, a setting"),
    ("25\\%", "each batch", "replay share, a setting"),
    ("25\\%", "evenly", "arithmetic: one quarter of each month"),
    ("1B", "token", "pretraining length, a setting"),
    ("10M", "validation", "FineWeb-Edu held-out size, a setting"),
    ("200M", "rate", "rate-check length, a setting"),
    ("200M", "tokens", "rate-check length, a setting"),
    ("50M", "per month", "continual tokens per month, a setting"),
]

STRIP = [
    r"\\n[A-Z][A-Za-z]*(\{\})?",              # analyze.py macros
    r"\\(cite[pt]?|ref|label|input|url)\{[^}]*\}",
    r"\\includegraphics(\[[^]]*\])?\{[^}]*\}",
    r"\d+(\.\d+)?\\times10\^\{-?\d+\}",       # learning rates such as 2.4\times10^{-3}
    r"10\^\{-?\d+\}", r"2\^\{\d+\}",
]
NUMBER = re.compile(r"(?<![\w.])(\d+\.\d+\\%|\d+\\%|\d+\.\d+[MB]\b|\d+[MB]\b|\d+\.\d+)")


def main():
    text = open(sys.argv[1]).read()
    start, end = text.index("\\begin{document}"), text.index("\\end{document}")
    bad = []
    lines = [re.sub(r"(?<!\\)%.*", "", l) for l in text[:end].splitlines()]
    first = text[:start].count("\n") + 1
    for i in range(first, len(lines)):
        no, line = i + 1, lines[i]
        context = " ".join(lines[max(i - 1, 0):i + 2])
        for pat in STRIP:
            line = re.sub(pat, " ", line)
        for m in NUMBER.finditer(line):
            tok = m.group(1)
            if not any(tok == n and word in context for n, word, _ in SETTINGS):
                bad.append((no, tok, line.strip()))
    for no, tok, line in bad:
        print(f"{sys.argv[1]}:{no}: hand-typed number {tok!r}: {line}")
    if bad:
        print(f"{len(bad)} number(s) not produced by analyze.py; add them as macros there "
              "(or, if one is a setting, to SETTINGS here with the reason).")
        sys.exit(1)
    print("check_numbers: every result in the text comes from analyze.py")


if __name__ == "__main__":
    main()
