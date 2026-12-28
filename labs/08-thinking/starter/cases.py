# Same as solution/cases.py: nothing to write in this file.
"""30 hand-checked answer pairs for the verifier: (prediction, gold, should they match?).

I wrote the expected result for each by hand, before running the verifier. The first 20 are
pairs that plain string matching gets wrong (same value, different spelling) or equal-looking
strings that are different answers; the rest are plain.
"""

CASES: list[tuple[str, str, bool]] = [
    # the same value, spelled differently: string matching says no, the verifier says yes
    ("1/2", "0.5", True),
    ("\\frac{1}{2}", "0.5", True),
    ("\\dfrac{3}{4}", "0.75", True),
    ("\\frac{7}{2}", "3.5", True),
    ("5 cm", "5", True),
    ("18 dollars", "18", True),
    ("\\$18", "18", True),
    ("1,000", "1000", True),
    ("x = 3", "3", True),
    ("2\\sqrt{3}", "\\sqrt{12}", True),
    ("\\pi/2", "\\frac{\\pi}{2}", True),
    ("3x+2", "2+3x", True),
    ("x^2+1", "1+x^2", True),
    ("10.0", "10", True),
    ("90^\\circ", "90", True),
    ("50\\%", "50", True),
    ("\\text{(C)}", "C", True),
    ("(1, 2)", "(1,2)", True),
    ("\\frac{\\sqrt{2}}{2}", "\\frac{1}{\\sqrt{2}}", True),
    ("0.25", "\\frac14", True),
    # different answers that a careless check might accept
    ("0.33", "\\frac{1}{3}", False),
    ("12", "21", False),
    ("-3", "3", False),
    ("3x+2", "3x+3", False),
    ("(2,1)", "(1,2)", False),
    ("(1, 2)", "[1,2]", False),
    ("\\frac{1}{2}", "\\frac{1}{3}", False),
    ("12 cm", "13", False),
    ("1000", "100", False),
    ("(A)", "B", False),
]
