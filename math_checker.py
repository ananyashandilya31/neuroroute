"""Math check: zero-cost arithmetic with a safe expression evaluator.

Two uses:
1. local_math_answer(): if the whole prompt is plain arithmetic ("What is 17 times 23?"),
   answer it here. No model call, no cost, exact.
2. find_wrong_equations(): scan a model's answer for equations like "17 x 20 = 350"
   and report the ones that are wrong, so the gateway can escalate.
Only plain numbers and + - * / // % ** are allowed. Nothing else is ever evaluated.
"""
import ast
import math
import operator
import re

MAX_EXPR_CHARS = 200
MAX_RESULT_DIGITS = 300   # refuse powers that would make huge numbers

_BIN = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UN = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _ev(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
        a, b = _ev(n.left), _ev(n.right)
        if isinstance(n.op, ast.Pow):
            if abs(a) > 1 and abs(b) * math.log10(abs(a)) > MAX_RESULT_DIGITS:
                raise ValueError("power too large")
        return _BIN[type(n.op)](a, b)
    if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
        return _UN[type(n.op)](_ev(n.operand))
    raise ValueError("not plain arithmetic")


def safe_eval(expr):
    """Returns (value, tree) or raises. Never uses eval()."""
    if len(expr) > MAX_EXPR_CHARS:
        raise ValueError("too long")
    tree = ast.parse(expr.strip(), mode="eval")
    return _ev(tree.body), tree


def fmt(x):
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            raise ValueError("not a number")
        if x.is_integer() and abs(x) < 1e15:
            return str(int(x))
        return f"{x:.10g}"
    return str(x)


# ---------------------------------------------------------------- use 1: whole prompt
_LEAD = re.compile(
    r"^(?:please\s+)?(?:what\s+is|what's|whats|calculate|compute|evaluate|solve|find|"
    r"work\s+out|how\s+much\s+is|tell\s+me)\s+(?:the\s+(?:value|result|answer)\s+of\s+)?"
)
_WORDS = [
    (r"\bmultiplied\s+by\b", "*"),
    (r"\btimes\b", "*"),
    (r"\bdivided\s+by\b", "/"),
    (r"\bover\b", "/"),
    (r"\bplus\b", "+"),
    (r"\bminus\b", "-"),
    (r"\b(?:raised\s+)?to\s+the\s+power\s+of\b", "**"),
]


def to_expression(text):
    """Turn a plain-arithmetic prompt into an expression string, or None."""
    t = text.strip().lower()
    had_lead = bool(_LEAD.match(t))
    t = _LEAD.sub("", t, count=1)
    t = re.sub(r"[\s=?.!]+$", "", t)                      # trailing = ? . !
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)         # 1,000 -> 1000
    for pat, rep in _WORDS:
        t = re.sub(pat, rep, t)
    t = t.replace("\u00d7", "*").replace("\u00f7", "/").replace("\u2212", "-").replace("^", "**")
    t = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", t)           # 17 x 23
    if not re.fullmatch(r"[\d\s+\-*/().]+", t):
        return None
    if not had_lead and not re.search(r"[*/+]", t):       # a bare "2020-2021" is not a question
        return None
    return t


def solve_prompt(text):
    """If `text` is plain arithmetic, returns 'expression = result', else None."""
    expr = to_expression(text)
    if not expr:
        return None
    try:
        value, tree = safe_eval(expr)
        if not any(isinstance(x, ast.BinOp) for x in ast.walk(tree)):
            return None
        pretty = ast.unparse(tree.body).replace(" * ", " \u00d7 ").replace(" / ", " \u00f7 ")
        return f"{pretty} = {fmt(value)}"
    except Exception:
        return None


def local_math_answer(messages):
    """Only for a single, plain user question. Anything else goes to the models."""
    rest = [m for m in messages if isinstance(m, dict) and m.get("role") != "system"]
    if len(rest) != 1 or rest[0].get("role") != "user":
        return None
    content = rest[0].get("content")
    if not isinstance(content, str):
        return None
    return solve_prompt(content)


# ---------------------------------------------------------------- use 2: check a model's answer
# Matches "<expression> = " and looks ahead at the number after it WITHOUT using it up,
# so chains like "10 + 20 + 40 = 70" are not cut in half.
_EQ = re.compile(
    r"([0-9$\u20b9\u20ac\u00a3.,()+\-*/\u00d7\u00f7^x\u2212\s]+?)\s*=\s*[*$\u20b9\u20ac\u00a3\s]*"
    r"(?=(-?\d[\d,]*(?:\.\d+)?))"
)


def _clean_left(s):
    s = re.sub(r"[$\u20b9\u20ac\u00a3]", "", s)
    s = s.strip(" ,.;:*\n\t")
    s = re.sub(r"^\d+[.)]\s+", "", s)                      # list numbers like "1. "
    s = s.replace("\u00d7", "*").replace("\u00f7", "/").replace("\u2212", "-").replace("^", "**")
    s = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    return s


def find_wrong_equations(text):
    """Returns a list of equations in `text` whose stated result is wrong.
    When in doubt it stays quiet: a missed error is cheaper than a false alarm."""
    text = text or ""
    wrong = []
    for m in _EQ.finditer(text):
        raw = m.group(1)

        # the result is really the start of a longer calculation ("= 156 / 3 = 52"), or a percent
        if re.match(r"\s*(?:[+\-*/\u00d7\u00f7^=%]|x\s*\d)", text[m.end(2):]):
            continue

        # we caught only the tail of something like "n + 3 = 18" or "a2 * 3 = 9"
        first = m.start(1) + (len(raw) - len(raw.lstrip()))
        if first > 0 and (text[first - 1].isalnum() or text[first - 1] == "_"):
            continue

        left = _clean_left(raw)
        if not left or left[0] in "+-*/^":                  # starts mid-expression
            continue
        try:
            value, tree = safe_eval(left)
        except Exception:
            continue                                        # can't check it, so don't judge it
        if not any(isinstance(x, ast.BinOp) for x in ast.walk(tree)):
            continue

        stated_text = m.group(2).replace(",", "")
        try:
            stated = float(stated_text)
        except ValueError:
            continue
        decimals = len(stated_text.split(".")[1]) if "." in stated_text else 0
        tolerance = max(0.5 * 10 ** (-decimals) * 1.0001, abs(value) * 1e-9)
        if abs(float(value) - stated) > tolerance:
            wrong.append(
                {"equation": ast.unparse(tree.body), "stated": stated_text, "correct": fmt(value)}
            )
    return wrong