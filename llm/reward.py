"""GSM8K verifier. Only an explicit, final numeric box can earn credit."""
import re
from fractions import Fraction

_DIGITS = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
_NUMBER = re.compile(rf"(?P<sign>[+-]?)(?P<num>{_DIGITS}(?:\.[0-9]+)?|\.[0-9]+)(?:/(?P<den>[0-9]+))?")
_FRAC = re.compile(r"([+-]?)\\(?:d?frac|tfrac)\{([+-]?[0-9]+)\}\{([0-9]+)\}")


def last_boxed(text: str):
    """Extract a balanced final box. Reject dangling answers and trailing prose."""
    start = text.rfind(r"\boxed")
    if start == -1:
        return None
    match = re.match(r"\\boxed\s*\{", text[start:])
    if not match:
        return None
    i = start + match.end()
    depth = 1
    for j in range(i, len(text)):
        depth += (text[j] == "{") - (text[j] == "}")
        if not depth:
            suffix = text[j + 1:]
            if not re.fullmatch(r"(?:\s|\$|\\[\])]|[.。])*", suffix):
                return None
            return text[i:j]
    return None


def to_number(s):
    """One exact number. A percent sign denotes percentage points, not division."""
    if not s or len(s) > 256:
        return None
    s = s.strip().replace("−", "-")
    # Permit a simple unit only at the end, never arbitrary LaTeX expressions.
    s = re.sub(r"(?:\\[,! ]\s*)?\\(?:text|mathrm)\{[a-zA-Z ]+\}\s*$", "", s).strip()
    s = re.sub(r"^(?:\\?\$)\s*", "", s)
    s = re.sub(r"\s*\\?%$", "", s).strip()
    frac = _FRAC.fullmatch(s)
    if frac:
        sign, num, den = frac.groups()
        if sign and num.startswith(("+", "-")):
            return None
        s = sign + num + "/" + den
    m = _NUMBER.fullmatch(s)
    if not m:
        return None
    den = int(m["den"] or "1")
    return Fraction(m["sign"] + m["num"].replace(",", "")) / den if den else None


def gold_answer(solution: str) -> Fraction:
    prefix, mark, value = solution.rpartition("####")
    answer = to_number(value)
    if not mark or answer is None:
        raise ValueError("missing or malformed GSM8K reference")
    return answer


def reward(completion: str, gold: Fraction) -> float:
    return float(to_number(last_boxed(completion)) == gold)
