import base64, pathlib, re

def b64_image(path: str) -> str:
    return base64.b64encode(pathlib.Path(path).read_bytes()).decode()

def _normalize_ops(s: str) -> str:
    return (s.replace("×", "*")
             .replace("x", "*")
             .replace("÷", "/")
             .replace("–", "-")
             .replace("—", "-"))

def solve_task(task_text: str):
    """
    Ermittelt die gesuchte Zahl bei Aufgaben wie:
      6 + _ = 19  -> 13
      _ + 5 = 12  -> 7
      12 - 5 = _  -> 7
      _ - 5 = 7   -> 12
      3 * _ = 21  -> 7
      _ * 3 = 21  -> 7
      21 / 3 = _  -> 7
      _ / 3 = 7   -> 21
    Gibt int oder None zurück.
    """
    s = _normalize_ops(task_text)
    s = re.sub(r"\s+", " ", s).strip()

    # Form: A op _ = C
    m = re.match(r"^(\d+)\s*([+\-*/])\s*_+\s*=\s*(\d+)$", s)
    if m:
        A, op, C = int(m.group(1)), m.group(2), int(m.group(3))
        if op == "+": return C - A
        if op == "-": return A - C
        if op == "*": return C // A if A != 0 and C % A == 0 else None
        if op == "/": return A / C if C != 0 and A % C == 0 else None

    # Form: _ op B = C
    m = re.match(r"^_+\s*([+\-*/])\s*(\d+)\s*=\s*(\d+)$", s)
    if m:
        op, B, C = m.group(1), int(m.group(2)), int(m.group(3))
        if op == "+": return C - B
        if op == "-": return C + B
        if op == "*": return C // B if B != 0 and C % B == 0 else None
        if op == "/": return C * B

    # Form: A op B = _
    m = re.match(r"^(\d+)\s*([+\-*/])\s*(\d+)\s*=\s*_+$", s)
    if m:
        A, op, B = int(m.group(1)), m.group(2), int(m.group(3))
        if op == "+": return A + B
        if op == "-": return A - B
        if op == "*": return A * B
        if op == "/": return A / B if B != 0 and A % B == 0 else None

    return None

def answer_is_correct(task_text: str, answer: str) -> bool:
    try:
        expected = solve_task(task_text)
        if expected is None:
            return False
        return int(answer) == int(expected)
    except Exception:
        return False
