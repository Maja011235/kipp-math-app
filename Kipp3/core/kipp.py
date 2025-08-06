# /content/drive/MyDrive/Kipp3/core/kipp.py

import time, torch, re, random
from core.llm import get_model
from core.image_to_task_nojson import extract_tasks_from_sheet_nojson
from core.prompts import build_instruction_for_task, build_hint_prompt
from core.utils import answer_is_correct, solve_task
from core.prompts import build_chat_prompt, build_strategy_prompt

# ------------------------------------------------------------
# STRATEGY_ORDER (Import + Fallback)
# ------------------------------------------------------------
try:
    from core.prompts import STRATEGY_ORDER as _STRATEGY_ORDER
except Exception:
    _STRATEGY_ORDER = {
        "add": ["chunking", "kinaesthetic", "reframe_sub", "pattern"],
        "sub": ["reframe_sub", "chunking", "kinaesthetic", "pattern"],
        "any": ["chunking", "kinaesthetic", "reframe_sub", "pattern"],
    }

# Emoji selection for tasks
TASK_EMOJIS = ["🍎","🍌","🍇","🍉","🍓","🥕","🧸","🎈","🍪","🧃","🥨","🍍","🍒","🥝","🫐"]
EMOJI_NAMES = {
    "🍎": "apples","🍌": "bananas","🍇": "grapes","🍉": "watermelons","🍓": "strawberries",
    "🥕": "carrots","🧸": "teddies","🎈": "balloons","🍪": "cookies","🧃": "juices",
    "🥨": "pretzels","🍍": "pineapples","🍒": "cherries","🥝": "kiwis","🫐": "blueberries",
}

# Regex and blocked phrases
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff]|[\u2600-\u27BF]")
BLOCKED_PATTERNS = [
    "hello","hi","hey","good day","dear","i am","we are","my name",
    "your capybara","kipp","capybara","learning monster",
    "wow","lots of","so many","you can do it","great","awesome","fantastic"
]

def _clean_output(text: str, name: str | None) -> str:
    """
    Cleans the LLM's output:
    - Removes emojis and banned phrases.
    - Strips unnecessary greetings and fluff.
    - Keeps up to 3 short, clean sentences.
    """
    text = EMOJI_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    cleaned = []
    for s in sentences:
        low = s.lower()
        if any(p in low for p in BLOCKED_PATTERNS):
            continue
        if s.strip():
            cleaned.append(s.strip())
    if not cleaned:
        cleaned = ["Start with the known number.", "Tell me what confuses you."]
    if name:
        first = cleaned[0]
        if re.match(rf"^{re.escape(name)}\s*,", first, flags=re.I):
            first = re.sub(rf"^{re.escape(name)}\s*,\s*", "", first, flags=re.I).strip()
            cleaned[0] = first
    cleaned = cleaned[:3]
    return " ".join(cleaned).strip()

def _emoji_for_task(task: dict) -> str:
    """Returns the emoji for a given task."""
    return task.get("emoji") or "🍎"

def _emoji_name_for_task(task: dict) -> str:
    """Returns the word label for a task's emoji."""
    em = task.get("emoji")
    return EMOJI_NAMES.get(em, "things") if em else "things"

def _prefer_emojis(text: str, emoji: str, emoji_name: str) -> str:
    """Replaces generic words like 'things' with the chosen emoji name."""
    return re.sub(r"\b(things|stuff)\b", emoji_name, str(text or ""), flags=re.I)

def _redact_answer(text: str, task_text: str) -> str:
    """Removes any occurrence of the correct solution from the LLM's response."""
    expected = solve_task(task_text)
    if expected is None: return text
    patterns = [rf"\b{expected}\b", rf"=\s*{expected}\b", rf"is\s*{expected}\b",
                rf"equals\s*{expected}\b", rf"answer\s*(?:is|=)\s*{expected}\b",
                rf"solution\s*(?:is|=)\s*{expected}\b"]
    out = []
    for line in text.splitlines():
        if not any(re.search(pat, line, flags=re.I) for pat in patterns):
            out.append(line)
    return "\n".join(out).strip()

def _strip_problem_repeats(text: str, task_text: str, symbol_line: str) -> str:
    """
    Removes repeated mentions of the problem or visual line from the LLM's response.
    Also strips filler phrases like 'okay, let's look'.
    """
    t = text
    if symbol_line:
        t = "\n".join([ln for ln in t.splitlines() if re.sub(r"\s+", "", ln) != symbol_line.replace(" ", "")])
    core_pat = re.sub(r"_+", r".{0,4}", re.escape(task_text))
    try:
        t = "\n".join([ln for ln in t.splitlines() if not re.search(core_pat, ln, flags=re.I)])
    except re.error:
        pass
    t = re.sub(r"^\s*(okay|no problem|hmm|let's|we want)\b.*?\n", "", t, flags=re.I)
    return t.strip()

def _detect_task_kind(task_text: str) -> str:
    """Determines whether a task is addition, subtraction, or generic."""
    s = task_text.replace(" ", "").lower()
    if "+" in s: return "add"
    if "-" in s: return "sub"
    low = task_text.lower()
    if any(w in low for w in ["add","plus","together"]): return "add"
    if any(w in low for w in ["take away","missing","to","minus"]): return "sub"
    return "any"

def _strategy_sequence_for(kind: str) -> list[str]:
    """Gets the sequence of strategies for a given problem type."""
    return _STRATEGY_ORDER.get(kind, _STRATEGY_ORDER["any"])[:]

def _next_strategy(seq: list[str], pos: int) -> str:
    """Fetches the next strategy in the list."""
    return seq[min(pos + 1, len(seq) - 1)]

# Helper functions for deterministic "chunking" guidance
def _extract_start_target(task_text: str):
    """
    Extracts the start and target numbers from a simple addition problem.
    Example: '6 + _ = 19' -> (6, 19)
    """
    s = task_text.replace(" ", "")
    m = re.match(r"^(\d+)\+[_?]=(\d+)$", s)
    if m: return int(m.group(1)), int(m.group(2))
    m2 = re.match(r"^(\d+)\+([xX_?]+)=(\d+)$", s)
    if m2: return int(m2.group(1)), int(m2.group(3))
    return None, None

def _chunking_step_text(start: int, target: int, thing: str) -> str:
    """
    Creates a simple, step-by-step "chunking" explanation for the child.
    """
    to_ten = max(0, 10 - start)
    if target <= 10:
        return (f"I know this is tricky, but let's do it slowly. "
                f"From {start} to {target} {thing}, how many steps is that? "
                f"Can you count it out loud?")
    return (f"I know this is tricky, but let's do it slowly. "
            f"First to ten: from {start} {thing} to 10, how many are missing? "
            f"Then keep counting from 10 up to {target}. Can you count it out loud?")

def _motivate_line(name: str | None) -> str:
    """Creates a motivational opening line for the child."""
    return f"Ready, {name}? Let’s go." if name else "Let’s go."

# =============================== KippTutor ===============================
class KippTutor:
    def __init__(self, image_path: str, child_name: str | None = "", timeout_sec: int = 300):
        self.child_name = (child_name or "").strip()
        data = extract_tasks_from_sheet_nojson(image_path)
        raw_tasks = data.get("tasks", [])
        if not raw_tasks:
            raise ValueError("❌ No tasks detected!")
        self.tasks = []
        for t in raw_tasks:
            q = t["question"]
            emoji = random.choice(TASK_EMOJIS)
            emoji_name = EMOJI_NAMES.get(emoji, "things")
            nums = [int(tok) for tok in q.split() if tok.isdigit()]
            symbol_line = q
            if nums:
                for n in sorted(nums, reverse=True):
                    symbol_line = symbol_line.replace(str(n), emoji * n)
            kind = _detect_task_kind(q)
            seq = _strategy_sequence_for(kind)
            self.tasks.append({
                "question": q, "solved": False, "emoji": emoji, "emoji_name": emoji_name,
                "symbol_line": symbol_line.replace("_", "?"), "attempts": 0,
                "last_answer": "", "task_kind": kind, "strategy_seq": seq,
                "strategy_pos": 0, "questions_count": 0,
            })
        self.idx = 0
        self.timeout = timeout_sec
        self.start_time = None
        self.solved = False
        self.model, self.tok = get_model()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _cur_strategy(self) -> str:
        t = self.tasks[self.idx]
        pos = max(0, min(int(t.get("strategy_pos", 0)), len(t.get("strategy_seq", [])) - 1))
        return t.get("strategy_seq", ["chunking","kinaesthetic","reframe_sub","pattern"])[pos]

    def _next_strategy_name(self) -> str:
        t = self.tasks[self.idx]
        pos = int(t.get("strategy_pos", 0))
        seq = t.get("strategy_seq", ["chunking","kinaesthetic","reframe_sub","pattern"])
        return seq[min(pos + 1, len(seq)-1)]

    def _advance_strategy(self):
        t = self.tasks[self.idx]
        pos = int(t.get("strategy_pos", 0))
        if pos < len(t.get("strategy_seq", [])) - 1:
            t["strategy_pos"] = pos + 1
        t["questions_count"] = 0

    def _now(self):
        return time.time()

    def _time_left(self):
        return self.timeout - (self._now() - (self.start_time or self._now()))

    def get_symbol_line(self) -> str:
        return self.tasks[self.idx]["symbol_line"] if self.idx < len(self.tasks) else ""

    def _gen_text(self, prompt: str, max_new_tokens: int = 128) -> str:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        packaged = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.device)
        input_len = packaged["input_ids"].shape[1]
        out = self.model.generate(**packaged, max_new_tokens=max_new_tokens)
        return self.tok.decode(out[0][input_len:], skip_special_tokens=True).strip()

    # --- First Output ---
    def present_next_task(self, max_new_tokens: int = 128) -> str:
        if self.idx >= len(self.tasks):
            return "<div class='bubble'>🎉 All tasks completed! Great job!</div>"
        task = self.tasks[self.idx]
        task["questions_count"] = 0
        head = _motivate_line(self.child_name)
        instruction = build_instruction_for_task(
            task_text=task["question"], emoji=task["emoji"], emoji_name=task["emoji_name"],
            symbol_line=task["symbol_line"], child_name=self.child_name,
            canonical_equation=task["question"], strategy_name=self._cur_strategy(),
            next_strategy=self._next_strategy_name(), progress_summary="", step_index=1,
        )
        raw_text = self._gen_text(instruction, max_new_tokens=max_new_tokens)
        cleaned = _clean_output(raw_text, self.child_name)
        if not cleaned.endswith("?"):
            cleaned += "?"
        first_line = f"{head} {cleaned}".strip()
        html = f"<div class='bubble'>{first_line}</div>"
        self.start_time = self._now()
        self.solved = False
        return html

    # --- Chat (Follow-up responses) ---
    def chat_reply(self, user_message: str, max_new_tokens: int = 220) -> str:
        if not user_message.strip():
            return "Tell me briefly what confuses you – we'll figure it out together."
        task = self.tasks[self.idx] if (0 <= self.idx < len(self.tasks)) else {}
        task_text, symbol_line = task.get("question", ""), task.get("symbol_line", "")
        emoji, emoji_name = _emoji_for_task(task), _emoji_name_for_task(task)
        task["questions_count"] = int(task.get("questions_count", 0)) + 1

        msg_low = user_message.lower()
        smalltalk_triggers = ["what's your name", "do you like", "who are you", "what is your", "do you have "]
        if any(t in msg_low for t in smalltalk_triggers):
            return f"Sounds interesting – I'll tell you later. Let's finish these {emoji_name} first."

        kinesthetic_triggers = ["jump","clap","move","step","walk","hop","block","stones","place dots"]
        preferred_kind = "kinaesthetic" if any(w in msg_low for w in kinesthetic_triggers) else None
        switched_notice = ""
        if task["questions_count"] >= 3:
            self._advance_strategy()
            switched_notice = f"Let's try another idea: {self._cur_strategy()}."
        strategy_to_use = preferred_kind or self._cur_strategy()

        # --- Deterministic chunking response ---
        start, target = _extract_start_target(task_text)
        if strategy_to_use == "chunking" and start is not None and target is not None:
            out = _chunking_step_text(start, target, emoji_name)
            if switched_notice:
                out = f"{switched_notice} {out}"
            return out.strip()

        # --- Generative fallback ---
        prompt = (build_strategy_prompt(kind=strategy_to_use, task_text=task_text,
                  symbol_line="", child_name=self.child_name, last_answer="")
                  + "\n\nIMPORTANT:\n"
                  f"- Use the word '{emoji_name}'. No emojis.\n"
                  "- No greetings, no alternative tasks.\n"
                  "- DO NOT reveal the final answer.\n"
                  "- Provide exactly ONE small next step + a follow-up question.\n"
                  f"\nThe child says: {user_message}\nRespond briefly, kindly, and only with the next mini-step.")
        raw = self._gen_text(prompt, max_new_tokens=max_new_tokens)
        raw = _prefer_emojis(_redact_answer(_strip_problem_repeats(raw, task_text, symbol_line), task_text), emoji, emoji_name)
        if switched_notice:
            raw = f"{switched_notice}\n{raw}"
        return raw.strip()

    # --- Submit answer ---
    def submit_answer(self, answer: str):
        if self.idx >= len(self.tasks):
            return ("All tasks completed.", "")
        task = self.tasks[self.idx]
        task_text = task["question"]
        task["last_answer"] = answer
        if answer_is_correct(task_text, answer):
            task["solved"], task["attempts"], task["questions_count"] = True, 0, 0
            feedback = "Correct! On to the next task."
            self._advance()
            return (feedback, self.present_next_task())
        else:
            task["attempts"] = int(task.get("attempts", 0)) + 1
            prompt = (build_strategy_prompt(kind=self._cur_strategy(), task_text=task_text,
                      symbol_line="", child_name=self.child_name, last_answer=answer)
                      + "\n\nIMPORTANT:\n- Do NOT repeat the task.\n- DO NOT reveal the final answer.\n"
                      "- Provide exactly ONE small next step + a follow-up question.\n- Speak with empathy.")
            raw = self._gen_text(prompt, max_new_tokens=200)
            raw = _prefer_emojis(
                _redact_answer(_strip_problem_repeats(raw, task_text, task.get("symbol_line","")), task_text),
                task.get("emoji",""), task.get("emoji_name","things")
            )
            return (raw.strip(), "")

    def tick(self):
        if self.solved or self.idx >= len(self.tasks):
            return ""
        if self._time_left() <= 0:
            self._advance()
            return "Time's up – moving on.\n" + self.present_next_task()
        return ""

    def _advance(self):
        self.solved, self.idx = True, self.idx + 1

