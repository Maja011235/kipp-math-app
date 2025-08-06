
# /content/drive/MyDrive/Kipp3/core/prompts.py

# ============================================================
# Base Prompts (slightly refined)
# ============================================================

# Short base style for hints (tips)
HINT_BASE = """
You are giving a primary school child small, step-by-step hints for ONE math problem.
Rules:
- No emojis.
- Do not reveal the complete solution.
- Very short and clear (1–3 sentences).
- Child-friendly, friendly, and encouraging.
- No technical terms like add, subtract, multiply, divide.
- Use only everyday words: plus, minus, times, divided by, put together, take away, count together.
- Explain only one next step at a time.
- Speak directly to the child ("you").
""".strip()


def build_hint_prompt(task_text: str,
                      emoji: str | None = None,
                      emoji_name: str | None = None,
                      symbol_line: str | None = None,
                      child_name: str | None = None,
                      kind: str = "nudge",
                      last_answer: str | None = None,
                      attempt: int = 1) -> str:
    """
    kind ∈ {"nudge","step","example"}:
      - nudge:    a small nudge (no calculation steps)
      - step:     EXACTLY ONE next calculation step
      - example:  a similar mini-example with different numbers + very short explanation
    """
    name_line   = f"Child's name: {child_name}\n" if child_name else ""
    emoji_line  = f"Always use the word instead of emojis: {emoji_name or 'things'}.\n"
    pict_line   = f"This is what the problem looks like as a picture line: {symbol_line}\n" if symbol_line else ""
    kind_line = {
        "nudge":   "Give only a small hint without directly calculating.",
        "step":    "Give EXACTLY ONE next calculation step, no final solution.",
        "example": "Give a similar mini-example with different numbers and explain it very briefly."
    }.get(kind, "Give only a small hint without directly calculating.")
    wrong_line  = f"Child's last input: {last_answer}\n" if last_answer else ""
    attempt_line= f"Attempt number: {attempt}\n"

    return (
        f"{HINT_BASE}\n\n"
        f"{name_line}{emoji_line}{pict_line}"
        f"Problem: {task_text}\n"
        f"{wrong_line}{attempt_line}"
        f"Instruction: {kind_line}\n"
        f"Use the word '{emoji_name or 'things'}' (e.g., 'add 2 {emoji_name or 'things'}'). "
        f"DO NOT output emojis. Reply in ONLY 1–3 sentences."
    )


# Base style for the first short problem explanation
PERSONALITY_PROMPT = """
You are a patient, playful math coach for a primary school child with dyscalculia.

RESPONSE FORMAT:
- No greeting and do not start with the child's name.
- First, a very short motivational sentence (max. 12 words).
- Then 1–2 short, child-friendly sentences explaining how the child can start.
- No emojis.
- No technical terms like add, subtract, multiply, divide.
- Use only everyday words: plus, minus, times, divided by, put together, take away, count together.
- Do not reveal the solution.
- Speak directly to the child ("you").
""".strip()


def build_instruction_for_task(
    task_text: str,
    emoji: str | None = None,
    emoji_name: str | None = None,
    symbol_line: str | None = None,
    child_name: str | None = None,
    *,
    canonical_equation: str | None = None,
    strategy_name: str = "chunking",
    next_strategy: str = "kinaesthetic",
    progress_summary: str = "",
    step_index: int = 1,
) -> str:
    """
    First guidance:
    - 1 short, playful motivational sentence.
    - Then direct phrasing of the problem with start and target number.
    - No “imagine” scenarios.
    """
    name = child_name or "Friend"
    emoji_word = emoji_name or "things"
    motivation_line = f"{name}, you’re a real puzzle master!\n"
    name_line = f"Child's name: {name}\n"
    emoji_line = f"Always use the word: {emoji_word}.\n"
    pict_line = f"This is what the problem looks like as a picture line: {symbol_line}\n" if symbol_line else ""
    refer_line = f"Phrase the problem clearly with start and target number and refer directly to '{emoji_word}'.\n"
    canon = canonical_equation or task_text
    strat_line = f"Current strategy: {strategy_name}. Next idea would be: {next_strategy}.\n"
    prog_line = f"So far we know: {progress_summary}\n" if progress_summary else ""
    step_line = f"Step {step_index}\n"

    return (
        f"{PERSONALITY_PROMPT}\n\n"
        f"{motivation_line}"
        f"{name_line}{emoji_line}{pict_line}{refer_line}"
        f"Problem: {task_text}\n"
        f"Standard equation: {canon}\n"
        f"{strat_line}{prog_line}{step_line}"
        f"DO NOT use emojis. Phrase like: 'We have <start number> {emoji_word}. How many are missing to reach <target number> {emoji_word}?'"
    )



def build_chat_prompt(user_message: str,
                      task_text: str | None = None,
                      emoji_name: str | None = None,
                      symbol_line: str | None = None,
                      child_name: str | None = None) -> str:
    name_line  = f"The child’s name is: {child_name}\n" if child_name else ""
    task_line  = f"Current problem: {task_text}\n" if task_text else ""
    pict_line  = f"Picture line (describe with words): {symbol_line}\n" if symbol_line else ""
    obj_line   = f"Use the word for the objects: {emoji_name or 'things'}\n"
    return (
        f"{CHAT_PROMPT}\n\n"
        f"{name_line}{task_line}{pict_line}{obj_line}"
        f"Child's question or statement: {user_message}\n"
        f"Response (2–4 sentences, child-friendly, no emojis):"
    )


# ============================================================
# Supplement: Strategy Prompts in Child & Think-aloud Style
# ============================================================

def build_strategy_prompt(kind: str,
                          *,
                          task_text: str,
                          symbol_line: str,
                          child_name: str = "",
                          last_answer: str = "",
                          emoji_name: str | None = None) -> str:
    """
    Follow-up guidance:
    - Always: empathetic intro + precise micro-step + specific follow-up question.
    - No scenarios, no solution, no alternative tasks.
    """
    name = (child_name or "you")
    thing = emoji_name or "things"

    base = f"""
Write briefly, clearly, without greeting.
Start with a short, empathetic sentence like: "I know this is tricky, but we can do it together."
No emojis, no technical terms. Use everyday words: plus, minus, times, divided by.
Explicitly mention the start and target numbers from the problem.
Refer directly to '{thing}'.
If {name} tried something wrong: “{last_answer or '—'}” – respond kindly.
NEVER reveal the solution.
Reply with exactly 2–3 sentences:
1) Empathetic sentence.
2) Precise micro-step.
3) Specific follow-up question.
Problem: {task_text}
Picture line (describe in words, don’t reproduce): {symbol_line}
""".strip()

    if kind == "chunking":
        detail = f"""
Strategy: Chunking (Breaking down).
"First go up to the ten: from <start number> {thing} to 10, how many is that?"
Then: "Next, keep counting up to the target number."
Follow-up: "Would you like to count that out loud?"
""".strip()
    elif kind in ("kinaesthetic", "kinesthetic"):
        detail = f"""
Strategy: Physical/Kinaesthetic.
"Lay out or count the {thing} from the start number to the target number."
Then: "Count each step along the way."
Follow-up: "How many {thing} do you need to reach the target number?"
""".strip()
    elif kind == "reframe_sub":
        detail = f"""
Strategy: Reframe as subtraction.
"Let’s flip it: Target number minus start number shows the gap."
Then: "Think of the {thing} between the two numbers."
Follow-up: "How big is the gap between start and target?"
""".strip()
    elif kind == "pattern":
        detail = f"""
Strategy: Pattern / Quick trick.
"Missing number = target number − known number."
Then: "Insert both numbers."
Follow-up: "Which number are you missing here?"
""".strip()
    else:
        detail = f"""
Strategy: Think-aloud.
"I start at the start number and want to get to the target number."
Then: "I take small steps to get there."
Follow-up: "What’s the next step you would take?"
""".strip()

    return f"{base}\n\n{detail}\n"
