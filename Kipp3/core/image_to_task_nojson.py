# /content/drive/MyDrive/Kipp3/core/image_to_task_nojson.py

import re, torch
from core.llm import get_model
from core.utils import b64_image

SYSTEM_MSG = (
    "You are looking at a photo of a math worksheet.\n"
    "Extract ALL math problems. Write each problem on a separate line.\n"
    "No JSON, no explanations, no numbering – just the problems.\n"
    "Example lines:\n6 + _ = 19\n9 + _ = 15\n"
)

# Matches simple math problems like "6 + _ = 19" or "7 - 3 = _"
TASK_PATTERN = re.compile(r"[\d_]+\s*[+\-×x*/÷]\s*[_\d]+\s*=\s*[_\d]+")

def extract_tasks_from_sheet_nojson(img_path: str, max_new_tokens: int = 512) -> dict:
    """
    Extract math problems from a worksheet image using an LLM.

    Args:
        img_path (str): Path to the worksheet image.
        max_new_tokens (int): Maximum tokens to generate.

    Returns:
        dict: A dictionary containing extracted tasks as a list of {"id": int, "question": str}.
    """
    model, tok = get_model()
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": b64_image(img_path)},
            {"type": "text",  "text": SYSTEM_MSG}
        ],
    }]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    packaged = tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(device)

    # Generate model output
    out = model.generate(**packaged, max_new_tokens=max_new_tokens)
    raw = tok.decode(out[0], skip_special_tokens=True)

    # Post-process: clean and deduplicate extracted lines
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    tasks, seen = [], set()
    for ln in lines:
        if TASK_PATTERN.search(ln):
            clean = re.sub(r"\s+", " ", ln)
            if clean not in seen:
                seen.add(clean)
                tasks.append({"id": len(tasks) + 1, "question": clean})
    return {"tasks": tasks}
