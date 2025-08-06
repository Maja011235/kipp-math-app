import unsloth, torch

_model = None
_tok = None

def get_model():
    """Lädt das Fine-Tuning-Modell (einmalig) und gibt (model, tokenizer) zurück."""
    global _model, _tok
    if _model is None or _tok is None:
        _model, _tok = unsloth.FastModel.from_pretrained(
            "unsloth/gemma-3n-E2B-it-unsloth-bnb-4bit",
            dtype=torch.float16,
            load_in_4bit=False,
            max_seq_length=2048,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model.model.to(device)
    return _model, _tok
