# src/model.py
import torch
from transformers import AutoTokenizer, GPTNeoXForCausalLM


def load_model(model_name="EleutherAI/pythia-410m-deduped", dtype=torch.float16):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Pythia's tokenizer doesn't have a default pad token, so set it to eos_token for batching
    tokenizer.pad_token = tokenizer.eos_token

    model = GPTNeoXForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,  # saves VRAM; pass torch.float32 for full precision
    ).to(device)
    model.eval()

    return model, tokenizer, device