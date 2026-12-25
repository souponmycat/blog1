import json
from pathlib import Path
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from model import load_model

model, tokenizer, device = load_model()

import json
from pathlib import Path
import torch

def measure_value_output_alignment(
    model,
    tokenizer,
    json_path,
    device=None,
    top_k_neurons=5,
    plot=True,
    save_path=None,
):
    """
    Measures how closely each layer's MLP value vectors align with the model's
    final predicted next token across all layers.

    For each sentence in the JSON:
      1. Runs a forward pass and records the final predicted next token (t*).
      2. Hooks each layer's post-activation MLP vector (m) at the last token.
      3. Computes alignment between the layer's MLP output (m @ W_out^T) and
         the unembedding vector of t* (cosine similarity + raw logit dot product),
         as well as the mean alignment of the top-k highest-activating neurons.
    """
    if device is None:
        device = next(model.parameters()).device

    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        sentences = data
    elif "sentences" in data:
        sentences = data["sentences"]
    elif "baseline" in data:
        sentences = data["baseline"]
    else:
        raise ValueError("JSON must be a list of strings or contain a 'sentences' or 'baseline' key.")

    num_layers = len(model.gpt_neox.layers)
    unembed_weight = model.get_output_embeddings().weight.detach().float()  # (vocab_size, hidden_dim)

    # Pre-fetch value matrices: W_out has shape (hidden_dim, intermediate_dim)
    # Column i is value vector v_i for neuron i
    layer_value_mats = [
        layer.mlp.dense_4h_to_h.weight.detach().float()
        for layer in model.gpt_neox.layers
    ]

    mlp_acts = {}
    handles = []

    def make_hook(layer_idx):
        def hook(module, inp, out):
            mlp_acts[layer_idx] = out[0, -1, :].detach().float()
        return hook

    for i, layer in enumerate(model.gpt_neox.layers):
        handles.append(layer.mlp.act.register_forward_hook(make_hook(i)))

    layer_cos_sims = torch.zeros(num_layers)
    layer_logit_contribs = torch.zeros(num_layers)
    layer_topk_val_cos = torch.zeros(num_layers)

    try:
        with torch.no_grad():
            for text in sentences:
                mlp_acts.clear()
                inputs = tokenizer(text, return_tensors="pt").to(device)
                outputs = model(**inputs)

                # Model's top-1 expected next token at the final position
                next_token_id = outputs.logits[0, -1, :].argmax(dim=-1).item()
                target_vec = unembed_weight[next_token_id]  # (hidden_dim,)

                for l_idx in range(num_layers):
                    act = mlp_acts[l_idx]  # (intermediate_dim,)
                    W_out = layer_value_mats[l_idx]  # (hidden_dim, intermediate_dim)

                    # Full MLP output vector written to the residual stream: sum_i (m_i * v_i)
                    mlp_out = W_out @ act  # (hidden_dim,)

                    # 1. Cosine similarity between layer's value update and target token unembedding
                    cos_sim = F.cosine_similarity(mlp_out.unsqueeze(0), target_vec.unsqueeze(0)).item()
                    layer_cos_sims[l_idx] += cos_sim

                    # 2. Direct logit contribution pushed toward the expected next token
                    logit_contrib = torch.dot(mlp_out, target_vec).item()
                    layer_logit_contribs[l_idx] += logit_contrib

                    # 3. Mean cosine similarity of the top-k most active individual value vectors
                    top_vals, top_idxs = torch.topk(act, k=top_k_neurons)
                    top_v_vecs = W_out[:, top_idxs].T  # (top_k, hidden_dim)
                    per_neuron_cos = F.cosine_similarity(
                        top_v_vecs,
                        target_vec.unsqueeze(0).expand_as(top_v_vecs),
                        dim=-1,
                    )
                    layer_topk_val_cos[l_idx] += per_neuron_cos.mean().item()
    finally:
        for h in handles:
            h.remove()

    n = len(sentences)
    results = {
        "layers": list(range(num_layers)),
        "mlp_output_cosine": (layer_cos_sims / n).numpy(),
        "mlp_logit_contribution": (layer_logit_contribs / n).numpy(),
        "topk_value_cosine": (layer_topk_val_cos / n).numpy(),
    }

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        axes[0].plot(
            results["layers"],
            results["mlp_output_cosine"],
            marker="o",
            linewidth=2,
            label="Full MLP Output vs. Target Token",
        )
        axes[0].plot(
            results["layers"],
            results["topk_value_cosine"],
            marker="s",
            linewidth=2,
            linestyle="--",
            label=f"Top-{top_k_neurons} Active Value Vectors",
        )
        axes[0].set_title("Value-to-Output Cosine Similarity")
        axes[0].set_xlabel("Layer Index")
        axes[0].set_ylabel("Mean Cosine Similarity")
        axes[0].grid(True, linestyle="--", alpha=0.4)
        axes[0].legend()

        axes[1].plot(
            results["layers"],
            results["mlp_logit_contribution"],
            marker="o",
            color="#d95f02",
            linewidth=2,
        )
        axes[1].set_title("Direct Logit Contribution to Expected Next Token")
        axes[1].set_xlabel("Layer Index")
        axes[1].set_ylabel("Mean Dot Product (MLP Out · W_U[t*])")
        axes[1].grid(True, linestyle="--", alpha=0.4)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.show()

    return results



exp2_results = measure_value_output_alignment(
    model=model,
    tokenizer=tokenizer,
    json_path="num2.json",  # or a dedicated sentences JSON
    top_k_neurons=5,
    save_path="pic.png",
)