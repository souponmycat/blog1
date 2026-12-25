from model import load_model

model, tokenizer, device = load_model()

import json
from pathlib import Path
import torch


def get_last_token_activations(model, tokenizer, sentences, device):
    """Returns MLP post-activation tensors at the final token: (num_layers, num_sentences, hidden_dim)."""
    num_layers = len(model.gpt_neox.layers)
    all_acts = {i: [] for i in range(num_layers)}
    handles = []

    def make_hook(layer_idx):
        def hook(module, inp, out):
            all_acts[layer_idx].append(out[0, -1, :].detach().cpu())
        return hook

    for i, layer in enumerate(model.gpt_neox.layers):
        handles.append(layer.mlp.act.register_forward_hook(make_hook(i)))

    try:
        with torch.no_grad():
            for text in sentences:
                inputs = tokenizer(text, return_tensors="pt").to(device)
                model(**inputs)
    finally:
        for h in handles:
            h.remove()

    return torch.stack([torch.stack(all_acts[i]) for i in range(num_layers)])


def probe_concepts_from_json(
    json_path,
    model,
    tokenizer,
    device,
    layers=(0, 5, 12, 18, 22),
    top_k=3,
):
    """Loads baseline & concept sentence buckets from JSON and prints top differential neurons per layer."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))

    baseline_sents = data["baseline"]
    concepts = data["concepts"]

    baseline_acts = get_last_token_activations(model, tokenizer, baseline_sents, device)
    baseline_mean = baseline_acts.mean(dim=1)  # (num_layers, hidden_dim)

    concept_diffs = {}
    for name, sents in concepts.items():
        acts = get_last_token_activations(model, tokenizer, sents, device)
        concept_diffs[name] = acts.mean(dim=1) - baseline_mean

    for layer_idx in layers:
        print(f"\n=== Layer {layer_idx:2d} ===")
        top_sets = {}

        for name, diff in concept_diffs.items():
            top_vals, top_idxs = torch.topk(diff[layer_idx], k=top_k)
            top_sets[name] = set(top_idxs.tolist())
            formatted = ", ".join(
                f"N{idx.item()} ({val.item():+.2f})" for val, idx in zip(top_vals, top_idxs)
            )
            print(f"  {name:<12}: {formatted}")

        # Highlight neurons shared across all concepts in this layer
        if len(top_sets) > 1:
            shared = set.intersection(*top_sets.values())
            if shared:
                shared_str = ", ".join(f"N{n}" for n in sorted(shared))
                print(f"  -> Shared   : {shared_str}")

    return concept_diffs, baseline_acts



def plot_pair_cosine_similarities(
    json_path,
    model,
    tokenizer,
    device,
    save_path=None,
):
    """
    Loads one shared baseline and multiple concept pairs from a single JSON,
    computes layer-wise cosine similarity between each pair's mean differential
    activation vectors, and plots all curves across layers.
    """
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))

    baseline_sents = data["baseline"]
    pairs = data["pairs"]

    # Compute baseline mean once: (num_layers, hidden_dim)
    baseline_acts = get_last_token_activations(model, tokenizer, baseline_sents, device)
    baseline_mean = baseline_acts.mean(dim=1).float()

    num_layers = baseline_mean.shape[0]
    layers = list(range(num_layers))
    similarities = {}

    for pair_name, buckets in pairs.items():
        # Support any two keys inside each pair dict (e.g. "a"/"b" or "clock"/"timepiece")
        keys = list(buckets.keys())
        if len(keys) != 2:
            raise ValueError(f"Pair '{pair_name}' must contain exactly 2 sentence lists, got {keys}")

        acts_a = get_last_token_activations(model, tokenizer, buckets[keys[0]], device)
        acts_b = get_last_token_activations(model, tokenizer, buckets[keys[1]], device)

        diff_a = acts_a.mean(dim=1).float() - baseline_mean  # (num_layers, hidden_dim)
        diff_b = acts_b.mean(dim=1).float() - baseline_mean  # (num_layers, hidden_dim)

        # Cosine similarity at every layer along hidden_dim (dim=-1)
        cos_sim = F.cosine_similarity(diff_a, diff_b, dim=-1)  # (num_layers,)
        similarities[pair_name] = cos_sim.numpy()

    # Plot all pair curves
    plt.figure(figsize=(10, 5.5))
    for pair_name, sim_curve in similarities.items():
        plt.plot(layers, sim_curve, marker="o", linewidth=2, markersize=4, label=pair_name)

    plt.title("Layer-wise Cosine Similarity of Differential FFN Activations", fontsize=13)
    plt.xlabel("Layer Index", fontsize=11)
    plt.ylabel("Cosine Similarity (Concept A − Base vs. Concept B − Base)", fontsize=11)
    plt.xticks(layers)
    plt.ylim(-0.1, 1.05)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()

    return similarities


sims = plot_pair_cosine_similarities(
    "data/num1.json",
    model,
    tokenizer,
    device,
    save_path="results/exp2.png"
)





