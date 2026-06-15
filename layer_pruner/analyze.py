"""Layer redundancy analysis using angular distance heuristics from
"The Curse of Depth in Large Language Models" (Sun et al., 2025).

For Pre-LN models (Qwen, LLaMA, DeepSeek, Mistral), angular distance between
consecutive layers decreases with depth — deeper layers are near-identity and
safe to prune. Post-LN models (BERT) show the opposite pattern.
"""
import math
from dataclasses import dataclass, field


# Models known to use Pre-LN (safe to prune deep layers)
PRE_LN_ARCHITECTURES = {
    "llama", "llama3", "llama4",
    "qwen2", "qwen25", "qwen3", "qwen35", "qwen35moe",
    "deepseek", "deepseek2", "deepseek3",
    "mistral", "mixtral",
    "falcon",
    "phi", "phi2", "phi3", "phi4",
    "gemma", "gemma2", "gemma3",
    "stablelm",
    "mpt",
    "baichuan",
    "chatglm", "chatglm2", "chatglm3",
    "internlm", "internlm2", "internlm3",
    "orion",
    "persimmon",
    "plamo",
    "rwkv",  # not transformer but depth pattern holds
}

# Models known to use Post-LN (safe to prune early layers)
POST_LN_ARCHITECTURES = {
    "bert", "roberta", "albert",
    "gpt2",  # Post-LN in original GPT-2
}

# Architecture families that are Pre-LN by prefix
PRE_LN_PREFIXES = (
    "llama", "qwen", "deepseek", "mistral", "mixtral",
    "falcon", "phi", "gemma", "stablelm", "chatglm",
    "internlm", "baichuan",
)


def is_pre_ln(architecture: str) -> bool:
    """Determine if an architecture uses Pre-LN based on known families."""
    arch_lower = architecture.lower()
    if arch_lower in PRE_LN_ARCHITECTURES:
        return True
    if arch_lower in POST_LN_ARCHITECTURES:
        return False
    return arch_lower.startswith(PRE_LN_PREFIXES)


@dataclass
class LayerScore:
    """Redundancy score for a single layer."""
    index: int
    redundancy_score: float          # 0.0 = critical, 1.0 = fully redundant
    estimated_angular_distance: float  # paper's d(ℓ, ℓ+1) metric
    category: str = "unknown"        # "critical", "transitional", "redundant", "highly_redundant"

    def __post_init__(self):
        dist = self.estimated_angular_distance
        if dist > 0.5:
            self.category = "critical"
        elif dist > 0.2:
            self.category = "transitional"
        elif dist > 0.1:
            self.category = "redundant"
        else:
            self.category = "highly_redundant"


def estimate_angular_distance(layer_idx: int, total_layers: int,
                               architecture: str = "") -> float:
    """Estimate angular distance d(ℓ, ℓ+1) for a layer based on depth.

    Uses a sigmoid model calibrated to the paper's empirical findings:
    - Pre-LN models: distance drops sharply around 50% depth
    - Post-LN models: distance increases with depth (inverted pattern)
    """
    if total_layers <= 1:
        return 1.0

    ratio = layer_idx / (total_layers - 1)

    if is_pre_ln(architecture):
        # Pre-LN: deep layers are redundant
        # Sigmoid centered at 0.55, steepness 12
        return 1.0 / (1.0 + math.exp((ratio - 0.55) * 12))
    else:
        # Post-LN or unknown: assume Post-LN (inverted)
        return 1.0 - 1.0 / (1.0 + math.exp((ratio - 0.45) * 12))


def analyze_layers(total_layers: int, architecture: str = "",
                   keep_first: int = 1, keep_last: int = 1) -> list[LayerScore]:
    """Return layer redundancy scores for all layers in a model.

    Args:
        total_layers: number of transformer blocks
        architecture: GGUF architecture string (e.g. "qwen35")
        keep_first: number of early layers to protect from pruning
        keep_last: number of final layers to protect from pruning

    Returns:
        list of LayerScore, one per layer, sorted by redundancy (most redundant first)
    """
    scores = []
    for i in range(total_layers):
        protected = i < keep_first or i >= (total_layers - keep_last)
        if protected:
            dist = 1.0
            score = 0.0
        else:
            dist = estimate_angular_distance(i, total_layers, architecture)
            score = 1.0 - dist

        ls = LayerScore(
            index=i,
            redundancy_score=score,
            estimated_angular_distance=dist,
        )
        # Override category for protected layers
        if protected and i < keep_first:
            ls.category = "protected_early"
        elif protected and i >= (total_layers - keep_last):
            ls.category = "protected_late"
        scores.append(ls)

    return sorted(scores, key=lambda s: s.redundancy_score, reverse=True)


def prune_recommendation(total_layers: int, architecture: str = "",
                         drop_count: int = 0, keep_first: int = 1,
                         keep_last: int = 1) -> list[int]:
    """Return the list of layer indices recommended for pruning.

    Args:
        total_layers: number of transformer blocks
        architecture: GGUF architecture string
        drop_count: number of layers to prune (0 = auto-select based on thresholds)
        keep_first: number of early layers to protect
        keep_last: number of final layers to protect

    Returns:
        sorted list of layer indices to prune
    """
    scores = analyze_layers(total_layers, architecture, keep_first, keep_last)

    prunable = [s for s in scores if "protected" not in s.category]

    if drop_count <= 0:
        # Auto-select: prune "highly_redundant" layers
        candidates = [s.index for s in prunable if s.category == "highly_redundant"]
        if not candidates:
            # Fall back to "redundant"
            candidates = [s.index for s in prunable if s.category == "redundant"]
        return sorted(candidates)
    else:
        # Prune the N most redundant layers
        candidates = sorted(prunable, key=lambda s: s.redundancy_score, reverse=True)
        return sorted([s.index for s in candidates[:drop_count]])


def print_analysis(total_layers: int, architecture: str = "",
                   keep_first: int = 1, keep_last: int = 1):
    """Pretty-print layer analysis to stdout."""
    scores = analyze_layers(total_layers, architecture, keep_first, keep_last)
    pre_ln = is_pre_ln(architecture)

    print(f"Model: {total_layers} layers, architecture={architecture or 'unknown'}")
    print(f"Normalization: {'Pre-LN' if pre_ln else 'Post-LN (or unknown)'}")
    print(f"Protected: first {keep_first}, last {keep_last}")
    print()
    print("Layer redundancy analysis (most redundant first):")
    print(f"{'Layer':>6} {'Score':>8} {'Est. d(ℓ,ℓ+1)':>14} {'Category':<20}")
    print("-" * 60)

    for s in scores:
        print(f"{s.index:>6} {s.redundancy_score:>8.3f} {s.estimated_angular_distance:>14.3f} {s.category:<20}")

    auto = prune_recommendation(total_layers, architecture, drop_count=0,
                                keep_first=keep_first, keep_last=keep_last)
    print()
    if auto:
        print(f"Auto-recommendation (highly redundant layers): {auto}")
        print(f"  To prune: --prune-layers {','.join(map(str, auto))}")
    else:
        # Suggest based on depth
        mid = total_layers // 2
        deep = [i for i in range(mid, total_layers - keep_last)]
        print(f"Heuristic: layers {mid} to {total_layers - keep_last - 1} are candidates")
        n = len(deep) // 2
        subset = deep[-n:] if n > 0 else deep
        print(f"  Suggested (deepest {n}): {subset}")
        if subset:
            print(f"  To prune: --prune-layers {','.join(map(str, subset))}")
