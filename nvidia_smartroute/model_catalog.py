# @spec[MODEL_DISCOVERY.md#Requirements]
"""
Capability inference for build.nvidia.com (NIM) models.

The NIM `/v1/models` endpoint returns model IDs but no structured metadata
(size, modality, capabilities). This module enriches an ID into a capability
profile: first from a curated table of notable models, then by pattern-matching
the ID (size tokens, vision/code keywords) so unknown models still get a
sensible profile. Used by the `discover` command to populate the router.
"""

import re
from typing import Any, Dict, List

from .routing.router import TaskType

# General instruct/chat task set shared by most large text models.
_GENERAL_TASKS = [
    TaskType.CHAT,
    TaskType.REASONING,
    TaskType.MATHEMATICS,
    TaskType.SUMMARIZATION,
    TaskType.QUESTION_ANSWERING,
    TaskType.TRANSLATION,
]
_CODE_TASKS = [
    TaskType.CODE_GENERATION,
    TaskType.CODE_COMPLETION,
    TaskType.CODE_EXPLANATION,
    TaskType.CODE_REVIEW,
]

# Curated metadata for notable models (approx params in billions). Values are
# best-effort and used for display/scoring, not billing. NIM's /models endpoint
# carries no context-length metadata, so ``context_window`` must be curated here
# from each model card; uncurated models get DEFAULT_CONTEXT_WINDOW.
DEFAULT_CONTEXT_WINDOW = 32768

# @spec[MODEL_DISCOVERY.md#Requirements]
_CURATED: Dict[str, Dict[str, Any]] = {
    # Models servable on 2026-11-28. Sizes are total parameters (the ID's
    # "a12b"-style token is the active-expert count). ``vision`` marks general
    # models that also accept images (hint-matched VL models stay vision-only).
    "nvidia/nemotron-3-ultra-550b-a55b": {"parameters_b": 550, "context_window": 262144},
    "nvidia/nemotron-3.5-lightning-30b-a3b": {"parameters_b": 30, "context_window": 1048576},
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning": {"parameters_b": 30,
                                                       "context_window": 262144,
                                                       "vision": True},
    "nvidia/nemotron-3.5-super-vl-120b-a12b": {"parameters_b": 120, "context_window": 1048576},
    "nvidia/nemotron-3.5-bolt-e4b": {"parameters_b": 4, "context_window": 65536},
    "moonshotai/kimi-k3.1-pro": {"parameters_b": 2800, "context_window": 1048576,
                                 "vision": True},
    "mistralai/mistral-large-4-1t-a52b": {"parameters_b": 1000, "context_window": 1048576},
    "minimaxai/minimax-m3.1-flash": {"parameters_b": 428, "context_window": 1048576},
    "z-ai/glm-5.3-flash": {"parameters_b": 320, "context_window": 1048576},
    "poolside/laguna-xs-2.1": {"parameters_b": 33, "context_window": 262144},
}

_VISION_HINTS = ("vision", "vlm", "-vl-", "-vl8", "neva", "pixtral", "internvl", "kosmos")
_CODE_HINTS = ("coder", "codestral", "codegemma", "starcoder", "codellama", "code-", "-code")
_EMBED_HINTS = ("embed", "embedqa", "rerank")
# Specialized / non-chat models that should not be general routing targets:
# guardrails, safety/PII classifiers, reward models, image generators, etc.
_EXCLUDE_HINTS = (
    "guard", "safety", "topic-control", "reward", "gliner", "-pii", "content-safety",
    "calibration", "diffusion", "rerank", "moderation", "nvclip", "detector",
    # Previews are swapped or pulled without notice; opt in by curating them.
    "-preview",
)
# Size tokens: "70b", "1t" (trillions). Not "a52b" — that's the active-expert
# count of a mixture-of-experts model, not its size.
_SIZE_RE = re.compile(
    r"(?<![\d.])(?<![-_]a)(\d+(?:\.\d+)?)\s*([bt])(?:\b|-|_|$)", re.IGNORECASE
)


def _extract_params_b(model_id: str) -> float:
    """Infer parameter count (billions) from size tokens like '70b' in the ID."""
    best = 0.0
    for match in _SIZE_RE.finditer(model_id.lower()):
        try:
            size = float(match.group(1)) * (1000.0 if match.group(2) == "t" else 1.0)
            best = max(best, size)
        except ValueError:
            continue
    return best


# @spec[MODEL_DISCOVERY.md#Requirements]
def is_embedding_model(model_id: str) -> bool:
    mid = model_id.lower()
    return any(h in mid for h in _EMBED_HINTS)


# @spec[MODEL_DISCOVERY.md#Requirements]
def has_curated_context_window(model_id: str) -> bool:
    """True when the model's context window is known rather than defaulted."""
    return "context_window" in _CURATED.get(model_id, {})


# @spec[MODEL_DISCOVERY.md#Requirements]
def is_routable(model_id: str) -> bool:
    """False for embeddings and specialized non-chat models (guard/safety/etc.)."""
    mid = model_id.lower()
    if is_embedding_model(mid):
        return False
    return not any(h in mid for h in _EXCLUDE_HINTS)


# @spec[MODEL_DISCOVERY.md#Requirements]
def infer_capability(model_id: str) -> Dict[str, Any]:
    """Return ModelCapability kwargs for a model ID (curated + inferred)."""
    mid = model_id.lower()
    provider = model_id.split("/")[0] if "/" in model_id else "nvidia"
    curated = _CURATED.get(model_id, {})

    is_vision = any(h in mid for h in _VISION_HINTS)
    multimodal = bool(curated.get("vision")) and not is_vision
    is_code = any(h in mid for h in _CODE_HINTS)

    params_b = curated.get("parameters_b") or _extract_params_b(model_id)

    if "tasks" in curated:
        tasks = list(curated["tasks"])
    elif is_vision:
        tasks = [TaskType.VISION]
    elif is_code:
        tasks = list(_CODE_TASKS) + [TaskType.CHAT]
    else:
        # Capable general models (>=7B) also handle code well, so they can serve
        # code tasks — otherwise code requests would have no home once discovery
        # overrides the built-in defaults.
        tasks = list(_GENERAL_TASKS)
        if params_b >= 7:
            tasks += _CODE_TASKS
    if multimodal:
        tasks.append(TaskType.VISION)
    # Larger models are treated as higher-quality by default; small = faster.
    quality = min(0.75 + params_b / 800.0, 0.98) if params_b else 0.82
    # Rough latency prior from size (bigger = slower); `benchmark --save`
    # replaces this with measured p50 latency.
    latency_ms = int(250 + params_b) if params_b else 500

    return {
        "model_id": model_id,
        "name": model_id.split("/")[-1],
        "provider": provider,
        "version": "1.0",
        "supported_tasks": tasks,
        "parameters_b": float(params_b),
        "latency_ms": latency_ms,
        "context_window": int(curated.get("context_window", DEFAULT_CONTEXT_WINDOW)),
        "quality_score": round(quality, 3),
        "reliability_score": 0.85,
        "supports_streaming": True,
        "supports_vision": is_vision or multimodal,
        "supports_function_calling": not is_vision and params_b >= 7,
        "description": model_id,
        "tags": list(curated.get("tags", [])),
    }


# @spec[MODEL_DISCOVERY.md#Requirements]
def rank_by_capability(profiles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort capability profiles by size then quality (largest/best first)."""
    return sorted(
        profiles,
        key=lambda p: (p.get("parameters_b", 0.0), p.get("quality_score", 0.0)),
        reverse=True,
    )
