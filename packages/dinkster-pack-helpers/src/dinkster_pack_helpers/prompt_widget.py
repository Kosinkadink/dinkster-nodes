"""Completion syntax for prompts consumed by embedding-aware tokenizers."""

from dinkster_api.v1 import (
    Lookup,
    StringWidget,
    TextCompletionSource,
    lookup,
    mount_roots_for_kind,
)


@lookup(watches=("model/embedding",))
def embedding_names() -> list[str]:
    """Names use the same relative paths and mount order as the tokenizer."""
    names: dict[str, None] = {}
    for root in mount_roots_for_kind("model/embedding"):
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in (".safetensors", ".pt", ".bin"):
                names.setdefault(path.relative_to(root).as_posix(), None)
    return list(names)


EMBEDDING_PROMPT = StringWidget(
    multiline=True,
    dynamic_prompts=True,
    completions=(
        TextCompletionSource(
            Lookup(embedding_names),
            opening="embedding:",
            prefix="embedding:",
            detail="Embedding",
        ),
    ),
)
