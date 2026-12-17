"""Completion syntax for prompts consumed by embedding-aware tokenizers."""

from dinkster_api.v1 import (
    Lookup,
    StringWidget,
    TextCompletionSource,
    asset_selection_names,
    lookup,
)


@lookup(watches=("model/embedding",))
def embedding_names() -> list[str]:
    """Names use the same relative paths and mount order as the tokenizer."""
    return list(asset_selection_names("model/embedding"))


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
