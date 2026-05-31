"""Label definitions used by the public inference interface."""

DISCECTOMY = "discectomy"
FUSION = "fusion"
VALID_LABELS = (DISCECTOMY, FUSION)


def normalize_label(value: object) -> str | None:
    """Normalize common label spellings to the public two-class label set."""
    if value is None:
        return None
    text = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if not text:
        return None
    if text in {"discectomy", "decompression", "limited_decompression", "nucleotomy"}:
        return DISCECTOMY
    if text in {"fusion", "lumbar_fusion", "instrumented_fusion", "decompression_fusion"}:
        return FUSION
    return None
