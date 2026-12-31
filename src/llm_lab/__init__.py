"""LoRA fine-tuning and LLM serving tools that report what they measure."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("llm-train-serve-lab")
except PackageNotFoundError:  # source checkout used through the top-level launcher scripts
    __version__ = "0+unknown"

__all__ = ["__version__"]
