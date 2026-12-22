"""Compatibility entry point. Shared implementation lives in post_color."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import post_color as _shared

if __name__ == "__main__":
    raise SystemExit(_shared.main())

# Keep existing imports, including project-specific overrides, on the same module.
sys.modules[__name__] = _shared
