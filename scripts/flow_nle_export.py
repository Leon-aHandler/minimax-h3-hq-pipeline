"""Compatibility entry point. Shared implementation lives in post_nle."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import post_nle as _shared

if __name__ == "__main__":
    raise SystemExit(_shared.main())

# Keep existing imports, including project-specific overrides, on the same module.
sys.modules[__name__] = _shared
