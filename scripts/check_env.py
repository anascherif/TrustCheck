"""Report which TrustCheck environment variables are configured.

Usage (from anywhere):
    python scripts/check_env.py

Reads ``.env`` from the repository root (if present) and prints SET / MISSING
for each known variable. Values are never printed, not even partially.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# (name, description)
KEYS: list[tuple[str, str]] = [
    ("GROQ_API_KEY", "Groq text/vision inference (primary LLM)"),
    ("DEEPSEEK_API_KEY", "DeepSeek reasoning fallback"),
    ("OPENROUTER_API_KEY", "OpenRouter vision models"),
    ("HF_API_KEY", "Hugging Face Inference API (alias: HF_TOKEN)"),
    ("GOOGLE_API_KEY", "Google Fact Check Tools API"),
    ("SUPABASE_URL", "Supabase project URL (history storage)"),
    ("SUPABASE_KEY", "Supabase service key"),
]


def _load_dotenv() -> bool:
    env_file = REPO_ROOT / ".env"
    if not env_file.is_file():
        return False
    try:
        from dotenv import load_dotenv
    except ImportError:
        print("python-dotenv is not installed; only the process environment is checked.")
        return False
    load_dotenv(env_file, override=False)
    return True


def main() -> int:
    loaded = _load_dotenv()
    print(f".env file: {'loaded' if loaded else 'not found (using process environment only)'}")
    width = max(len(name) for name, _ in KEYS)
    configured = 0
    for name, description in KEYS:
        value = os.environ.get(name, "").strip()
        if not value and name == "HF_API_KEY":
            value = os.environ.get("HF_TOKEN", "").strip()
        configured += bool(value)
        state = "SET" if value else "MISSING"
        print(f"  {name:<{width}}  {state:<7}  {description}")
    print(f"\n{configured}/{len(KEYS)} configured. All keys are optional; features degrade gracefully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
