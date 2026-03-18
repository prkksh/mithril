"""Application configuration loaded from environment / .env file."""

from __future__ import annotations

import os
import warnings

from dotenv import load_dotenv

# Load .env before any reads so that os.getenv picks up the values.
load_dotenv()

OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
MODEL_NAME: str = os.getenv("MODEL_NAME", "gpt-4o-mini")

if not OPENAI_API_KEY:
    warnings.warn(
        "OPENAI_API_KEY is not set. "
        "Create a .env file based on .env.example and add your key.",
        stacklevel=1,
    )
