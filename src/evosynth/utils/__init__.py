"""EvoSynth shared utility layer and integration boundary.

Provides shared JSON, LLM, path and message helpers for the task-generation,
rollout and feedback modules.
"""
from .json_utils import extract_json
from .llm_client import chat_with_retry, openai_client
from .llm_config import read_api_key_file, resolve_api_key
from .messages import to_qwen_messages
from .paths import (OUTPUT_ROOT, PERSONA_FILE, PROJECT_ROOT,
                    output_path, project_path, prompts_dir,
                    tool_info_dir)
from .persona import sample_persona

__all__ = [
    "extract_json",
    "chat_with_retry", "openai_client",
    "read_api_key_file", "resolve_api_key",
    "to_qwen_messages",
    "OUTPUT_ROOT", "PERSONA_FILE", "PROJECT_ROOT",
    "output_path", "project_path", "prompts_dir",
    "tool_info_dir",
    "sample_persona",
]
