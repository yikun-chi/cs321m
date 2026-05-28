from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from typing import Any

from .config import ModelSpec


@dataclass
class ModelResponse:
    text: str
    input_tokens: int
    output_tokens: int
    raw: dict[str, Any]


def approximate_tokens(text: str) -> int:
    return max(1, int(len(re.findall(r"\S+", text)) * 1.35))


def dry_response(prompt: str, model: ModelSpec, task: str) -> ModelResponse:
    digest = hashlib.sha256(f"{model.id}:{task}:{prompt}".encode("utf-8")).hexdigest()[:12]
    if task == "rbq_judge":
        scores = {str(i): int((int(digest[:4], 16) + i) % 9) + 1 for i in range(1, 68)}
        text = {"transcript_id": "DRY_RUN", "judge_model": model.id, "rbq_scores": scores, "notes": "dry run"}
        import json

        rendered = json.dumps(text)
    else:
        rendered = (
            f"[DRY RUN {model.id} {digest}] The person pauses, studies the room, and responds in a concrete way. "
            "They balance the immediate demand of the situation with their habitual interpersonal style, showing "
            "observable choices, speech, and emotional expression without naming any trait labels."
        )
    return ModelResponse(
        text=rendered,
        input_tokens=approximate_tokens(prompt),
        output_tokens=approximate_tokens(rendered),
        raw={"dry_run": True, "digest": digest},
    )


def generate_text(
    model: ModelSpec,
    prompt: str,
    env: dict[str, str],
    provider_config: dict[str, Any],
    *,
    task: str,
    system: str | None = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_output_tokens: int = 500,
    live: bool = False,
) -> ModelResponse:
    if not live:
        return dry_response(prompt, model, task)

    last_error: Exception | None = None
    for attempt in range(4):
        try:
            if model.provider == "openai":
                return _call_openai(model, prompt, env, provider_config, system, temperature, top_p, max_output_tokens)
            if model.provider == "anthropic":
                return _call_anthropic(model, prompt, env, provider_config, system, temperature, top_p, max_output_tokens)
            if model.provider == "gemini":
                return _call_gemini(model, prompt, env, provider_config, system, temperature, top_p, max_output_tokens)
            if model.provider == "local":
                return _call_local_openai_compatible(
                    model, prompt, provider_config, system, temperature, top_p, max_output_tokens
                )
        except Exception as exc:
            if _is_non_retryable(exc) or attempt == 3:
                raise
            last_error = exc
            time.sleep(min(45, 2**attempt * 3))
    if last_error:
        raise last_error
    raise ValueError(f"Unsupported provider: {model.provider}")


def _is_non_retryable(exc: Exception) -> bool:
    message = str(exc).lower()
    non_retryable_markers = [
        "authentication",
        "api key",
        "permission",
        "model_not_found",
        "not found",
        "invalid model",
        "invalid_request",
        "does not exist",
        "quota",
        "insufficient",
    ]
    return any(marker in message for marker in non_retryable_markers)


def _openai_messages(prompt: str, system: str | None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


def _call_openai(
    model: ModelSpec,
    prompt: str,
    env: dict[str, str],
    provider_config: dict[str, Any],
    system: str | None,
    temperature: float,
    top_p: float,
    max_output_tokens: int,
) -> ModelResponse:
    from openai import OpenAI

    key_name = provider_config["openai"]["key_name"]
    client = OpenAI(api_key=env[key_name], timeout=60.0)
    kwargs: dict[str, Any] = {
        "model": model.model_name,
        "messages": _openai_messages(prompt, system),
        "temperature": temperature,
        "top_p": top_p,
    }
    if model.model_name.startswith("gpt-5"):
        kwargs["max_completion_tokens"] = max_output_tokens
    else:
        kwargs["max_tokens"] = max_output_tokens
    for _ in range(4):
        try:
            response = client.chat.completions.create(**kwargs)
            break
        except Exception as exc:
            message = str(exc).lower()
            if "max_tokens" in message and "max_completion_tokens" in message and "max_tokens" in kwargs:
                kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                continue
            if "temperature" in message and "unsupported" in message and "temperature" in kwargs:
                kwargs.pop("temperature")
                continue
            if "top_p" in message and "unsupported" in message and "top_p" in kwargs:
                kwargs.pop("top_p")
                continue
            raise
    text = response.choices[0].message.content or ""
    usage = response.usage
    return ModelResponse(
        text=text,
        input_tokens=int(getattr(usage, "prompt_tokens", approximate_tokens(prompt))),
        output_tokens=int(getattr(usage, "completion_tokens", approximate_tokens(text))),
        raw={"id": response.id, "provider": "openai"},
    )


def _call_anthropic(
    model: ModelSpec,
    prompt: str,
    env: dict[str, str],
    provider_config: dict[str, Any],
    system: str | None,
    temperature: float,
    top_p: float,
    max_output_tokens: int,
) -> ModelResponse:
    import anthropic

    key_name = provider_config["anthropic"]["key_name"]
    client = anthropic.Anthropic(api_key=env[key_name], timeout=30.0, max_retries=0)
    response = client.messages.create(
        model=model.model_name,
        max_tokens=max_output_tokens,
        temperature=temperature,
        system=system or "",
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
    return ModelResponse(
        text=text,
        input_tokens=int(getattr(response.usage, "input_tokens", approximate_tokens(prompt))),
        output_tokens=int(getattr(response.usage, "output_tokens", approximate_tokens(text))),
        raw={"id": response.id, "provider": "anthropic"},
    )


def _call_gemini(
    model: ModelSpec,
    prompt: str,
    env: dict[str, str],
    provider_config: dict[str, Any],
    system: str | None,
    temperature: float,
    top_p: float,
    max_output_tokens: int,
) -> ModelResponse:
    from google import genai
    from google.genai import types

    key_name = provider_config["gemini"]["key_name"]
    client = genai.Client(api_key=env[key_name])
    full_prompt = f"{system}\n\n{prompt}" if system else prompt
    response = client.models.generate_content(
        model=model.model_name,
        contents=full_prompt,
        config=types.GenerateContentConfig(
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
        ),
    )
    text = response.text or ""
    usage = getattr(response, "usage_metadata", None)
    input_tokens = int(getattr(usage, "prompt_token_count", approximate_tokens(full_prompt)))
    output_tokens = int(getattr(usage, "candidates_token_count", approximate_tokens(text)))
    return ModelResponse(text=text, input_tokens=input_tokens, output_tokens=output_tokens, raw={"provider": "gemini"})


def _call_local_openai_compatible(
    model: ModelSpec,
    prompt: str,
    provider_config: dict[str, Any],
    system: str | None,
    temperature: float,
    top_p: float,
    max_output_tokens: int,
) -> ModelResponse:
    from openai import OpenAI

    client = OpenAI(api_key="local", base_url=provider_config["local"]["base_url"], timeout=120.0)
    is_qwen3_chat = "qwen3" in model.model_name.lower() and not (
        model.id.endswith("_base") or model.model_name.lower().endswith("-base")
    )
    if model.id.endswith("_base") or model.model_name.lower().endswith("-base"):
        response = client.completions.create(
            model=model.model_name,
            prompt=prompt,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_output_tokens,
        )
        text = response.choices[0].text or ""
        usage = response.usage
        return ModelResponse(
            text=text,
            input_tokens=int(getattr(usage, "prompt_tokens", approximate_tokens(prompt))),
            output_tokens=int(getattr(usage, "completion_tokens", approximate_tokens(text))),
            raw={"id": response.id, "provider": "local", "endpoint": "completions"},
        )
    kwargs: dict[str, Any] = {
        "model": model.model_name,
        "messages": _openai_messages(prompt, system),
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_output_tokens,
    }
    if is_qwen3_chat:
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    response = client.chat.completions.create(**kwargs)
    text = response.choices[0].message.content or ""
    usage = response.usage
    return ModelResponse(
        text=text,
        input_tokens=int(getattr(usage, "prompt_tokens", approximate_tokens(prompt))),
        output_tokens=int(getattr(usage, "completion_tokens", approximate_tokens(text))),
        raw={"id": response.id, "provider": "local", "endpoint": "chat_completions"},
    )
