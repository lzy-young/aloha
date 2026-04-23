import os
import json
from openai import OpenAI
from ui_aloha.act.gui_agent.llm.llm_utils import gbk_encode_decode, is_image_path, encode_image
from pydantic import BaseModel
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False


class Planning_Info(BaseModel):
    Observation: str
    Reasoning: str
    Current_Step: int
    Current_Step_Explanation: str
    Action: str
    Expectation: str

def _normalize_anthropic_base_url(url: str) -> str:
    """Normalize relay URL for Anthropic SDK (it appends /v1/messages itself)."""
    if not url:
        return ""
    trimmed = url.strip().rstrip("/")
    if trimmed.lower().endswith("/v1"):
        return trimmed[:-3].rstrip("/")
    return trimmed


def _normalize_openai_base_url(url: str) -> str:
    """Normalize OpenAI-compatible base URL to include /v1."""
    if not url:
        return ""
    trimmed = url.strip().rstrip("/")
    if not trimmed.lower().endswith("/v1"):
        trimmed = f"{trimmed}/v1"
    return trimmed


def _to_chat_messages(final_messages: list) -> list:
    """Convert internal message format to Chat Completions messages format."""
    chat_messages = []
    for msg in final_messages:
        role = msg.get("role", "user")
        chat_content = []
        for item in msg.get("content", []):
            if item.get("type") == "text":
                chat_content.append({"type": "text", "text": item.get("text", "")})
            elif item.get("type") == "image_url":
                image_url = (item.get("image_url") or {}).get("url")
                if image_url:
                    chat_content.append({"type": "image_url", "image_url": {"url": image_url}})
        chat_messages.append({"role": role, "content": chat_content})
    return chat_messages



def _prepare_messages(messages: list, system: str) -> list:
    
    final_messages = [
        {"role": "system", "content": [{"type": "text", "text": system}]}
    ]

    if isinstance(messages, str):
        final_messages.append({
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": gbk_encode_decode(messages)
                }]
            })
        return final_messages

    for item in messages:
        contents = []
        if isinstance(item, dict) and "content" in item:
            for cnt in item["content"]:
                if isinstance(cnt, str):
                    if is_image_path(cnt):
                        base64_image = encode_image(cnt)
                        content = {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                            }
                    else:
                        content = {
                            "type": "text",
                            "text": gbk_encode_decode(cnt)
                            }
                    
                    contents.append(content)
        
            final_messages.append({"role": "user", "content": contents})
        
        elif isinstance(item, str):
            contents.append({"type": "text", "text": gbk_encode_decode(item)})
            final_messages.append({"role": "user", "content": contents})

    return final_messages


def _to_responses_input(final_messages: list) -> list:
    responses_input = []
    for msg in final_messages:
        role = msg.get("role", "user")
        contents = []
        for item in msg.get("content", []):
            if item.get("type") == "text":
                contents.append({"type": "input_text", "text": item.get("text", "")})
            elif item.get("type") == "image_url":
                image_url = (item.get("image_url") or {}).get("url")
                if image_url:
                    contents.append({"type": "input_image", "image_url": image_url})
        # Responses API expects a dict with role and content list
        responses_input.append({"role": role, "content": contents})
    return responses_input


def _process_responses_output(response):
    
    model = getattr(response, "model", None)
    outputs = getattr(response, "output", None)
    
    if outputs and len(outputs) > 0:
        
        # skip thinking output
        for output in outputs:
            if hasattr(output, "type") and output.type in ["thinking", "reasoning"]:
                continue
            
            # get the first content
            content = output.content
        
        if content and len(content) > 0 and hasattr(content[0], "text"):
            text = content[0].text
    
    else:
        text = ""
        
    usage = getattr(response, "usage", None)
    total_tokens = 0
    if usage is not None:
        total_tokens = getattr(usage, "total_tokens", None)
        if total_tokens is None:
            total_tokens = int(getattr(usage, "input_tokens", 0) + getattr(usage, "output_tokens", 0))
    return text, model, total_tokens



def run_llm(
    messages: list,
    system: str,
    llm: str,
    max_tokens: int = 2048,
    temperature: float = 0,
    api_keys: dict | None = None,
    response_format: dict | None = None,
    mode: str = "api",  # kept for compatibility; not used
    api_base: str | None = None,  # None for OpenAI API base
):
    """
    Basic LLM caller using OpenAI-compatible Chat Completions HTTP API.
    
    Returns:
        (response_text, token_usage_dict) where token_usage_dict is {"model_name": token_count}
    """

    llm_name = str(llm or "")
    llm_lower = llm_name.lower()
    use_claude = llm_lower.startswith("claude")

    local_cua_model_name = ""
    local_cua_model_url = ""
    if api_keys:
        local_cua_model_name = api_keys.get("LOCAL_CUA_MODEL_NAME", "")
        local_cua_model_url = api_keys.get("LOCAL_CUA_MODEL_URL", "")
    local_cua_model_name = local_cua_model_name or os.environ.get("LOCAL_CUA_MODEL_NAME", "")
    local_cua_model_url = local_cua_model_url or os.environ.get("LOCAL_CUA_MODEL_URL", "")

    use_local_cua = (
        llm_lower in {"ui-tars", "local-cua", "local-ui-tars"}
        or (local_cua_model_name and llm_name == local_cua_model_name)
    )

    if use_claude:
        if not ANTHROPIC_AVAILABLE:
            return "Error: anthropic package is not installed.", {llm: 0}

        claude_api_key = ""
        claude_base_url = api_base
        if api_keys:
            claude_api_key = api_keys.get("CLAUDE_API_KEY", "")
            claude_base_url = (
                claude_base_url
                or api_keys.get("CLAUDE_BASE_URL", "")
                or api_keys.get("ANTHROPIC_BASE_URL", "")
            )

        claude_api_key = claude_api_key or os.environ.get("CLAUDE_API_KEY", "") or os.environ.get("ANTHROPIC_API_KEY", "")
        claude_base_url = claude_base_url or os.environ.get("CLAUDE_BASE_URL", "") or os.environ.get("ANTHROPIC_BASE_URL", "")
        claude_base_url = _normalize_anthropic_base_url(claude_base_url)

        if not claude_api_key:
            return "Error: api_keys with CLAUDE_API_KEY is required.", {llm: 0}

        client_kwargs = {"api_key": claude_api_key}
        if claude_base_url:
            client_kwargs["base_url"] = claude_base_url
        client = anthropic.Anthropic(**client_kwargs)

        anth_messages = []
        if isinstance(messages, str):
            anth_messages.append({
                "role": "user",
                "content": [{"type": "text", "text": gbk_encode_decode(messages)}],
            })
        else:
            for item in messages:
                contents = []
                if isinstance(item, dict) and "content" in item:
                    for cnt in item["content"]:
                        if isinstance(cnt, str):
                            if is_image_path(cnt):
                                base64_image = encode_image(cnt)
                                contents.append({
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/jpeg",
                                        "data": base64_image,
                                    },
                                })
                            else:
                                contents.append({"type": "text", "text": gbk_encode_decode(cnt)})
                    if contents:
                        anth_messages.append({"role": "user", "content": contents})
                elif isinstance(item, str):
                    anth_messages.append({
                        "role": "user",
                        "content": [{"type": "text", "text": gbk_encode_decode(item)}],
                    })

        response = client.messages.parse(
            model=llm,
            system=system,
            messages=anth_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            output_format=Planning_Info
        )

        text = ""
        for block in getattr(response, "content", []) or []:
            if getattr(block, "type", None) == "text":
                text += getattr(block, "text", "")

        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        return text, {llm: input_tokens + output_tokens}

    final_messages = _prepare_messages(messages, system)

    # Local UI-TARS path for planner: use chat/completions instead of responses API.
    if use_local_cua:
        model_to_use = local_cua_model_name or llm_name
        if llm_lower in {"ui-tars", "local-cua", "local-ui-tars"} and local_cua_model_name:
            model_to_use = local_cua_model_name

        local_base = _normalize_openai_base_url(api_base or local_cua_model_url)
        if not local_base:
            return "Error: LOCAL_CUA_MODEL_URL is required for ui-tars planner.", {llm_name: 0}

        client = OpenAI(
            base_url=local_base,
            # Many self-hosted OpenAI-compatible endpoints do not enforce auth.
            api_key=(os.environ.get("OPENAI_API_KEY") or "EMPTY"),
            timeout=float(os.environ.get("LOCAL_CUA_TIMEOUT_SEC", "120")),
        )

        chat_messages = _to_chat_messages(final_messages)
        # Prefer structured JSON output for local UI-TARS endpoints that support OpenAI-style response_format.
        request_kwargs = {
            "model": model_to_use,
            "messages": chat_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_format is not None:
            request_kwargs["response_format"] = response_format
        else:
            request_kwargs["response_format"] = {"type": "json_object"}

        try:
            response = client.chat.completions.create(**request_kwargs)
        except Exception:
            # Some local OpenAI-compatible servers do not support response_format.
            request_kwargs.pop("response_format", None)
            response = client.chat.completions.create(**request_kwargs)

        text = ""
        if getattr(response, "choices", None):
            content = response.choices[0].message.content
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                chunks = []
                for c in content:
                    if isinstance(c, dict):
                        chunks.append(str(c.get("text", "")))
                    else:
                        chunks.append(str(getattr(c, "text", "")))
                text = "\n".join(chunks)

        # If endpoint ignored response_format, try extracting first JSON object as a strict fallback.
        stripped = (text or "").strip()
        if not (stripped.startswith("{") and stripped.endswith("}")):
            try:
                start = stripped.find("{")
                end = stripped.rfind("}")
                if start != -1 and end != -1 and end > start:
                    candidate = stripped[start:end + 1]
                    json.loads(candidate)
                    text = candidate
            except Exception:
                pass

        usage = getattr(response, "usage", None)
        total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
        return text, {model_to_use: total_tokens}

    api_key = None
    if api_keys and "OPENAI_API_KEY" in api_keys:
        api_key = api_keys["OPENAI_API_KEY"]
    else:
        api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return "Error: api_keys with OPENAI_API_KEY is required.", {llm_name: 0}

    client_kwargs = {}
    openai_base_url = api_base
    if api_keys:
        openai_base_url = openai_base_url or api_keys.get("OPENAI_BASE_URL", "")
    openai_base_url = _normalize_openai_base_url(openai_base_url or os.environ.get("OPENAI_BASE_URL", ""))
    if openai_base_url:
        client_kwargs["base_url"] = openai_base_url
    if api_key:
        client_kwargs["api_key"] = api_key

    # Create client
    client = OpenAI(**client_kwargs)
    responses_input = _to_responses_input(final_messages)
    
    # special handling for gpt-5
    if llm_name.startswith("gpt-5"):
        llm_kwargs = {
            "reasoning": { "effort": "minimal" },
            "text": { "verbosity": "medium" },
        }   
    else:
        llm_kwargs = {}
    
    response_kwargs = {
        "model": llm_name,
        "messages": responses_input,
        "max_tokens": max_tokens,
        "temperature": temperature if not llm_name.startswith("gpt-5") else None,
    }
    if response_format is not None:
        response_kwargs["response_format"] = response_format

    try:
        response = client.chat.completions.create(**response_kwargs,response_format={"type": "json_object"})
    except Exception:
        response_kwargs.pop("response_format", None)
        response = client.chat.completions.create(**response_kwargs,response_format={"type": "json_object"})

    text, model, total_tokens = _process_responses_output(response)
    token_usage_dict = {model: total_tokens}
    return text, token_usage_dict

