"""One small place for everything that talks to a language model.

Works with OpenAI and with every service that offers the same API:
    OPENAI_API_KEY   the key (required)
    OPENAI_BASE_URL  another service, e.g. http://localhost:11434/v1 for Ollama
    LLM_MODEL        the model name, default gpt-4o-mini
"""

import json
import os


def get_client():
    from openai import OpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Please set OPENAI_API_KEY first (see README).")
    return OpenAI()


def ask(client, system, user, as_json=False, temperature=0.7, tries=3):
    """Send one question and return the answer as text, or as a dict with as_json.

    Small models sometimes return broken JSON. Then the same question is asked again.
    """
    extra = {"response_format": {"type": "json_object"}} if as_json else {}
    for _ in range(tries):
        text = client.chat.completions.create(
            model=os.environ.get("LLM_MODEL", "gpt-4o-mini"),
            temperature=temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **extra,
        ).choices[0].message.content
        if not as_json:
            return text
        try:
            answer = json.loads(text)
        except (TypeError, ValueError):
            continue
        if isinstance(answer, dict):
            return answer
    raise RuntimeError("The model did not return valid JSON in {0} tries".format(tries))


def run_tools(client, messages, tools, functions, max_rounds=8):
    """Let the model call functions until it answers in plain text.

    Changes `messages` in place. Returns the answer and a log of all calls.
    """
    log = []
    for _ in range(max_rounds):
        message = client.chat.completions.create(
            model=os.environ.get("LLM_MODEL", "gpt-4o-mini"), messages=messages, tools=tools,
        ).choices[0].message
        if not message.tool_calls:
            messages.append({"role": "assistant", "content": message.content})
            return message.content, log
        messages.append({
            "role": "assistant", "content": message.content,
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.function.name, "arguments": c.function.arguments}}
                           for c in message.tool_calls],
        })
        for call in message.tool_calls:
            # A bad call must not crash the app: the model sees the error and can try again
            try:
                arguments = json.loads(call.function.arguments)
                result = functions[call.function.name](**arguments)
            except Exception as error:
                arguments, result = call.function.arguments, {"error": "{0}: {1}".format(type(error).__name__, error)}
            log.append({"name": call.function.name, "arguments": arguments, "result": result})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
    raise RuntimeError("No final answer after {0} rounds".format(max_rounds))


def tool(name, description, /, **parameters):
    """Describe a function for the model. All parameters are required."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": parameters, "required": list(parameters)},
    }}
