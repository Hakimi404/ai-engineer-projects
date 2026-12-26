"""A stand-in for the OpenAI client, so that the tests need no key and no internet."""

import json
from types import SimpleNamespace


def call(name, /, **arguments):
    return SimpleNamespace(id="call_" + name, function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))


class FakeClient:
    """Gives the prepared replies one after the other and remembers all requests."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        reply = self.replies.pop(0)
        if isinstance(reply, dict):
            reply = json.dumps(reply)
        is_calls = isinstance(reply, list)
        message = SimpleNamespace(content=None if is_calls else reply, tool_calls=reply if is_calls else None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])
