"""A DeepSeek reply without any completion is requested again instead of crashing the game."""

from types import SimpleNamespace

import pytest

from pathfinder.pathfinder import api


def _reply(text):
    message = SimpleNamespace(content=text, reasoning_content="r", model_extra={})
    choice = SimpleNamespace(finish_reason="stop", message=message)
    return SimpleNamespace(choices=[choice], usage=None)


def _model(monkeypatch, replies):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    monkeypatch.setattr("backoff._sync.time.sleep", lambda s: None)
    model = api.DeepSeekAPI("deepseek-chat", 0)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return replies[min(len(calls), len(replies)) - 1]

    model.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return model, calls


CHAT = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    "empty", [None, SimpleNamespace(choices=None), SimpleNamespace(choices=[])]
)
def test_empty_completion_is_requested_again(monkeypatch, empty):
    model, calls = _model(monkeypatch, [empty, empty, _reply("Answer: 20")])
    assert model.request_api(CHAT, 0.0, 1.0, 100) == "Answer: 20"
    assert len(calls) == 3
    assert calls[0] == calls[2]


def test_gives_up_after_eight_empty_completions(monkeypatch):
    model, calls = _model(monkeypatch, [None])
    with pytest.raises(api.EmptyCompletionError):
        model.request_api(CHAT, 0.0, 1.0, 100)
    assert len(calls) == 8
