from __future__ import annotations

import argparse

import pytest

from ivonar_inference import cli


def _parsed(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> argparse.Namespace:
    seen: list[argparse.Namespace] = []
    monkeypatch.setattr(cli, "_serve", lambda args: seen.append(args) or 0)
    monkeypatch.setattr(cli, "_chat", lambda args: seen.append(args) or 0)
    assert cli.main(argv) == 0
    return seen[0]


@pytest.mark.parametrize("command", ["serve", "chat"])
def test_serve_and_chat_share_the_tool_flags(monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    config = cli._tool_config(_parsed(monkeypatch, [command, "--no-calculator", "--max-tool-rounds", "3"]))
    assert config.max_rounds == 3 and not config.calculator
    assert config.enabled() == ("get_current_datetime",)
    plain = cli._tool_config(_parsed(monkeypatch, [command]))
    assert plain.enabled() == ("calculator", "get_current_datetime")


@pytest.mark.parametrize("flag", ["--internet", "--search-provider", "--wikipedia-language"])
def test_the_internet_flags_are_gone(monkeypatch: pytest.MonkeyPatch, capsys, flag: str) -> None:
    monkeypatch.setattr(cli, "_chat", lambda args: 0)
    with pytest.raises(SystemExit):
        cli.main(["chat", flag, "x"] if flag != "--internet" else ["chat", flag])
    assert "unrecognized arguments" in capsys.readouterr().err


def test_the_enabled_tools_are_printed(capsys) -> None:
    from ivonar_inference.tools import ToolConfig

    cli._print_tools(ToolConfig())
    assert capsys.readouterr().out == "[INFO] Tools: calculator, get_current_datetime\n"
