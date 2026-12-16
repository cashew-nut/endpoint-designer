"""`designer help` is generated from the commands themselves; these tests keep
every command documented and the README's command list current."""
import re
from pathlib import Path

from typer.testing import CliRunner

from endpoint_designer.cli import app, command_reference, commands_markdown

README = Path(__file__).parents[1] / "README.md"


def test_every_command_and_option_has_help_text():
    missing = [f"{name} {flag}" for name, summary, options in command_reference()
               for flag, text in [("(summary)", summary), *options] if not text.strip()]
    assert missing == []


def test_help_lists_every_command():
    out = CliRunner().invoke(app, ["help"]).output
    for name, _, _ in command_reference():
        assert f"uv run designer {name}" in out


def test_readme_command_list_is_current():
    """If this fails, paste `uv run designer help --markdown` between the
    commands markers in README.md."""
    m = re.search(r"<!-- commands:start -->\n(.*?)\n<!-- commands:end -->", README.read_text(), re.S)
    assert m, "README.md lacks the <!-- commands:start --> / <!-- commands:end --> block"
    assert m.group(1).strip() == commands_markdown().strip()
