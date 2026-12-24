import sys

import pytest

from viscm.cli import cli


def test_help_names_editor_format(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["viscm", "--help"])
    with pytest.raises(SystemExit) as exc:
        cli()
    assert exc.value.code == 0
    assert ".jscm" in capsys.readouterr().out
