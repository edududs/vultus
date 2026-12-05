import sys
from importlib.metadata import version

import pytest

from vultus.cli.app import main


def test_vlts_version_prints_package_name_and_version_and_exits_zero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["vlts", "--version"])

    with pytest.raises(SystemExit) as exited:
        main()

    assert exited.value.code == 0
    assert capsys.readouterr().out == f"vultus {version('vultus')}\n"
