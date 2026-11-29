import pytest


@pytest.fixture(autouse=True)
def private_keyline_home(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Store-backed tests must never load or create the operator's workspace memory.
    monkeypatch.setenv("KEYLINE_HOME", str(tmp_path_factory.mktemp("keyline-state")))
