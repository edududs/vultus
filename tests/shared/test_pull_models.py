"""MOD-03, MOD-06: pull what is missing or corrupt, skip what is present, never stop at one failure."""

from tests.fakes import InMemoryModelFiles
from vultus.shared.application.models import PullAction, PullOutcome, pull_models
from vultus.shared.domain import AssetStatus, ModelAsset


def asset(name: str) -> ModelAsset:
    return ModelAsset(name, f"https://example.org/{name}.onnx", "a" * 64, f"{name}.onnx", "MIT")


PERSON, FACE, MARKS = asset("person"), asset("face"), asset("marks")


def test_a_present_model_is_not_downloaded_again() -> None:
    files = InMemoryModelFiles({"person": AssetStatus.PRESENT})

    outcomes = pull_models([PERSON], files)

    assert outcomes == [PullOutcome(PERSON, PullAction.PRESENT)]
    assert files.fetched == []


def test_missing_and_corrupt_models_are_downloaded_and_announced_first() -> None:
    files = InMemoryModelFiles({"person": AssetStatus.MISSING, "face": AssetStatus.CORRUPT})
    announced: list[str] = []

    outcomes = pull_models([PERSON, FACE], files, on_fetch=lambda a: announced.append(a.name))

    assert outcomes == [PullOutcome(PERSON, PullAction.DOWNLOADED), PullOutcome(FACE, PullAction.DOWNLOADED)]
    assert files.fetched == announced == ["person", "face"]
    assert files.statuses == {"person": AssetStatus.PRESENT, "face": AssetStatus.PRESENT}


def test_one_failure_is_reported_for_its_model_and_the_others_still_pulled() -> None:
    files = InMemoryModelFiles({"marks": AssetStatus.PRESENT}, failing=["person"])

    outcomes = pull_models([PERSON, FACE, MARKS], files)

    assert [(o.asset.name, o.action) for o in outcomes] == [
        ("person", PullAction.FAILED),
        ("face", PullAction.DOWNLOADED),
        ("marks", PullAction.PRESENT),
    ]
    assert outcomes[0].error == "cannot download https://example.org/person.onnx: unreachable"
    assert outcomes[1].error is None
    assert files.fetched == ["person", "face"]
