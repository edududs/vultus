from vultus.shared.domain import VultusError


class ClassifierContractError(VultusError):
    """An expression classifier broke its port's contract: not one prediction per face."""
