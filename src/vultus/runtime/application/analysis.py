from vultus.shared.domain import Frame, SceneAnalysis


def empty_analysis(frame: Frame) -> SceneAnalysis:
    """Sees nobody: the analysis until person detection arrives (M2)."""
    return SceneAnalysis(frame.index, frame.timestamp, ())
