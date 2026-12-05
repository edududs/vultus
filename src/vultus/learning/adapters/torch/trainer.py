import contextlib
import copy
import math
import os
import time
from collections.abc import Callable, Iterator
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from vultus.learning.application.errors import DeviceUnavailableError
from vultus.learning.domain import (
    CLASS_COUNT,
    EpochReport,
    LabelledArrays,
    ModelInterface,
    TrainingConfig,
    TrainingSummary,
    class_weights,
    is_better,
)

from .augment import augment
from .network import WIDTHS, Deployable, ExpressionNet

type Device = Literal["auto", "cuda", "cpu"]
EVAL_BATCH = 512
WARMUP = 0.15
"""Share of the steps the one-cycle schedule spends rising to the peak learning rate."""
OPSET = 18


def _resolve(device: Device) -> torch.device:
    if device == "cpu" or (device == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    if not torch.cuda.is_available():
        msg = "--device cuda was asked for, but PyTorch sees no CUDA device"
        raise DeviceUnavailableError(msg)
    # cuBLAS needs this before its first call to be deterministic (NFR-07)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return torch.device("cuda")


def _tensor(array: NDArray[np.uint8] | NDArray[np.int64] | NDArray[np.float32]) -> torch.Tensor:
    """`torch.from_numpy`, sharing memory; its stub leaves the ndarray parameter unparametrised."""
    return torch.from_numpy(array)  # pyright: ignore[reportUnknownMemberType]


def weighted_loss(train: LabelledArrays, config: TrainingConfig) -> nn.CrossEntropyLoss:
    """Cross-entropy with the class weights of `train` (TRN-03) and the configured label smoothing."""
    weights = _tensor(class_weights(train.counts(), config.class_weight_power))
    return nn.CrossEntropyLoss(weight=weights, label_smoothing=config.label_smoothing)


def _batches(count: int, size: int) -> Iterator[slice]:
    for start in range(0, count, size):
        yield slice(start, min(start + size, count))


class TorchExpressionTrainer:
    """Trains `ExpressionNet` on the GPU when there is one (bf16 autocast), keeps the best-validation
    weights, predicts and exports on the CPU in fp32 (the export's reference)."""

    def __init__(self, device: Device = "auto", widths: tuple[int, ...] = WIDTHS) -> None:
        self._device = _resolve(device)
        self._widths = widths
        self._model: Deployable | None = None

    @property
    def device(self) -> str:
        return torch.cuda.get_device_name(self._device) if self._device.type == "cuda" else "cpu"

    @property
    def versions(self) -> tuple[tuple[str, str], ...]:
        return (("torch", torch.__version__), ("vultus", version("vultus")))

    def fit(
        self,
        train: LabelledArrays,
        validation: LabelledArrays,
        config: TrainingConfig,
        on_epoch: Callable[[EpochReport], None],
    ) -> TrainingSummary:
        torch.use_deterministic_algorithms(mode=True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(config.seed)  # pyright: ignore[reportUnknownMemberType] - loose stub
        shuffler = torch.Generator().manual_seed(config.seed)
        augmenter = torch.Generator(device=self._device).manual_seed(config.seed)

        device = self._device
        images = _tensor(train.images).to(device)
        labels = _tensor(train.labels).to(device)
        pixels = train.images.astype(np.float64) / 255.0
        mean, std = float(pixels.mean()), float(pixels.std()) or 1.0
        net = ExpressionNet(self._widths).to(device)
        loss_of = weighted_loss(train, config).to(device)
        optimiser = torch.optim.AdamW(
            net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        steps = math.ceil(len(train) / config.batch_size)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimiser, max_lr=config.learning_rate, total_steps=config.epochs * steps, pct_start=WARMUP
        )
        autocast = (
            (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
            if device.type == "cuda"
            else contextlib.nullcontext
        )

        best_accuracy, best_epoch, best_state = -1.0, 0, copy.deepcopy(net.state_dict())
        for epoch in range(1, config.epochs + 1):
            started = time.perf_counter()
            net.train()
            order = torch.randperm(len(train), generator=shuffler).to(device)
            total = torch.zeros((), device=device)
            for batch in _batches(len(train), config.batch_size):
                index = order[batch]
                faces = augment(images[index].unsqueeze(1).float() / 255.0, augmenter)
                with autocast():
                    logits = net((faces - mean) / std)
                loss = loss_of(logits.float(), labels[index])
                optimiser.zero_grad(set_to_none=True)
                loss.backward()  # pyright: ignore[reportUnknownMemberType] - torch types backward loosely
                optimiser.step()  # pyright: ignore[reportUnknownMemberType] - closure typed loosely
                schedule.step()
                total += loss.detach() * len(index)
            accuracy = self._accuracy(net, validation, mean, std)
            if is_better(accuracy, best_accuracy):
                best_accuracy, best_epoch, best_state = accuracy, epoch, copy.deepcopy(net.state_dict())
            on_epoch(EpochReport(epoch, float(total) / len(train), accuracy, time.perf_counter() - started))

        net.load_state_dict(best_state)
        self._model = Deployable(net, mean, std).cpu().float().eval()
        return TrainingSummary(best_epoch, best_accuracy, config.epochs, self.device)

    @torch.no_grad()
    def _accuracy(self, net: ExpressionNet, data: LabelledArrays, mean: float, std: float) -> float:
        net.eval()
        images = _tensor(data.images).to(self._device)
        labels = _tensor(data.labels).to(self._device)
        correct = 0
        for batch in _batches(len(data), EVAL_BATCH):
            faces = (images[batch].unsqueeze(1).float() / 255.0 - mean) / std
            correct += int((net(faces).argmax(dim=1) == labels[batch]).sum())
        return correct / len(data)

    def _deployable(self) -> Deployable:
        if self._model is None:
            msg = "fit the trainer before predicting or exporting"
            raise RuntimeError(msg)
        return self._model

    @torch.no_grad()
    def predict(self, images: NDArray[np.uint8]) -> NDArray[np.float32]:
        model = self._deployable()
        faces = _tensor(images).unsqueeze(1).float()
        outputs = [model(faces[batch]) for batch in _batches(len(images), EVAL_BATCH)]
        if not outputs:
            return np.empty((0, CLASS_COUNT), dtype=np.float32)
        return torch.cat(outputs).numpy().astype(np.float32)

    def export(self, path: Path) -> None:
        interface = ModelInterface()
        example = torch.zeros(2, 1, interface.side, interface.side)
        torch.onnx.export(  # pyright: ignore[reportUnknownMemberType] - `args: tuple[Any, ...]` stub
            self._deployable(),
            (example,),
            str(path),
            input_names=[interface.input_name],
            output_names=[interface.output_name],
            opset_version=OPSET,
            dynamo=True,
            verbose=False,  # its progress lines carry emoji a Windows cp1252 console cannot print
            external_data=False,
            dynamic_shapes=({0: torch.export.Dim("batch")},),
        )
