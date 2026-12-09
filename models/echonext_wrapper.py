"""Production DeepECG EchoNext signal model.

The architecture and preprocessing contract mirror the production DeepECG service.  The
model consumes a 10-second, 250 Hz MUSE waveform plus seven ECG-demographic features and
returns the twelve probabilities listed in ``output_names``.
"""

import io
from pathlib import Path

import torch
from torch import nn

from models.heartwise_model_factory import HeartWiseModelFactory
from utils.echonext_preprocessing import (
    APPROVED_ARTIFACT_SHA256,
    EchoNextPreprocessor,
    read_verified_artifact,
)
from utils.huggingface_wrapper import HuggingFaceWrapper
from utils.log_config import get_logger

logger = get_logger(__name__)

ECHONEXT_REPOSITORY = "heartwise/echonext-mhi"


class BasicBlock1d(nn.Module):
    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        dropout: float = 0.5,
        kernel_size: int = 7,
        padding: int = 3,
        bias: bool = False,
        inplace: bool = True,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(
            inplanes, planes, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias
        )
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=inplace)
        self.dropout = nn.Dropout(p=dropout)
        self.conv2 = nn.Conv1d(
            planes, planes, kernel_size=kernel_size, stride=1, padding=padding, bias=bias
        )
        self.bn2 = nn.BatchNorm1d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class ResNet1dWithTabular(nn.Module):
    """The production EchoNext ResNet1d with a seven-feature tabular branch."""

    def __init__(
        self,
        len_tabular_feature_vector: int = 7,
        filter_size: int = 16,
        input_channels: int = 12,
        dropout_value: float = 0.5,
        num_classes: int = 12,
        conv1_kernel_size: int = 15,
        conv1_stride: int = 2,
        padding: int = 7,
        bias: bool = False,
    ):
        super().__init__()
        self.inplanes = filter_size
        self.layers = [3, 4, 6, 3]
        self.conv1 = nn.Conv1d(
            input_channels,
            self.inplanes,
            kernel_size=conv1_kernel_size,
            stride=conv1_stride,
            padding=padding,
            bias=bias,
        )
        self.dropout_value = dropout_value
        self.bn1 = nn.BatchNorm1d(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(BasicBlock1d, filter_size, self.layers[0])
        self.layer2 = self._make_layer(BasicBlock1d, 2 * filter_size, self.layers[1], stride=2)
        self.layer3 = self._make_layer(BasicBlock1d, 4 * filter_size, self.layers[2], stride=2)
        self.layer4 = self._make_layer(BasicBlock1d, 8 * filter_size, self.layers[3], stride=2)
        self.adaptiveavgpool = nn.AdaptiveAvgPool1d(1)
        self.adaptivemaxpool = nn.AdaptiveMaxPool1d(1)
        self.output = nn.Linear(
            8 * filter_size * BasicBlock1d.expansion * 2 + len_tabular_feature_vector,
            num_classes,
        )
        self.dropout = nn.Dropout(dropout_value)

    def _make_layer(
        self, block: type[nn.Module], planes: int, blocks: int, stride: int = 1
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(
                    self.inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(planes * block.expansion),
            )
        layers = [
            block(self.inplanes, planes, stride, downsample, dropout=self.dropout_value)
        ]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, dropout=self.dropout_value))
        return nn.Sequential(*layers)

    def forward(self, x_and_tabular: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x, tabular = x_and_tabular
        x = torch.transpose(x, 2, 3)
        x = torch.squeeze(x, 1)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = torch.cat((self.adaptiveavgpool(x), self.adaptivemaxpool(x)), dim=1)
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        return torch.squeeze(self.output(torch.cat((x, tabular), dim=1)), 1)


class EchoNextModel(HeartWiseModelFactory):
    """Manifest-pinned production EchoNext model and its preprocessing artifacts."""

    name = "echonext"
    input_type = "signal"
    requires_raw_xml = True
    output_names = (
        "lvef_lte_45",
        "lvwt_gte_13",
        "aortic_stenosis_moderate_severe",
        "aortic_regurgitation_moderate_severe",
        "mitral_regurgitation_moderate_severe",
        "tricuspid_regurgitation_moderate_severe",
        "pulmonary_regurgitation_moderate_severe",
        "rv_systolic_dysfunction_moderate_severe",
        "pericardial_effusion_moderate_large",
        "pasp_gte_45",
        "tr_max_gte_32",
        "shd",
    )

    def __init__(self, model_name: str, map_location: torch.device, hugging_face_api_key: str):
        if model_name != self.name:
            raise ValueError(f"EchoNext model name must be '{self.name}'")
        self.device = torch.device(map_location)
        snapshot = Path(
            HuggingFaceWrapper.get_model(
                repo_id=ECHONEXT_REPOSITORY,
                local_dir=Path("weights") / self.name,
                hugging_face_api_key=hugging_face_api_key,
            )
        )
        self.model = ResNet1dWithTabular()
        checkpoint_path = snapshot / "best_weights.pt"
        if not checkpoint_path.is_file():
            raise ValueError("EchoNext snapshot is missing best_weights.pt")
        checkpoint_payload = read_verified_artifact(
            checkpoint_path, APPROVED_ARTIFACT_SHA256[checkpoint_path.name]
        )
        checkpoint = torch.load(
            io.BytesIO(checkpoint_payload), map_location=self.device, weights_only=True
        )
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
            raise TypeError("EchoNext checkpoint does not contain a model state dictionary")
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.preprocessor = EchoNextPreprocessor(
            snapshot, self.device, artifact_hashes=APPROVED_ARTIFACT_SHA256
        )
        logger.info("Model %s loaded on %s", model_name, self.device)

    def __call__(self, inputs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        waveform, tabular = inputs
        logits = self.model((waveform.to(self.device), tabular.to(self.device)))
        return torch.sigmoid(logits)
