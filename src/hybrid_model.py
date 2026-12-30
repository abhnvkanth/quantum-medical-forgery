import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pennylane as qml
import torch
import torch.nn as nn
from torchvision import models


class ClassicalBaselineNet(nn.Module):
    """Normal AI baseline: ResNet-18 eyes -> 4 numbers -> small normal math judge."""

    def __init__(self, n_features: int = 4, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        self.n_features = n_features
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.bottleneck = nn.Linear(in_features, n_features)
        self.head = nn.Sequential(
            nn.Linear(n_features, n_features),
            nn.Tanh(),
            nn.Linear(n_features, num_classes),
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze ResNet-18 eyes for fast staged training."""
        for param in self.backbone.parameters():
            param.requires_grad = trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        compressed = torch.tanh(self.bottleneck(features)) * math.pi
        return self.head(compressed)


class HybridQuantumForgeryNet(nn.Module):
    """Hybrid Quantum AI: ResNet-18 eyes -> 4 numbers -> 4-qubit quantum judge."""

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        num_classes: int = 2,
        pretrained: bool = True,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.bottleneck = nn.Linear(in_features, n_qubits)

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def quantum_circuit(inputs, q_weights):
            # Turn the 4 classical numbers into qubit rotation angles
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            # Mix the 4 qubits together using trainable quantum gates
            qml.StronglyEntanglingLayers(q_weights, wires=range(n_qubits))
            # Measure 4 numbers back out for PyTorch
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.q_node = quantum_circuit
        weight_shapes = {"q_weights": (n_layers, n_qubits, 3)}
        self.q_layer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        self.classifier = nn.Linear(n_qubits, num_classes)

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze ResNet-18 eyes for fast staged training."""
        for param in self.backbone.parameters():
            param.requires_grad = trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        # Keep rotation angles inside [-pi, pi]
        angles = torch.tanh(self.bottleneck(features)) * math.pi
        q_out = self.q_layer(angles)
        # Match dtype/device so float32 vs float64 mismatches cannot crash training
        q_out = q_out.to(dtype=angles.dtype, device=angles.device)
        return self.classifier(q_out)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def save_circuit_diagram(model: HybridQuantumForgeryNet, out_path: Path) -> None:
    """Save a clean picture of the 4-qubit circuit for your report and PPT."""
    sample_in = torch.zeros(model.n_qubits)
    sample_w = torch.zeros(model.n_layers, model.n_qubits, 3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, _ = qml.draw_mpl(model.q_node, level="device", decimals=2)(sample_in, sample_w)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    torch.manual_seed(42)
    dummy_images = torch.randn(4, 3, 224, 224)

    classical = ClassicalBaselineNet(n_features=4, num_classes=2, pretrained=False)
    quantum = HybridQuantumForgeryNet(n_qubits=4, n_layers=2, num_classes=2, pretrained=False)

    # Test forward pass
    c_out = classical(dummy_images)
    q_out = quantum(dummy_images)

    # Test backward pass (proves learning signal flows through the quantum layer!)
    q_out.sum().backward()
    q_grad_ok = quantum.bottleneck.weight.grad is not None and torch.isfinite(
        quantum.bottleneck.weight.grad
    ).all()

    print("--- Model Smoke Test ---")
    print("Classical output shape :", tuple(c_out.shape))
    print("Classical judge params :", count_params(classical.head))
    print("Quantum output shape   :", tuple(q_out.shape))
    print("Quantum layer params   :", count_params(quantum.q_layer))
    print("Quantum judge total    :", count_params(quantum.q_layer) + count_params(quantum.classifier))
    print("Quantum gradient flow  :", "PASSED" if q_grad_ok else "FAILED")

    circuit_path = Path("outputs/circuit.png")
    save_circuit_diagram(quantum, circuit_path)
    print(f"Saved circuit diagram  : {circuit_path}")
