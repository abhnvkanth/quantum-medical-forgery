import sys
import cv2
import fastapi
import matplotlib
import numpy as np
import pennylane as qml
import PIL
import sklearn
import torch
import torchvision
import tqdm
import uvicorn


def main() -> None:
    print("Python:", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("Torchvision:", torchvision.__version__)
    print("PennyLane:", qml.__version__)
    print("OpenCV:", cv2.__version__)
    print("Pillow:", PIL.__version__)
    print("NumPy:", np.__version__)
    print("scikit-learn:", sklearn.__version__)
    print("Matplotlib:", matplotlib.__version__)
    print("FastAPI:", fastapi.__version__)
    print("Uvicorn:", uvicorn.__version__)
    print("tqdm:", tqdm.__version__)
    print("GPU (CUDA) available:", torch.cuda.is_available())

    # Quick 4-qubit quantum simulator test
    dev = qml.device("default.qubit", wires=4)

    @qml.qnode(dev, interface="torch")
    def tiny_circuit(inputs):
        qml.AngleEmbedding(inputs, wires=range(4), rotation="Y")
        return [qml.expval(qml.PauliZ(i)) for i in range(4)]

    sample_numbers = torch.tensor([0.2, -0.5, 1.0, 0.0], dtype=torch.float32)
    output = tiny_circuit(sample_numbers)
    output_vals = [round(float(x), 4) for x in output]

    print("Quantum test output (4 numbers):", output_vals)
    print("Everything is ready!")


if __name__ == "__main__":
    main()
