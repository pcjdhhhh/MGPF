from dataclasses import dataclass
import random

import numpy as np
from PIL import Image
from pyts.image import RecurrencePlot
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import torch
from torchvision import models, transforms


SEED = 42
PCA_THRESHOLD = 0.01
IMAGE_BATCH_SIZE = 64
RP_BLOCK_ELEMENTS = 16 * 1024 * 1024
MOMENT_DIMENSION = 1024
VISUAL_DOWNSAMPLE = frozenset({"HandOutlines", "StarLightCurves", "CinCECGTorso", "MixedShapesSmallTrain"})


@dataclass(frozen=True)
class Partition:
    labels: np.ndarray
    distances: np.ndarray
    dimensions: int


def seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def load_moment(device: torch.device) -> torch.nn.Module:
    from momentfm import MOMENTPipeline

    model = MOMENTPipeline.from_pretrained(
        "AutonLab/MOMENT-1-large", model_kwargs={"task_name": "embedding"}
    )
    model.init()
    return model.to(device).eval()


def load_resnet(device: torch.device) -> torch.nn.Module:
    model = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)
    encoder = torch.nn.Sequential(*list(model.children())[:-1])
    return encoder.to(device).eval()


@torch.no_grad()
def temporal_features(x: np.ndarray, model: torch.nn.Module, device: torch.device) -> np.ndarray:
    features = np.empty((len(x), MOMENT_DIMENSION), dtype=np.float64)
    for i, series in enumerate(x):
        sample = torch.tensor(series).reshape(1, 1, -1).float().to(device)
        embedding = model(x_enc=sample).embeddings.detach().cpu().numpy().reshape(-1)
        if embedding.size != MOMENT_DIMENSION:
            raise RuntimeError(f"Expected a {MOMENT_DIMENSION}-element embedding, got {embedding.size}.")
        features[i] = embedding
    return features


def image_tensor(recurrence: np.ndarray, transform: transforms.Compose) -> torch.Tensor:
    low, high = recurrence.min(), recurrence.max()
    pixels = ((recurrence - low) / (high - low + 1e-8) * 255).astype(np.uint8)
    return transform(Image.fromarray(pixels).convert("RGB"))


@torch.no_grad()
def visual_features(
    x: np.ndarray, dataset: str, model: torch.nn.Module, device: torch.device
) -> np.ndarray:
    if dataset in VISUAL_DOWNSAMPLE:
        x = x[:, ::2]
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    recurrence = RecurrencePlot()
    block_size = max(1, RP_BLOCK_ELEMENTS // x.shape[1] ** 2)
    embeddings = []
    for start in range(0, len(x), IMAGE_BATCH_SIZE):
        batch = x[start:start + IMAGE_BATCH_SIZE]
        tensors = []
        for block in range(0, len(batch), block_size):
            plots = recurrence.transform(batch[block:block + block_size])
            tensors.extend(image_tensor(plot, transform) for plot in plots)
        inputs = torch.stack(tensors).to(device)
        embeddings.append(model(inputs).squeeze(-1).squeeze(-1).cpu())
    return torch.cat(embeddings).numpy()


def cluster_features(features: np.ndarray, clusters: int) -> Partition:
    if features.ndim != 2 or min(features.shape) < 1 or len(features) < max(2, clusters):
        raise ValueError("Feature matrix size is incompatible with the requested cluster count.")
    if not np.isfinite(features).all():
        raise ValueError("Features must be finite.")
    ratios = PCA().fit(features).explained_variance_ratio_
    below = np.flatnonzero(ratios < PCA_THRESHOLD)
    dimensions = max(1, int(below[0]) if below.size else len(ratios))
    reduced = PCA(n_components=dimensions).fit_transform(features)
    model = KMeans(n_clusters=clusters, n_init=10, random_state=SEED)
    labels = model.fit_predict(reduced).astype(np.int64, copy=False)
    distances = model.transform(reduced).astype(np.float64, copy=False)
    return Partition(labels, distances, dimensions)
