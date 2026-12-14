import numpy as np
from scipy.optimize import linear_sum_assignment


EPSILON = 1e-12


def normalized_margin(distances: np.ndarray) -> np.ndarray:
    if distances.shape[1] == 1:
        return np.ones(distances.shape[0], dtype=np.float64)
    nearest = np.partition(distances, kth=1, axis=1)[:, :2]
    first = nearest.min(axis=1)
    second = nearest.max(axis=1)
    return np.clip((second - first) / (second + EPSILON), 0.0, 1.0)


def margin_guided_fusion(
    temporal_labels: np.ndarray,
    temporal_distances: np.ndarray,
    visual_labels: np.ndarray,
    visual_distances: np.ndarray,
) -> np.ndarray:
    temporal_labels, visual_labels = np.asarray(temporal_labels), np.asarray(visual_labels)
    distances = tuple(np.asarray(array, dtype=np.float64)
                      for array in (temporal_distances, visual_distances))
    if temporal_labels.ndim != 1 or not temporal_labels.size or temporal_labels.shape != visual_labels.shape:
        raise ValueError("Both partitions must be nonempty vectors for the same samples.")
    if distances[0].ndim != 2 or distances[0].shape != distances[1].shape:
        raise ValueError("Both centroid-distance matrices must have the same two-dimensional shape.")

    samples, clusters = distances[0].shape
    if samples != temporal_labels.size or clusters < 1:
        raise ValueError("The centroid distances must cover every sample and at least one cluster.")
    for labels, matrix in zip((temporal_labels, visual_labels), distances):
        if labels.dtype.kind not in "iu" or np.any(labels < 0) or np.any(labels >= clusters):
            raise ValueError("Cluster IDs must be integers in the centroid index range.")
        if not np.isfinite(matrix).all() or np.any(matrix < -EPSILON):
            raise ValueError("Centroid distances must be finite and nonnegative.")

    overlap = np.zeros((clusters, clusters), dtype=np.int64)
    np.add.at(overlap, (temporal_labels, visual_labels), 1)
    temporal_ids, visual_ids = linear_sum_assignment(-overlap)
    alignment = np.empty(clusters, dtype=np.int64)
    alignment[visual_ids] = temporal_ids
    aligned_visual = alignment[visual_labels]
    temporal_margin, visual_margin = map(normalized_margin, distances)
    use_temporal = (temporal_labels == aligned_visual) | (temporal_margin >= visual_margin)
    return np.where(use_temporal, temporal_labels, aligned_visual).astype(np.int64, copy=False)
