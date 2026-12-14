import argparse
import csv
import gc
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter


os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from fusion import margin_guided_fusion
from representations import SEED, cluster_features, load_moment, load_resnet, seed_everything
from representations import temporal_features, visual_features
from ucr import load_dataset, select_datasets


ROOT = Path(__file__).resolve().parent
FIELDS = ("Dataset", "Seed", "Samples", "Clusters", "ARI", "NMI", "Runtime_Seconds",
          "Temporal_PCA_Dimension", "Visual_PCA_Dimension", "Status", "Error")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Margin-Guided Partition Fusion with seed 42.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "UCR2018")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--split", choices=("holdout", "all"), default="holdout")
    parser.add_argument("--dataset", action="append", default=[], metavar="NAME",
                        help="Run a named dataset. Repeat to select several datasets.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def device_for(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch environment.")
    return torch.device(name)


def write_csv(path: Path, columns: tuple, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", newline="", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(rows)
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def failure(row: dict, error: Exception) -> None:
    row.update(Status="error", Error=f"{type(error).__name__}: {error}")
    print(f"{row['Dataset']}: {row['Error']}", file=sys.stderr, flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run(datasets, device: torch.device, output_dir: Path) -> int:
    rows = {dataset.name: dict(Dataset=dataset.name, Seed=SEED, Status="pending") for dataset in datasets}
    report = output_dir / "MGPF_42.csv"

    def publish() -> None:
        write_csv(report, FIELDS, ([row.get(field, "") for field in FIELDS] for row in rows.values()))

    print(f"MGPF | seed {SEED} | {device} | {len(datasets)} dataset(s)", flush=True)
    temporal = {}
    seed_everything()
    model = load_moment(device)
    try:
        for index, dataset in enumerate(datasets, 1):
            print(f"Temporal {index}/{len(datasets)} {dataset.name}", flush=True)
            try:
                sync(device)
                start = perf_counter()
                x, labels, k = load_dataset(dataset)
                seed_everything()
                partition = cluster_features(temporal_features(x, model, device), k)
                sync(device)
                temporal[dataset.name] = (partition, labels, k, perf_counter() - start)
                del x
            except (ValueError, OSError, RuntimeError) as error:
                failure(rows[dataset.name], error)
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    publish()
    if not temporal:
        return 1

    seed_everything()
    model = load_resnet(device)
    try:
        for index, dataset in enumerate(datasets, 1):
            if dataset.name not in temporal:
                continue
            print(f"Visual and fusion {index}/{len(datasets)} {dataset.name}", flush=True)
            row = rows[dataset.name]
            try:
                partition, labels, k, seconds = temporal.pop(dataset.name)
                sync(device)
                start = perf_counter()
                x, current_labels, current_k = load_dataset(dataset)
                if k != current_k or not (labels == current_labels).all():
                    raise ValueError("The input labels changed between the two views.")
                seed_everything()
                visual = cluster_features(visual_features(x, dataset.name, model, device), k)
                fused = margin_guided_fusion(partition.labels, partition.distances, visual.labels, visual.distances)
                ari = adjusted_rand_score(labels, fused)
                nmi = normalized_mutual_info_score(labels, fused)
                sync(device)
                seconds += perf_counter() - start
                write_csv(output_dir / "assignments" / f"{dataset.name}.csv", ("Sample", "Cluster"),
                          enumerate(fused.tolist(), 1))
                row.update(Samples=len(labels), Clusters=k, ARI=ari, NMI=nmi, Runtime_Seconds=seconds,
                           Temporal_PCA_Dimension=partition.dimensions, Visual_PCA_Dimension=visual.dimensions,
                           Status="ok")
                print(f"{dataset.name}: ARI {ari:.4f} | NMI {nmi:.4f} | {seconds:.2f} s", flush=True)
                del x
            except (ValueError, OSError, RuntimeError) as error:
                failure(row, error)
            publish()
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return int(any(row["Status"] != "ok" for row in rows.values()))


def main() -> int:
    args = arguments()
    try:
        datasets = select_datasets(args.data_root.expanduser().resolve(), ROOT / "holdout_datasets.txt",
                                   args.split, args.dataset)
        device = device_for(args.device)
        return run(datasets, device, args.output_dir.expanduser().resolve())
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
