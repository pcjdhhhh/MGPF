# Margin-Guided Partition Fusion (MGPF)

Code for *Margin-Guided Partition Fusion for Time-Series Clustering with Pretrained Visual and Temporal Representations*.

MGPF uses a pretrained vision model to encode recurrence plots and a pretrained time-series foundation model to encode the original sequences. Each view uses adaptive PCA and K-means. The method aligns the two partitions by maximum overlap and resolves disagreements using normalized centroid margins.

![Overview of the MGPF framework](figures/framework.png)

## Algorithm

![Algorithm 1 from the manuscript: Margin-Guided Partition Fusion](figures/pseudocode.png)

## Pretrained models

The following encoders were evaluated on UCR datasets.

| View | Model | Pretrained checkpoint or weights |
| --- | --- | --- |
| Visual | Swin Transformer Base | [`swin_base_patch4_window7_224.ms_in22k_ft_in1k`](https://huggingface.co/timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k) |
| Visual | ViT-Base/16 | [`vit_base_patch16_224.augreg2_in21k_ft_in1k`](https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k) |
| Visual | **ResNet-101** | [`ResNet101_Weights.IMAGENET1K_V1`](https://docs.pytorch.org/vision/0.19/models/generated/torchvision.models.resnet101.html) |
| Visual | ConvNeXt-Base | [`convnext_base.fb_in22k_ft_in1k`](https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k) |
| Visual | MLP-Mixer-B/16 | [`mixer_b16_224.goog_in21k_ft_in1k`](https://huggingface.co/timm/mixer_b16_224.goog_in21k_ft_in1k) |
| Temporal | **MOMENT-1-Large** | [`AutonLab/MOMENT-1-large`](https://huggingface.co/AutonLab/MOMENT-1-large) |
| Temporal | Chronos-T5-Small | [`amazon/chronos-t5-small`](https://huggingface.co/amazon/chronos-t5-small) |

The released MGPF implementation uses ResNet-101 to encode recurrence plots and MOMENT-1-Large in embedding mode to encode the original time series.

## Installation

Use a Python 3.12 environment. To install the CUDA 12.1 PyTorch builds on Windows or Linux, run the first command before installing the other dependencies. The standard PyTorch builds or the [official CPU wheels](https://docs.pytorch.org/get-started/previous-versions/#v241) can also be used for CPU execution.

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install --no-deps momentfm==0.1.4
```

The final command keeps the dependency versions tested for this release. `momentfm` 0.1.4 declares older pins for NumPy, Transformers, and Hugging Face Hub.

The first run downloads the pretrained weights for both models. Cached model files can be reused in later runs.

## Data layout

Obtain the datasets from the [UCR Time Series Classification Archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/) and place them under `UCR2018/` or pass the archive directory using `--data-root`.

```text
UCR2018/
  BeetleFly/
    BeetleFly_TRAIN.tsv
    BeetleFly_TEST.tsv
  Crop/
    Crop_TRAIN.tsv
    Crop_TEST.tsv
  ...
```

Each file is a headerless numeric matrix with one time series per row. The first column contains the class label. The remaining columns contain the ordered observations. Tab-separated, comma-separated, and whitespace-separated files are supported, including the extensionless `NAME_TRAIN` and `NAME_TEST` format. Use finite, fixed-length series with the same length in both splits. For archive variants with missing or variable-length observations, prepare the finite, equal-length input files before running the benchmark.

MGPF clusters the concatenated TRAIN and TEST samples. The number of distinct classes supplies $K$, and the labels are then used to score the fused partition. `holdout_datasets.txt` lists the 88 datasets used for the paper's holdout comparison.

## Run MGPF

The runner applies the final visual and temporal configurations from the paper.

```bash
python main.py --data-root UCR2018 --dataset BeetleFly
python main.py --data-root UCR2018 --split holdout
python main.py --data-root UCR2018 --split all
```

`--dataset` selects one dataset and can be repeated. Use `--device cpu` or `--device cuda` to choose the device explicitly. Automatic device selection uses CUDA when available. `--output-dir` selects the result directory.

The summary CSV in `results/` records the fused ARI, NMI, PCA dimensions, dataset runtime, and run status. Per-sample fused cluster IDs are written to `results/assignments/` in TRAIN-then-TEST order. Dataset runtimes cover both branches and fusion. Dataset runtimes exclude shared costs such as model initialization.

## Citation

If you use this implementation, cite *Margin-Guided Partition Fusion for Time-Series Clustering with Pretrained Visual and Temporal Representations*. The pretrained model and datasets are distributed by their original maintainers.
