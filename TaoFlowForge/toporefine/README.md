<h1 align="center">
  TopoRefine: Geometry-Guided Topology Refinement<br>
  for Native 3D Generation
</h1>

<p align="center">
  <a href="https://seven7sun.github.io/">Dongfang Sun</a><sup>1,2,*</sup> &nbsp;&nbsp;
  <a href="https://github.com/nickle-fang">Xianze Fang</a><sup>2,*</sup> &nbsp;&nbsp;
  <a href="https://g-1nonly.github.io/">Jingnan Gao</a><sup>1,*,†</sup> &nbsp;&nbsp;
  Qiyuan Feng<sup>3,2</sup>
  <br>
  <a href="https://jyzhu.top/">Jiayin Zhu</a><sup>4,2</sup> &nbsp;&nbsp;
  <a href="https://unoc-727.github.io/">Yunuo Chen</a><sup>1</sup> &nbsp;&nbsp;
  <a href="https://scholar.google.com/citations?user=g5XimOcAAAAJ&amp;hl=zh-CN">Jiangjing Lyu</a><sup>2,†</sup> &nbsp;&nbsp;
  <a href="https://daodaofr.github.io/">Yichao Yan</a><sup>1,‡</sup>
</p>

<p align="center">
  <sup>1</sup> Shanghai Jiao Tong University &nbsp;·&nbsp;
  <sup>2</sup> Alibaba Group<br>
  <sup>3</sup> Tsinghua University &nbsp;·&nbsp;
  <sup>4</sup> National University of Singapore
</p>

<p align="center">
  <sup>*</sup> Equal contribution &nbsp;·&nbsp;
  <sup>†</sup> Project leaders &nbsp;·&nbsp;
  <sup>‡</sup> Corresponding author
</p>

<p align="center">
  <a href="https://seven7sun.github.io/TopoRefine/"><img src="https://img.shields.io/badge/%F0%9F%8C%90_Project-Page-1a73e8?style=flat-square" alt="Project Page"></a>
  &nbsp;
  <a href="#checkpoint"><img src="https://img.shields.io/badge/Model-Checkpoint-d4a72c?style=flat-square" alt="Model Checkpoint"></a>
  &nbsp;
  <a href="https://seven7sun.github.io/TopoRefine/#interactive"><img src="https://img.shields.io/badge/Demo-Explore_in_3D-e05d44?style=flat-square" alt="Demo: Explore in 3D"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" alt="TopoRefine: flawed and refined meshes with close-ups of geometric defects" width="100%">
</p>

<p align="center">
  <em>Flawed and refined meshes, with close-ups of geometric defects.</em>
</p>

TopoRefine is a geometry-guided mesh refinement framework that jointly corrects vertex positions and local vertex counts before reconstructing connectivity. A shared latent shape representation couples local vertex allocation with coordinate reconstruction, keeping local corrections consistent with the overall shape.

This is an **inference-only** repository.

## Installation

### Create the Conda environment

```bash
conda create -n toporefine python=3.10 -y
conda activate toporefine
python -m pip install --upgrade pip setuptools wheel
```

If user-installed packages conflict with the Conda environment, optionally run `export PYTHONNOUSERSITE=1` to disable Python's user site-packages directory.

### Install PyTorch from the official index

Install the tested CUDA 12.4 wheels from PyTorch's official index:

```bash
python -m pip install torch==2.4.0 torchvision==0.19.0 \
  --index-url https://download.pytorch.org/whl/cu124
```

Verify CUDA before installing the remaining packages:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda); print('CUDA:', torch.cuda.is_available()); print('BF16:', torch.cuda.is_bf16_supported())"
```

Both `CUDA` and `BF16` must be `True` for Stage 2.

### Install Python dependencies

Run from the repository root:

```bash
python -m pip install -r requirements.txt
```

For the complete two-stage pipeline, install the combined requirements instead:

```bash
python -m pip install -r requirements-stage2.txt
python -m pip check
```

`requirements-stage2.txt` includes `requirements.txt`, so installing only the former is sufficient for the complete pipeline.

The source scripts import the local implementation directly. Installing the project itself, FlashAttention, an external TaoFlowForge checkout, or a system CUDA compiler is not required. Mesh file formats with external resources, such as glTF, must retain those resources.

## Checkpoint

Prepare all three model directories/files in the following locations:

| Model | Official download | Local path |
| --- | --- | --- |
| Vertex refinement | Coming soon | `checkpoints/toporefine.safetensors` |
| Connectivity reconstruction | [TaoFlowForge official checkpoint](https://www.modelscope.cn/models/Taobao3D/TaoFlowForge/files) | `checkpoints/connectivity/stage2.pt` |
| DINOv3 ViT-L/16 | [Meta official Hugging Face model](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | `checkpoints/dinov3-large` |

Keep the vertex-refinement weights alongside the included `checkpoints/config.json` and `checkpoints/SHA256SUMS`. Verify the checkpoint structure and checksum before inference:

```bash
python verify_checkpoint.py --checkpoint-dir checkpoints
```

With the ModelScope CLI installed, download the connectivity checkpoint using:

```bash
python -m pip install modelscope
modelscope download --model Taobao3D/TaoFlowForge stage2.pt \
  --local_dir checkpoints/connectivity
```

The verified `stage2.pt` does **not** embed DINO weights, so local DINOv3 weights are required for Stage 2 and complete-pipeline inference. Download the matching official DINOv3 directory with the Hugging Face CLI:

```bash
python -m pip install huggingface_hub
hf auth login
hf download facebook/dinov3-vitl16-pretrain-lvd1689m \
  --local-dir checkpoints/dinov3-large
```

The DINOv3 model is gated: accept Meta's license on its official model page and authenticate with an account that has been granted access before downloading. The local directory must contain the standard Hugging Face `config.json` and `model.safetensors` files (or a standard sharded checkpoint). TopoRefine loads it with `local_files_only=True`; inference itself does not download DINO weights.

Both Stage 2 and complete-pipeline inference default to `checkpoints/dinov3-large`. The `--dino-checkpoint` argument can be omitted for this location, or used to specify another local model directory.

## Usage

### Complete two-stage inference

Run the complete pipeline with a bundled input mesh and its aligned reference image:

```bash
python refine_mesh.py \
  --input examples/van/flawed.obj \
  --image examples/van/refimage.png \
  --checkpoint-dir checkpoints \
  --connectivity-checkpoint checkpoints/connectivity/stage2.pt \
  --dino-checkpoint checkpoints/dinov3-large \
  --output-dir outputs/van \
  --device cuda:0
```

The final connected mesh is `outputs/van/refined_mesh.obj`, restored to the original input coordinate frame. For a quick functional smoke test, append `--steps 1 --cfg-scale 1.0`; use the default 50 steps and CFG scale 3.0 for normal inference. Six example assets are included under [examples](examples), each with `flawed.obj` and `refimage.png`. Replace the input and image paths to use your own asset.

| Output | Contents |
| --- | --- |
| `refined_mesh.obj` | Final mesh with reconstructed faces in the input coordinate frame |
| `vertices/` | Refined vertex arrays, connectivity handoff and normalization metadata |

Use a new or empty output directory. Required input and checkpoint files are checked for presence before inference starts. The two stages run as separate local Python processes, releasing vertex-model memory before the connectivity model is loaded. Empty vertex predictions or missing faces stop the pipeline instead of reporting success.

### Step 1: Vertex refinement

To run the stages separately, first refine the vertices of the flawed mesh:

```bash
python infer.py \
  --checkpoint-dir checkpoints \
  --input examples/van/flawed.obj \
  --output-dir outputs/separate/vertices \
  --device cuda:0
```

This writes the refined vertices and `prediction.json` to `outputs/separate/vertices/`. Pass `stage2_vertices.npy` and this metadata file to Step 2.

### Step 2: Connectivity reconstruction

Reconstruct mesh faces from the Step 1 vertices and an aligned reference image:

```bash
python connect.py \
  --checkpoint checkpoints/connectivity/stage2.pt \
  --dino-checkpoint checkpoints/dinov3-large \
  --vertices outputs/separate/vertices/stage2_vertices.npy \
  --image examples/van/refimage.png \
  --prediction-json outputs/separate/vertices/prediction.json \
  --output outputs/separate/refined_mesh.obj \
  --device cuda:0 \
  --steps 50 --cfg-scale 3.0 --t-shift 1.0 --edge-threshold 0.5 \
  --seed 42
```

The final connected mesh is `outputs/separate/refined_mesh.obj`.

`--prediction-json` restores the mesh to the original coordinate frame when normalization metadata is available; omit it to keep normalized coordinates. No additional rotation or bounding-box normalization is applied. The command exports direct oriented triangle predictions without extra hole filling or normal repair.

Image preprocessing composites transparency over white, pads to a square and resizes to 1024 pixels. Supply an aligned foreground image; optional background-removal models are not loaded. Sampling is seeded after model loading. Defaults are 50 steps, CFG scale 3.0, time shift 1.0 and edge threshold 0.5.

### Input and output files

Supported mesh formats are `.obj`, `.ply`, `.glb`, `.gltf`, `.stl` and `.off`. Mesh inputs are centered and scaled automatically before refinement. The reference image should align with the mesh orientation.

Step 1 writes the following files to its output directory:

| File | Contents |
| --- | --- |
| `refined_vertices.npy` / `.ply` | Raw continuous vertex predictions in normalized coordinates |
| `refined_vertices_world.npy` | Predictions restored to the original frame; written for world-frame inputs |
| `stage2_vertices.npy` / `.ply` | In-bounds, unique, sorted vertices on the connectivity backend's grid |
| `stage2_cells.npy` | Integer grid indices corresponding to `stage2_vertices.npy` |
| `prediction.json` | Normalization, input/predicted counts, logits, runtime and handoff statistics |

## Citation

The paper link and official BibTeX entry will be added when available. Until then, see the [project page](https://seven7sun.github.io/TopoRefine/).

## Acknowledgements

We thank [TaoFlowForge](https://github.com/alibaba/Taobao3D/tree/main/TaoFlowForge), [TRELLIS](https://github.com/Microsoft/TRELLIS), [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), [LATO.2](https://github.com/LoHhhha/LATO.2) and [MeshFlow](https://github.com/facebookresearch/meshflow) for their open-source contributions.

## License

The TopoRefine source code is licensed under [Apache-2.0](LICENSE). Separately distributed model weights retain their applicable terms. TopoRefine checkpoint terms will be stated with the model release.
