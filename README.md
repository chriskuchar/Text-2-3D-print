# Text-2-3D-Print

End-to-end text-to-3D-printing pipeline. Fine-tunes Stable Diffusion XL with LoRA on open-source articulated toy models, generates novel designs from text prompts, and reconstructs them as textured 3D meshes via InstantMesh — ready to slice and print.

## Pipeline

```
Text Prompt
    │
    ▼
┌──────────────────────────┐
│  SDXL + LoRA (fine-tuned)│   generates 2D images of 3D-printable models
└──────────────────────────┘
    │
    ▼
  generated/*.png
    │
    ▼
┌──────────────────────────┐
│  InstantMesh             │   single-image → textured 3D mesh
│  (Zero123++ + FlexiCubes)│
└──────────────────────────┘
    │
    ▼
  .obj + texture map
    │
    ▼
┌──────────────────────────┐
│  convert_to_3mf.py       │   bakes texture into vertex colors
└──────────────────────────┘
    │
    ▼
  Bambu Studio → 3D Print
```

## Generated Images (SDXL + LoRA)

| | | | |
|:---:|:---:|:---:|:---:|
| ![kobe](generated/kobe.png) | ![jesus](generated/jesus.png) | ![drdonkey](generated/drdonkey_single.png) | ![shark](generated/shark.png) |
| Kobe | Jesus | Donkey Kong | Shark |
| ![flexi_000](generated/flexi_000.png) | ![flexi_001](generated/flexi_001.png) | ![flexi_002](generated/flexi_002.png) | ![flexi_003](generated/flexi_003.png) |
| Flexi Dragon | Flexi Dinosaur | Flexi Octopus | Flexi Shark |

## InstantMesh → 3D Reconstruction

#### Multi-view output (Zero123++)

| | | |
|:---:|:---:|:---:|
| ![kobe views](InstantMesh/outputs/instant-mesh-large/images/kobe.png) | ![jesus views](InstantMesh/outputs/instant-mesh-large/images/jesus.png) | ![drdonkey views](InstantMesh/outputs/instant-mesh-large/images/drdonkey_single.png) |
| Kobe | Jesus | Donkey Kong |

#### Texture maps (UV baked onto mesh)

| | | |
|:---:|:---:|:---:|
| ![kobe tex](InstantMesh/outputs/instant-mesh-large/meshes/kobe.png) | ![jesus tex](InstantMesh/outputs/instant-mesh-large/meshes/jesus.png) | ![drdonkey tex](InstantMesh/outputs/instant-mesh-large/meshes/drdonkey_single.png) |
| Kobe | Jesus | Donkey Kong |

## How It Works

### Stage 1: Fine-Tune SDXL LoRA

Trained on 432 images from 50 open-source models on [Printables.com](https://www.printables.com) (articulated/flexi category, all permissive licenses).

| Parameter | Value |
|-----------|-------|
| Base model | `stabilityai/stable-diffusion-xl-base-1.0` |
| VAE | `madebyollin/sdxl-vae-fp16-fix` |
| LoRA rank | 4 |
| Target modules | `to_k`, `to_q`, `to_v`, `to_out.0`, `proj_in`, `proj_out`, `ff.net.0.proj`, `ff.net.2` |
| Optimizer | AdamW 8-bit |
| Steps | 2000 |
| Resolution | 512 (train) / 1024 (inference) |
| GPU | RTX 3060 12 GB |

See `finetune_sdxl_lora.ipynb` for the full training and inference code.

### Stage 2: Generate Images

```python
from diffusers import StableDiffusionXLPipeline
import torch

pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16
).to("cuda")
pipe.load_lora_weights("sdxl_lora_flexi/final/")

image = pipe(
    "a 3d printable flexi model, articulated dragon with moving joints",
    negative_prompt="blurry, low quality, text, watermark",
    num_inference_steps=30,
    guidance_scale=7.5,
).images[0]
image.save("generated/dragon.png")
```

### Stage 3: Image → 3D Mesh

```bash
conda activate instantmesh
cd InstantMesh

python run.py configs/instant-mesh-large.yaml \
    ../generated/dragon.png \
    --output_path outputs/ \
    --diffusion_steps 75 \
    --export_texmap
```

Outputs: `.obj` + `.mtl` + `.png` (texture map)

### Stage 4: Prep for Printing

```bash
python convert_to_3mf.py outputs/instant-mesh-large/meshes/dragon.obj --scale 50
```

Bakes texture into vertex colors → load `_colored.obj` in Bambu Studio → slice → print.

## Environment Setup

Two conda environments required (dependency conflicts between the libraries):

| Environment | Purpose | Key Deps |
|-------------|---------|----------|
| `flexi_cpp` | SDXL LoRA training + inference | diffusers, transformers, peft, bitsandbytes |
| `instantmesh` | 3D reconstruction | transformers==4.34.1, diffusers==0.20.2, pytorch-lightning==2.1.2 |

```bash
# Training env
conda create -n flexi_cpp python=3.11 -y && conda activate flexi_cpp
pip install diffusers transformers accelerate peft bitsandbytes datasets torchvision tqdm pillow

# InstantMesh env
conda create -n instantmesh python=3.10 -y && conda activate instantmesh
cd InstantMesh && pip install -r requirements.txt
```

## Repo Structure

```
Text-2-3D-Print/
├── finetune_sdxl_lora.ipynb         # Training + inference notebook
├── generated/                        # Output images from fine-tuned model
├── InstantMesh/
│   ├── convert_to_3mf.py           # Texture → vertex color baking
│   └── outputs/instant-mesh-large/
│       ├── images/                  # Zero123++ multi-view composites
│       └── meshes/                  # .obj / .mtl / .png meshes
├── LICENSE
└── README.md
```

## Limitations

- Meshes are **solid** — the LoRA generates images that look articulated, but InstantMesh reconstructs a single rigid shape. Actual print-in-place joints would need mesh post-processing.
- InstantMesh's 64×64 triplane caps geometric detail. Fine facial features get lost on full-body figures.
- Small training set (50 models). More data = better generalization.

## References

- [Stable Diffusion XL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) — Stability AI
- [PEFT / LoRA](https://github.com/huggingface/peft) — Hugging Face
- [InstantMesh](https://github.com/TencentARC/InstantMesh) — TencentARC ([paper](https://arxiv.org/abs/2404.07191))
- [Zero123++](https://github.com/SUDO-AI-3D/zero123plus) — Multi-view diffusion
- [FlexiCubes](https://research.nvidia.com/labs/toronto-ai/flexicubes/) — NVIDIA
- [Printables.com](https://www.printables.com) — Open-source training data
