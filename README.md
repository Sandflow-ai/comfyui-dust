<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/sandflow-symbol-white.svg">
    <img src="docs/readme/sandflow-symbol-black.svg" alt="Sandflow" height="26">
  </picture>
  &nbsp;Dust for ComfyUI
</h1>

**Images or text in, an editable 3D program out.**

**Dust** (Sandflow) turns one to four images of an object, or a short text, into a
[sand3d](https://github.com/Sandflow-ai/sand3d) program: editable Python that builds the object. This
pack runs Dust in ComfyUI and executes the program in a separate, confined process to give you a GLB.

<p align="center"><img src="docs/readme/cover.webp" alt="Six input images (a desk lamp, a tin toy truck, a fly agaric, a teapot, a watering can, a fire hydrant) and, below each, the 3D object built by the program Dust 9B wrote" width="830"><br>
<sub>Top: inputs, generated with FLUX.2 [klein] 4B or public-domain photos (truck, teapot, watering can). Bottom: Cycles render of the GLB from Dust 9B's program, one greedy run each.</sub></p>

<div align="center" style="line-height: 1;">
  <a href="https://sandflow.ai/dust/" target="_blank" style="margin: 2px;"><img alt="Website" src="https://img.shields.io/badge/Website-793CFF?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI2NzguMTk0MjIyIiBoZWlnaHQ9IjY3NC4zNDkxODAiIHZpZXdCb3g9IjAgMCA2NzguMTk0MjIyIDY3NC4zNDkxODAiPjxnIGZpbGw9IiNmZmZmZmYiPjxwYXRoIGQ9Ik0xOTIuMDc0MzEwNzUzNjM4NyAwLjBINTc5LjQ2OTMxMDc1MzYzODhDNjAxLjU5MzMxMDc1MzYzODggMC4wIDYxOS41MjkzMTA3NTM2Mzg3IDE3LjkzNTAwMDAwMDAwMDAwMiA2MTkuNTI5MzEwNzUzNjM4NyA0MC4wNlYxNTcuMTY3OTk5OTk5OTk5OThDNjE5LjUyOTMxMDc1MzYzODcgMTc5LjQ0MDAwMDAwMDAwMDAzIDYwMS40NzMzMTA3NTM2Mzg3IDE5Ny40OTYgNTc5LjIwMTMxMDc1MzYzODcgMTk3LjQ5NkgxOTkuMzY1MzEwNzUzNjM4N0wzMzkuMDQ3MzEwNzUzNjM4NyAzMzcuMTc4TDIyOC4xOTczMTA3NTM2Mzg3IDQ0OC4wMjcwMDAwMDAwMDAwNEMyMTIuNjY0MzEwNzUzNjM4NyA0NjMuNTYxMDAwMDAwMDAwMDQgMTg3LjQ3ODMxMDc1MzYzODcgNDYzLjU2MTAwMDAwMDAwMDA0IDE3MS45NDUzMTA3NTM2Mzg3IDQ0OC4wMjcwMDAwMDAwMDAwNEw1MS45NTEzMTA3NTM2Mzg3MiAzMjguMDM0QzQyLjg5ODMxMDc1MzYzODcyNSAzMTguOTgxIDM0Ljg3MzMxMDc1MzYzODcyIDMwOC45MjkgMjguMzI3MzEwNzUzNjM4NyAyOTcuOTI2MDAwMDAwMDAwMDRDLTUuNDQzNjg5MjQ2MzYxMjg4IDI0MS4xNjEwMDAwMDAwMDAwMyAtOS41MzI2ODkyNDYzNjEyODYgMTcxLjA0MiAxOC44MjczMTA3NTM2Mzg3IDExMS4zNzk5OTk5OTk5OTk5N0M1MS4xNTgzMTA3NTM2Mzg3MTYgNDMuMzYzIDExMi42NDIzMTA3NTM2Mzg3IDE2LjMyNTk5OTk5OTk5OTk5MyAxNDguNzM0MzEwNzUzNjM4NzQgNS45OTE5OTk5OTk5OTk5OUMxNjIuODIxMzEwNzUzNjM4NzMgMS45NTkwMDAwMDAwMDAwMDMyIDE3Ny40MjEzMTA3NTM2Mzg3IDAuMCAxOTIuMDc0MzEwNzUzNjM4NyAwLjAiLz48cGF0aCBkPSJNNDg2LjExOTkxMDc1MzYzODcgNjc0LjM0OTE4SDk4LjcyNDkxMDc1MzYzODcxQzc2LjYwMDkxMDc1MzYzODY5IDY3NC4zNDkxOCA1OC42NjQ5MTA3NTM2Mzg3MSA2NTYuNDE0MTgwMDAwMDAwMSA1OC42NjQ5MTA3NTM2Mzg3MSA2MzQuMjg5MThWNTE3LjE4MjE4QzU4LjY2NDkxMDc1MzYzODcxIDQ5NC45MDkxODAwMDAwMDAxIDc2LjcyMDkxMDc1MzYzODY5IDQ3Ni44NTMxODAwMDAwMDAwNyA5OC45OTI5MTA3NTM2Mzg2OCA0NzYuODUzMTgwMDAwMDAwMDdINDc4LjgyODkxMDc1MzYzODY0TDMzOS4xNDY5MTA3NTM2Mzg3NCAzMzcuMTcxMTgwMDAwMDAwMDVMNDQ5Ljk5NjkxMDc1MzYzODY0IDIyNi4zMjIxODAwMDAwMDAwM0M0NjUuNTI5OTEwNzUzNjM4NjYgMjEwLjc4ODE4MDAwMDAwMDA0IDQ5MC43MTU5MTA3NTM2Mzg3IDIxMC43ODgxODAwMDAwMDAwNCA1MDYuMjQ4OTEwNzUzNjM4NyAyMjYuMzIyMTgwMDAwMDAwMDNMNjI2LjI0MjkxMDc1MzYzODcgMzQ2LjMxNTE4MDAwMDAwMDA1QzYzNS4yOTU5MTA3NTM2Mzg2IDM1NS4zNjgxODAwMDAwMDAwNSA2NDMuMzIwOTEwNzUzNjM4NyAzNjUuNDIwMTgwMDAwMDAwMSA2NDkuODY2OTEwNzUzNjM4OCAzNzYuNDIzMThDNjgzLjYzNzkxMDc1MzYzODcgNDMzLjE4ODE4MDAwMDAwMDEgNjg3LjcyNjkxMDc1MzYzODcgNTAzLjMwNzE4IDY1OS4zNjY5MTA3NTM2Mzg4IDU2Mi45NjkxOEM2MjcuMDM1OTEwNzUzNjM4NiA2MzAuOTg2MTgwMDAwMDAwMSA1NjUuNTUxOTEwNzUzNjM4NyA2NTguMDIzMTggNTI5LjQ2MDkxMDc1MzYzODcgNjY4LjM1NzE4MDAwMDAwMDFDNTE1LjM3MjkxMDc1MzYzODcgNjcyLjM5MDE4MDAwMDAwMDEgNTAwLjc3MzkxMDc1MzYzODcgNjc0LjM0OTE4IDQ4Ni4xMTk5MTA3NTM2Mzg3IDY3NC4zNDkxOCIvPjwvZz48L3N2Zz4%3D&logoColor=white" style="display: inline-block; vertical-align: middle;"/></a>
  <a href="https://huggingface.co/collections/Sandflow/dust-6b1bbe646519381be3a9e4d9" target="_blank" style="margin: 2px;"><img alt="Models" src="https://img.shields.io/badge/Models-FFD21E?logo=huggingface&logoColor=black" style="display: inline-block; vertical-align: middle;"/></a>
  <a href="https://arxiv.org/abs/2612.20963" target="_blank" style="margin: 2px;"><img alt="Paper" src="https://img.shields.io/badge/Paper-B31B1B?logo=arxiv&logoColor=white" style="display: inline-block; vertical-align: middle;"/></a>
</div>

<p align="center">
  <img alt="Code: Apache-2.0" src="https://img.shields.io/badge/code-Apache--2.0-793CFF">
  <img alt="Weights: CC BY-NC 4.0" src="https://img.shields.io/badge/weights-CC%20BY--NC%204.0-793CFF">
  <img alt="ComfyUI 0.47 or newer" src="https://img.shields.io/badge/ComfyUI-%E2%89%A5%200.47-121117">
</p>

<p align="center"><img src="docs/readme/pipeline.png" alt="From images: Load Image, Dust Views, Dust Generate (Image). From text: a prompt typed in Dust Generate (Text). One Load CLIP feeds both Dust Generate nodes, then Sand3D Execute and Save 3D Model (GLB)." width="830"></p>

## Requirements

- ComfyUI 0.49.0 or newer (for the Tatami and MiniMax H3 nodes), NVIDIA GPU (see [Which file](#which-file-for-my-gpu)), **32 GB of system RAM**.
- Internet the first time `Sand3D Execute` runs: it downloads its own Python environment (about 410 MB).
- **Linux**: `sudo apt install bubblewrap` for full isolation. On a bare server, also
  `sudo apt install libgl1 libegl1 libxrender1 libx11-6 libxi6 libxkbcommon0 libsm6 libice6 libxxf86vm1`.
- **Windows**: the [Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe).
- **macOS**: untested.

## Install

1. Install **Dust (Sandflow)** from ComfyUI Manager, or in `ComfyUI/custom_nodes/`, with ComfyUI's Python:
   ```sh
   git clone https://github.com/Sandflow-ai/comfyui-dust comfyui_dust
   pip install -r comfyui_dust/requirements.txt
   ```
   The only requirement is uv, which builds the executor environment at first use.
2. Download a model from [Sandflow/dust-research-v1-comfyui](https://huggingface.co/Sandflow/dust-research-v1-comfyui)
   into `ComfyUI/models/text_encoders/`, for example the default one:
   ```sh
   wget https://huggingface.co/Sandflow/dust-research-v1-comfyui/resolve/main/text_encoders/dust-research-v1-9b_int8_convrot.safetensors
   ```
3. Restart ComfyUI, open **Browse Templates → Extensions → comfyui_dust → dust_image_to_glb**, load an
   image (or `example_workflows/dust_example_teapot.png`) and press **Run**. The GLB lands in
   `ComfyUI/output/3d/`. From a text instead: the **dust_text_to_glb** template. From a loose idea:
   **dust_text_llm_to_glb**, where a local LLM of your choice (default
   [`gemma4_e2b_it_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/gemma-4/resolve/main/text_encoders/gemma4_e2b_it_int8_convrot.safetensors),
   also in `text_encoders/`) rewrites it first.

### Which file for my GPU?

| File | Pick it for |
|---|---|
| `dust-research-v1-9b_int8_convrot.safetensors` | **Default.** 12 GB+ on RTX 30 or newer, 16 GB+ on RTX 20 / GTX 16 / T4 |
| `dust-research-v1-9b_w4a8_gptq.safetensors` | 10–11 GB, RTX 30 or newer only |
| `dust-research-v1-4b_int8_convrot.safetensors` | 8–9 GB; up to 15 GB on RTX 20 / GTX 16 / T4 |
| `dust-research-v1-2b_bf16.safetensors` | under 8 GB, Apple Silicon, CPU |
| `dust-research-v1-9b_bf16.safetensors` | full precision, 24 GB+ |

The quantised files score within 0.02 of bf16 on Sandflow's benchmarks. If the file does not suit the device,
`Dust Generate` suggests another one in the console.

All templates also exist in API format in `example_workflows/api/`, for ComfyUI's `/prompt` endpoint.

## Workflows

Every workflow in `example_workflows/`, with the custom node packs it needs.

| Workflow | What it does | Needs |
|---|---|---|
| [`dust_text_to_glb.json`](example_workflows/dust_text_to_glb.json) | Text → GLB (Dust program, executed in the sandbox). | This repo |
| [`dust_text_llm_to_glb.json`](example_workflows/dust_text_llm_to_glb.json) | Same, with the LLM writing the prompt. | This repo + ComfyUI 0.49+ (native nodes) |
| [`dust_image_to_glb.json`](example_workflows/dust_image_to_glb.json) | Image → GLB. | This repo + ComfyUI 0.49+ (native nodes) |
| [`dust_image_text_to_glb.json`](example_workflows/dust_image_text_to_glb.json) | Image + text → GLB. | This repo + ComfyUI 0.49+ (native nodes) |
| [`dust_3d_flux_h3_video.json`](example_workflows/dust_3d_flux_h3_video.json) | Image or text → GLB → render → image-to-video (MiniMax H3). | This repo + ComfyUI 0.49+ (native nodes, MiniMax H3 models) |
| [`dust_uv_textured.json`](example_workflows/dust_uv_textured.json) | Text → GLB (Dust) → per-part UV unwrap → PBR texture (Tatami) → textured GLB. Blocks are subgraphs. | This repo + [comfyui-glb-uv](https://github.com/maepopi/comfyui-glb-uv) + ComfyUI 0.49+ (Tatami and MiniMax nodes are native) |

### Repos to install

- **This repo** (Dust nodes): <https://github.com/Sandflow-ai/comfyui-dust>
- **comfyui-glb-uv** (unwrap per part, apply PBR maps, load GLB, optional part naming): <https://github.com/maepopi/comfyui-glb-uv>
- **ComfyUI** (native nodes only, no other pack needed): <https://github.com/comfyanonymous/ComfyUI>, version 0.49 or newer. Checked on 0.49.1: CLIPLoader, KSampler, SaveImage, MiniMaxH3ImageConditioning, MarigoldV2PostProcess, SeamlessTiling, ImageOffset, CreateVideo, SaveGLB and the others come from ComfyUI's own `nodes` and `comfy_extras` modules.

### Models

- **Tatami** (PBR maps, LoRAs and Marigold conditioning): <https://huggingface.co/Comfy-Org/Comfy-Tatami> (about 32 GB).
- **MiniMax H3 Image** (texture generation, used by the Tatami text-to-material chain): <https://huggingface.co/Comfy-Org/MiniMax-H3-Image> (about 21 GB, custom licence).
- **MiniMax H3** (video, text encoder): <https://huggingface.co/Comfy-Org/MiniMax-H3>.

The `dust_uv_textured` workflow reads the GLB from `output/3d/` by default. Change the `GLB Load` path to use a GLB unwrapped by hand instead.

## Nodes

- **Dust Views**: 1 to 4 images of the same object, put on white and resized for Dust (at most 512×512).
- **Dust Generate (Image)**: the Dust model from **Load CLIP** and the views from **Dust Views**.
  `order_seed` seeds the shuffle of the views.
- **Dust Generate (Text)**: the Dust model from **Load CLIP** and a text description.
- Both Dust Generate nodes: `form`: `parts` for an
  object (default), `flat` for a single CAD-like part. `temperature`: 0 by default; if the program does
  not run, raise it step by step, up to 0.6. `largest_dimension` (advanced): the object's longest side
  in mm, 0 lets Dust choose. Outputs the `program` and a `receipt` (tokens, speed).
- **Sand3D Execute**: runs the program, returns the GLB and a log. Advanced: `timeout_s` (240),
  `memory_mb` (6144), `strict_booleans` (turn it off for mechanical/CAD parts).

## Prompting

Text **or** images, not both: each has its own Dust Generate node.

**Text**: in English, describing shapes. One sentence is enough: "A coffee mug with a thick curved
handle". For more control, short blocks separated by blank lines: purpose, name, shape, style.

```
A teapot for brewing tea

Teapot

A round bellied body with a domed lid and knob, a long curved spout on one side and a looped handle on the other.

Chunky rounded forms, simplified proportions and bright flat colours give it a toy-like appearance.
```

To get this format from a loose idea in any language, use the **dust_text_llm_to_glb** template: a local
LLM (Qwen 3.5, Qwen3-VL, Gemma 4, Llama or Qwen3, through **Generate Text**) rewrites it first.

**Images**: one whole object, centred, on a plain light background, seen from three-quarters above. Up
to four views of the same object help. A sheet with dimensions sets the size by itself.

**Size**: give `largest_dimension` when you know it. It shapes the design; to only resize, scale the GLB.

## Limits

- Animals, creatures and people rarely come out convincing; large assemblies and busy photos fail more
  often.
- Colours and materials, no image textures.
- A few percent of programs do not run: the log says why; try another view or a higher temperature.

## Security

The program is code, so the pack treats it as untrusted:

1. Checked before it runs: only sand3d and maths modules; files, network and processes are refused.
2. Run in a throwaway process, with an empty environment, a temporary folder, time and memory limits.
3. On Linux with bubblewrap: no network, read-only system. Without bubblewrap, and on Windows and
   macOS, steps 1 and 2 are the protection (the log says so). `DUST_EXEC_SANDBOX=require` refuses to
   run without bubblewrap.

It does not protect against a flaw in Blender itself: only run workflows from people you trust.

## Troubleshooting

- *DLL load failed while importing bpy* (Windows): install the Visual C++ Redistributable.
- Behind a proxy: set `SAND3D_PYTHON` to a Python 3.13 with `pip install bpy==5.2.5 sand3d==1.7.0 trimesh==5.2.2`.
- Out of GPU memory: pick a smaller file. ComfyUI killed: out of system RAM.
- To reinstall the executor, delete `~/.cache/comfyui_dust/` (Linux), `%LOCALAPPDATA%\comfyui_dust\`
  (Windows) or `~/Library/Caches/comfyui_dust/` (macOS).

## Licence

Code: Apache-2.0. Dust weights: CC BY-NC 4.0, see the
[model card](https://huggingface.co/Sandflow/dust-research-v1-comfyui).

Copyright 2026 Sandflow.
