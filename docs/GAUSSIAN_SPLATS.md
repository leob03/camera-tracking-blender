# Gaussian environments from ViPE

Blender add-on **0.6.0** and ComfyUI node pack **0.5.0** add optional Gaussian training to a completed dense environment. Camera solving, witnesses and dense reconstruction work without the Gaussian trainer installed.

## Artist workflow

1. Install `dist/vipe_remote-0.6.3.zip` and restart Blender. The worker also needs the updated node pack and configured trainer below.
2. Solve a shot with **Exclude dynamic categories** enabled. Enable **Dense environment reconstruction**, or use **Results → Add Dense Environment** after solving.
3. Inspect the camera and dense geometry. In the **Gaussian Splat** sub-panel (below Results), choose **Quick preview** or **Quality**, keep **Depth guidance** on (default) and click **Train Gaussian Environment**.
4. The progress bar follows the trainer's steps (30–85%). Follow **Open Live Log**, or the terminal used to launch Blender. Cancel and resume monitoring use the existing job controls.
5. When complete, click **Show Gaussian Splat** to draw it under the job's **Camera Track alignment**, or open **Camera preview**, **Nearby view**, **Masks** and **Output folder**. The downloaded Gaussian asset is `splat/scene.ply` beside this extension job's `result.zip`.

This stage does not repeat tracking or modify the camera, markers, scene alignment or dense geometry. It trains static appearance; the moving subjects are excluded from the image loss. It is never enabled automatically.

| Preset | Steps | Training long edge | Frames | Gaussian limit | Time (16 GB Quadro RTX 5000) |
| --- | --- | --- | --- | --- | --- |
| Quick preview | 10,000 | 1,536 px | every solved frame | 1,000,000 | about 4–5 min |
| Quality | 30,000 | 2,048 px | every solved frame | 3,000,000 | about 30–35 min for 300 frames |

- Shorter runs scale LichtFeld's whole 30k-step schedule (densification, SH growth, learning-rate decay) with `--steps-scaler`; plain `--iter` would stop the schedule halfway and leave densification unfinished.
- Every selected frame trains; none are held out. Shots longer than 400 frames are subsampled evenly. More views reduce floaters and smears; they do not slow each step.
- Image-sequence (EXR) plates are solved from a 1280 px proxy. **Quality** uploads a second, 2048 px proxy of exactly the solved frames (content-addressed and cached like the solve proxy; about 1 MB per frame). Movie plates are already on the worker at full size, so nothing extra is uploaded. Training never upscales the decoded frames.
- **Custom settings** exposes steps, long edge, frame step and Gaussian limit. About 250 MB of PLY per million Gaussians.
- **Depth guidance** (node pack 0.5.5, on by default) computes the solve's full-video depth for every training image (about 1–3 min) and trains with LichtFeld's scale- and shift-invariant depth loss. It keeps walls, floors and ceilings continuous from new angles. Masked objects, real sky and depth edges get no depth prior; ceilings labelled as sky keep theirs when **Keep ceilings** is on. Older workers train without it.

## Viewing the splat in Blender

**Show Gaussian Splat** draws `splat/scene.ply` with the add-on's own viewport splat renderer: the same Gaussian
projection, view-dependent (spherical-harmonic) colour and back-to-front blending as the trainer's previews, so the
viewport looks like **Camera preview**. It adds a light Empty to a **06 Gaussian splat** collection under the job,
parented to the **Camera Track alignment** object, so it follows Set Floor / Origin / Scale. The PLY stays on disk; nothing
large is stored in the `.blend`. While the splat is shown, the dense environment and point cloud are hidden; **Hide
Gaussian Splat** brings them back. It works in any viewport shading mode (Solid is fastest) on Blender 4.4 to 5.2.

- **View-dependent colour**: SH degree 3 matches the previews; 0 is flat colour and lighter on the GPU.
- **Gaussians shown**: draw only the most visible share of Gaussians, for small GPUs.
- **Behind scene objects**: the splat is hidden behind Blender geometry using the viewport depth (on by default).

Measured on a Quadro RTX 5000 (1574×830 viewport, skateboard_alley Quality splat, 2.08M Gaussians): loads in about 5 s;
redraws in about 25 ms (6 ms without the splat), on Blender 4.4 and 5.2.3. Moving the view re-sorts the Gaussians in a
background thread (about 0.2 s for 2M), so navigation never waits on it. Colours match the plate within 1/255 in static
areas. GPU memory is about 150 MB per million Gaussians.

The splat is viewport-only; it does not appear in F12 renders. **Camera preview** is the trainer's render along the
solved camera (how well the splat reproduces the shot); **Nearby view** shifts that path sideways by 2.5% of the scene
depth (how well the 3D holds up away from the original camera).

Loading reads the PLY in the background (about 5–8 s for a 650 MB Quality splat on the share); the viewport shows
"Loading Gaussian splat… %" bottom-left until it draws, or the reason it could not load.

**Open in KIRI 3DGS Render** (shown when that add-on is installed: 4.1.x on Blender 4.4, 5.1.0 on Blender 5.1/5.2)
runs KIRI's own **Import PLY** on the job's splat, places it under the alignment (undoing KIRI's axis conversion so it
sits on the solve), makes it the active object and opens the sidebar on KIRI's **3DGS Render** tab in Edit › Import,
exactly where KIRI's import leaves you. From there use KIRI's tools (camera updates, Render mode, colour, modifiers,
relighting, mesh shadows). The built-in viewer is hidden meanwhile; **Show Gaussian Splat** switches back.

KIRI notes from testing (Ford 2.5M Gaussians, Linux):
- Import takes about a minute; KIRI's EEVEE display is approximate (camera-facing quads, grain or streaks near the
  camera) and the viewport is slow on multi-million splats. Its first display waits 30–60 s for EEVEE shaders.
- KIRI's own GPU renderer (Render mode) draws nothing until a proxy exists, and switching to Render hides the KIRI
  mesh ("Toggle visibility on menu change"), which Create Proxy needs visible. So: Render › Create, unhide the
  KIRI splat (Alt+H) and make it active, **Create Proxy From Visible Active Object**. Render › Render writes final
  frames to KIRI's output folder; it does not draw in the viewport. Works on Blender 5.2 with KIRI 5.1.0 (1M
  Gaussians: 9 s, +1.3 GB RAM; its colours are noisier than the built-in viewer). On Ford (2.5M) an earlier session
  failed to find its shaders and then used more than 14 GB of RAM: it fills its GPU textures through Python lists.
- KIRI stores the whole Gaussian array in the `.blend` (about 240 MB per million Gaussians).

## Worker setup and production deployment

Gaussian training is optional. A worker without the trainer keeps tracking, witnesses and dense working and reports Gaussian training as unavailable. Bringing it to production means four things on the worker, in addition to the existing ViPE worker:

| Item | What is needed |
| --- | --- |
| Node pack | `comfyui_vipe_remote-0.5.0` or later. **No new Python packages**: dataset preparation runs in the existing ViPE environment (NumPy, SciPy, OpenCV); the ComfyUI environment is unchanged. |
| Models | **None new.** Depth guidance runs the dense stage's **Full video depth** models (UniDepth and Video Depth Anything Small, both in the [model manifest](MODELS.md)); cache them even if artists only use the fast dense mode. LichtFeld's optional LPIPS metric is skipped (`--no-download`). The existing camera and dense models are still needed for the parent job. |
| Trainer | A native **LichtFeld Studio** build for the production GPUs (below), started through a wrapper script. |
| Worker JSON | `"lichtfeld_executable": "/opt/lichtfeld/launch.sh"`; restart ComfyUI when its queue is empty. |

### Build LichtFeld for the production image

Tested source: [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio) revision `c72a0d8554a33371ccd97df1e9fbe480d0981fdd` (0.5.3 development snapshot, 2026-09-30). Other revisions are untested; the stage needs `--headless`, `--strategy mrnf`, `--mask-mode ignore`, `--centralize off`, `--min-track-length 0`, `--steps-scaler`, `--no-download`, PLY export and `--render-camera-path/--render-load/--render-output` (check the build's `--help`).

The reference build used:

- CUDA toolkit **12.8.93**, plus the packages `libnvjpeg-static`, `cuda-nvtx`, `cuda-nvtx-dev`, `cuda-profiler-api` and `cuda-nvml-dev`.
- GCC/G++ **14** as both host and CUDA host compiler, CMake preset `linux-release`, vcpkg `a42757564758c60651ebc616d9b000b7b91249ef`. vcpkg downloads LichtFeld's C++ dependencies, so build in the Internet-connected image stage; the trainer itself runs offline.
- A clean environment: no Conda/virtualenv compiler, linker, `CMAKE_PREFIX_PATH`, `LD_LIBRARY_PATH` or `PYTHONPATH` variables leaking into the build.

```bash
export VCPKG_ROOT=/opt/vcpkg CUDA_HOME=/usr/local/cuda-12.8
cmake --preset linux-release \
  -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 \
  -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=g++-14 \
  -DCUDAToolkit_ROOT=$CUDA_HOME \
  -DCMAKE_CUDA_ARCHITECTURES="75;86;89;90"
cmake --build build-linux-release -j8
```

**Set `CMAKE_CUDA_ARCHITECTURES` for the production GPUs.** The reference build used `native`, which compiled only for the build machine's GPU (Quadro RTX 5000, compute capability 7.5); that binary does not run its kernels on other GPU generations. List the capabilities of every worker GPU type, for example 86 (RTX A-series / A40), 89 (L4, L40S, RTX Ada) or 90 (H100).

Runtime requirements:

- An NVIDIA driver that supports CUDA 12.8 (R570 or newer). `libcuda.so.1` comes from the driver / container runtime.
- Ship the whole `build-linux-release` directory (the `LichtFeld-Studio` binary, its `liblfs_*.so`, `libnvimgcodec`, OpenMesh and vcpkg libraries), plus the CUDA runtime `libcudart.so.12` and `libcurand.so.10`. If the base image's libstdc++ is older than GCC 14's, ship GCC 14's `libstdc++.so.6`, `libgomp.so.1` and `libgcc_s.so.1` too.
- The binary links GTK 3, X11/XCB, Wayland client, cairo/pango, fontconfig, libepoxy and libxkbcommon even in headless use, so those **libraries** must be installed (on Ubuntu, `libgtk-3-0` or `libgtk-3-0t64` pulls in most of them). **No display or X server is needed**: on 2026-10-30, training and the preview render both ran with `DISPLAY` unset, CUDA only. Check with `ldd build-linux-release/LichtFeld-Studio | grep "not found"`.
- LichtFeld is GPL-3.0-or-later. Keep its license and the source revision and build settings with the image; this repository does not redistribute the binary.

Wrapper (`lichtfeld_executable` must point at an executable that accepts LichtFeld's arguments). The stage sets `LFS_HOME` and `XDG_CACHE_HOME` to job-local directories itself:

```bash
#!/usr/bin/env bash
set -euo pipefail
root=/opt/lichtfeld
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$root/build-linux-release:$root/cuda-lib"
exec "$root/build-linux-release/LichtFeld-Studio" "$@"
```

### Capacity

- GPU memory: Quality (2.1M Gaussians at 2048 px) trained on a 16 GiB Quadro RTX 5000. Times: Quick about 4–5 min, Quality about 30–35 min for 300 frames on that card; one training uses the whole GPU, like the other stages.
- Scratch: at least 5 GiB free at startup; the existing disk/RAM guards apply. Datasets and training outputs are kept in the job directory for diagnosis; the 1+ GB checkpoint is deleted after export.
- Transfer: the camera part of the result stays within 500 MiB; the Gaussian PLY has its own 2.9 GiB budget (about 250 MB per million Gaussians; 1M ≈ 230 MB bundle, Quality ≈ 0.5–0.65 GB). Blender downloads the result through ComfyUI `/view`, so **the gateway must allow downloads of about 3.4 GiB** and long transfer times.
- Cancellation stops the worker process group, including LichtFeld.

### Verify a deployment

1. `GET /vipe/capabilities` returns `"splat_jobs": "ViPESplatJob"` (it is `null` when `lichtfeld_executable` is empty).
2. Run `workflows/ViPE Train Gaussian Environment.json` (or **Train Gaussian Environment** in Blender) on a completed dense job with the **Quick** preset. The job log shows `Training Gaussian splat (step N of M)` and the job ends with a `splat/scene.ply`, camera preview and nearby preview.
3. In Blender, **Show Gaussian Splat** draws it on the solve and **Camera preview** plays the trainer's render.

Keep the parent source movie, dense result and `solve_masks.zip` available: the splat job follows explicit parent job IDs to find the retained masks. It rejects missing masks, masking-disabled solves, distorted cameras and changed source bytes. Only pinhole solves are supported; undistortion is a future addition.

### ComfyUI directly

Load `workflows/ViPE Train Gaussian Environment.json`. Paste the ID of a completed job whose result includes dense geometry. Leave `request_id` empty for a fresh ID on every Run. A dense extension has its own ID; the original camera job may not contain the later dense result.

For DCC bridge integration, `GET /vipe/capabilities` advertises `splat_jobs: "ViPESplatJob"` when the optional trainer is configured. Submit this single-node API prompt:

```json
{
  "1": {
    "class_type": "ViPESplatJob",
    "inputs": {
      "parent_job_id": "<completed-dense-job-uuid>",
      "request_id": "<new-job-uuid>",
      "splat_preset": "quality"
    }
  }
}
```

Omitted fields take the preset's values; `splat_iterations`, `splat_max_dimension`, `splat_frame_step` and `splat_max_gaussians` override them, and `splat_training_video` / `splat_training_sha256` name an optional uploaded training plate (a movie or a proxy-frame ZIP of exactly the solved frames). Use the same prompt ID, log, cancellation, history and download handling as tracking. Bundle version 4 adds five declared, checksummed files under `splat/`. Older add-ons must be upgraded to read it. The native trainer is never run on the artist machine.

## What the stage does

1. Extract source images for the solved frame selection and scale the final per-frame intrinsics to their dimensions.
2. Convert the final ViPE camera-to-world poses to COLMAP-format camera records. **COLMAP is only an interchange format here; no COLMAP camera solve runs.** Training keeps the supplied cameras fixed.
3. Create image-loss masks from the retained TrackAnything exclusions. Dynamic exclusions are slightly dilated; sky remains eligible for appearance learning. Excluded pixels are ignored in the loss, not painted into the training image.
4. Project dense samples into the other retained depth views. Keep samples agreeing with at least two views within 6% depth, reject sufficiently contradictory free-space samples, deduplicate spatially and cap them at 400,000, then add the post-BA native map. Occluded points behind an observed surface are not treated as free-space errors.
5. Train LichtFeld’s MRNF strategy with those points as initialization, image masks and fixed cameras. **Depth initializes and filters the geometry.** With **Depth guidance** (node pack 0.5.5), `splat_depth.py` also writes a 16-bit depth prior per training image (`depth/<image>.png`, 0 = no prior; full-video depth, static pixels only, depth edges dropped) and LichtFeld trains with `--use-depth-loss --depth-loss-mode ssi-depth`, fitting each prior's scale and shift per frame.
6. Export the Gaussian PLY and render two previews: the solved trajectory and the same trajectory displaced sideways by 2.5% of the median dense depth. Verify that `camera.npz` remains byte-identical, then package the outputs.

Training preserves separate `fx/fy`, principal points and animated intrinsics. LichtFeld’s cinematic preview interface uses a centered camera and vertical field of view, with an integer output frame rate; previews are therefore approximate when a solve has off-center or strongly unequal intrinsics. The exact training camera records are retained in the worker dataset.

### Coordinates

Dataset cameras and points use the ViPE world (OpenCV axes). LichtFeld flips world Y and Z internally, but the exported PLY is back in the ViPE world: parent it under the job's **Camera Track alignment** object with an identity transform, exactly like the dense samples. (Verified on the Ford and skateboard_alley splats against their seed points; an extra 180° X rotation puts the splat upside down.) Only LichtFeld's render camera paths use the flipped world and OpenGL camera axes: position = F·C, rotation = F·R·F with F = diag(1, −1, −1).

## Preset A/B on skateboard_alley — 2026-10-27

Same ViPE solve and 12-view dense result; all runs score the same 14 held-out source frames (0, 24, …, 312), masked to static pixels and compared at 1536 px. Holding frames out is for this comparison only; the presets train on every frame.

| Run | Views | Training size | Steps | Gaussians | Masked PSNR | SSIM | Trainer time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| First prototype (every 3rd frame, 15k steps of a 30k schedule) | 92 | 1536 × 810 | 15,000 | 1.0M (limit) | 32.71 dB | 0.957 | 274 s |
| **Quick preview** | 304 | 1536 × 810 | 10,000 (scaled schedule) | 1.0M | 34.79 dB | 0.963 | 250 s |
| **Quality** | 304 | 2048 × 1080 | 30,000 | 2.08M | 36.44 dB | 0.969 | 1,934 s |

Quality at its 15k checkpoint scored 33.7 dB (LichtFeld, 2048 px): the second half of the schedule is where most of the gain comes from, which is why Quick scales the schedule instead of stopping early. Quality's PLY is 515 MB.

## First skateboard_alley result — 2026-10-26

- Reused the existing 318-frame, 24 fps solve and 12-view dense reconstruction; no new camera or dense inference was needed.
- 106 training-dataset images at 1536 × 810; 14 held out of photometric fitting and 92 used for training.
- 493,722 dense samples → 446,044 passing depth consistency → 150,000 initialization points.
- 15,000 iterations, one million final Gaussians, approximately **264 seconds of trainer runtime** on the local Quadro RTX 5000. This excludes the earlier camera/dense solve, preparation, rendering, transfer and Blender import.
- The corridor remains recognizable along the moving camera and a small sideways offset. Skateboarders are largely removed. Floor smears, residual board/shadow artifacts and late left-wall distortions remain. The saved masks exclude part of that wall late in the shot.
- Preserved this first result for visual review. No parameter search or score-driven tuning was performed.

A separate 100-iteration real ComfyUI job verified submission, training, both previews, download and version-4 import. A cancellation test terminated the worker, stage and trainer processes. The actual Blender training operator also passed a second API test, including live logs, download and attachment. Blender 4.4 imported and reattached the full-quality result without duplicating geometry or changing the camera. Synthetic tests cover 180° camera rotations, anisotropic image scaling, packed masks, depth consistency and offline CLI settings.

The held-out images are held out only from appearance fitting: ViPE estimated cameras and depths using the full shot. These are not fully unseen reconstruction views. There is no matched COLMAP baseline yet, so this experiment does not establish that ViPE is superior to COLMAP. Nerfstudio and gsplat can also consume external cameras; we selected LichtFeld because its existing native build supplied the needed training, masks, PLY export and preview rendering.

## Next improvements to review together

- Repair the late-shot wall exclusion and include moving skateboards and shadows where appropriate. Compare saved masks and previews before increasing iterations.
- Depth guidance is in (0.5.5). Next: surface-normal guidance (MoGe-2 normals, a new model) and stronger consistency filtering if floaters persist; avoid forcing uncertain depth onto the trainer.
- Add lens undistortion, more careful exposure handling and representative keyframe selection.
- Run a controlled comparison using the same images, masks, renderer and budget with ViPE versus alternative camera/point initialization.
- Render the splat through the solved camera for compositing (the viewport viewer does not appear in F12 renders).
