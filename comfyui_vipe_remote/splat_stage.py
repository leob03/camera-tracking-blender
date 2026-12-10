"""Train and review a static Gaussian environment with a separately installed LichtFeld."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from worker import digest, write_status
from splat_dataset import prepare_dataset


# Quick: a preview from the uploaded solve plate. Quality: the full schedule at higher resolution and density.
PRESETS = {
    "quick": {"splat_iterations": 10000, "splat_max_dimension": 1536, "splat_frame_step": 1, "splat_max_gaussians": 1000000},
    "quality": {"splat_iterations": 30000, "splat_max_dimension": 2048, "splat_frame_step": 1, "splat_max_gaussians": 3000000},
}
LIMITS = {
    "splat_iterations": (100, 60000),
    "splat_max_dimension": (256, 4096),
    "splat_frame_step": (1, 20),
    "splat_max_gaussians": (50000, 6000000),
}
DEPTH_INPUTS = ("plate.mp4", "depth_context.npz", "native_slam_map.pt", "solve_masks.zip")  # retained by the camera solve
SCHEDULE_ITERATIONS = 30000  # LichtFeld's MRNF schedule is defined for 30k steps; --steps-scaler shrinks all of it
TRAINING_STEP = re.compile(rb"(\d+)/(\d+) \| Loss")  # LichtFeld's progress bar: "... 1200/10000 | Loss: 0.04 | Splats: ..."


def settings_checked(settings):
    preset = settings.get("splat_preset", "quick")
    if preset not in PRESETS:
        raise ValueError("Invalid splat_preset")
    result = {"splat_preset": preset}
    for key, default in PRESETS[preset].items():
        v = settings.get(key, default)
        if type(v) is not int or not LIMITS[key][0] <= v <= LIMITS[key][1]:
            raise ValueError("Invalid " + key)
        result[key] = v
    # Depth guidance (node pack 0.5.5): off unless asked for, so a request from an older add-on trains as before.
    depth = settings.get("splat_depth_guidance", False)
    if type(depth) is not bool:
        raise ValueError("Invalid splat_depth_guidance")
    result["splat_depth_guidance"] = depth
    return result


def trainer_command(executable, dataset, run, settings):
    s = settings_checked(settings)
    # Scale-and-shift-invariant depth loss on DATASET/depth/*.png (splat_depth.py); 0 pixels carry no prior.
    depth = ["--use-depth-loss", "--depth-loss-mode", "ssi-depth"] if s["splat_depth_guidance"] else []
    return [
        str(executable),
        "--headless",
        "--no-splash",
        "--safe-mode",
        "--no-download",
        "-d",
        str(dataset),
        "-o",
        str(run),
        # Shorter runs scale the whole schedule (densification, SH growth, LR decay), not just stop early.
        "--iter",
        str(SCHEDULE_ITERATIONS),
        "--steps-scaler",
        f"{s['splat_iterations'] / SCHEDULE_ITERATIONS:.6g}",
        "--strategy",
        "mrnf",
        "-r",
        "1",
        "--max-width",
        str(s["splat_max_dimension"]),
        "--mask-mode",
        "ignore",
        "--min-track-length",
        "0",
        "--centralize",
        "off",
        "--max-cap",
        str(s["splat_max_gaussians"]),
        "--enable-mip",
        "--background-improvements",
        "--no-normal-auto-generate",
        "--export",
        "ply",
        "--output-name",
        "scene",
        *depth,
    ]


def scratch_bytes(settings):
    """Worker disk a job needs at its peak: JPEG views, the trainer checkpoint and the PLY plus its result copy."""
    ply = settings["splat_max_gaussians"] * 248  # 62 float properties per Gaussian
    long_edge = settings["splat_max_dimension"]
    views = 400 // settings["splat_frame_step"] + 1
    depth = views * long_edge * long_edge * 0.56 * 2 if settings.get("splat_depth_guidance") else 0  # 16-bit PNG priors
    return 1024**3 + views * long_edge * long_edge * 0.56 * 0.4 + depth + 4 * ply


def run_trainer(command, cwd, env, on_step):
    """Run LichtFeld, passing its output through to the worker log and reporting its step counter."""
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail = b""
    for chunk in iter(lambda: process.stdout.read1(65536), b""):
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
        tail = (tail + chunk)[-1024:]
        steps = TRAINING_STEP.findall(tail)
        if steps:
            on_step(*map(int, steps[-1]))
    if process.wait():
        raise subprocess.CalledProcessError(process.returncode, command)


def run(request_path, config_path):
    request = json.loads(request_path.read_text())
    cfg = json.loads(config_path.read_text())
    work = request_path.parent
    out = Path(request["output"])
    s = settings_checked(request["settings"])
    executable = Path(cfg.get("lichtfeld_executable", ""))
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError(
            "Configure lichtfeld_executable on the worker before training splats."
        )
    if s["splat_depth_guidance"]:
        missing = [name for name in DEPTH_INPUTS if not (work / name).is_file()]
        if missing:
            raise ValueError(
                "Depth guidance needs the camera solve's retained files (" + ", ".join(missing)
                + "). Untick Depth guidance, or resubmit the camera solve and add Dense Environment again."
            )
    needed = scratch_bytes(s)
    if shutil.disk_usage(work).free < needed:
        raise RuntimeError(
            f"Splat training needs about {needed / 1024**3:.1f} GiB free on its work filesystem."
        )
    start = time.monotonic()
    before = digest(out / "camera.npz")
    if digest(Path(request["source"])) != request["source_sha256"]:
        raise ValueError("The source plate changed after the camera solve.")
    write_status(work, "running", "Preparing splat training dataset", 10)
    dataset = work / "splat_dataset"
    training = request.get("training_source")
    if training and digest(Path(training)) != request["training_sha256"]:
        raise ValueError("The uploaded training plate changed; train again.")
    report = prepare_dataset(
        out,
        request["source"],
        work / "solve_masks.zip",
        dataset,
        s,
        progress=lambda msg: print("[ViPE splat] " + msg, flush=True),
        training_source=training,
    )
    depth = None
    if s["splat_depth_guidance"]:
        write_status(work, "running", "Computing depth guidance", 12)
        flags = [] if request["settings"].get("dense_keep_ceilings", True) else ["--no-keep-ceilings"]
        # Its own process: the depth models release the GPU before LichtFeld starts.
        subprocess.run([sys.executable, str(Path(__file__).with_name("splat_depth.py")), "--work", str(work),
                        "--dataset", str(dataset), *flags], check=True)
        depth = json.loads((dataset / "depth.json").read_text())["summary"]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(
        LFS_HOME=str(work / "splat_home"),
        XDG_CACHE_HOME=str(work / "splat_cache"),
        OMP_NUM_THREADS=str(cfg.get("cpu_threads", 2)),
        OPENBLAS_NUM_THREADS="2",
        PYTHONNOUSERSITE="1",
    )
    run_dir = work / "splat_training"
    command = trainer_command(executable, dataset, run_dir, s)
    write_status(work, "running", "Training Gaussian splat", 30)
    print("[ViPE splat] Command: " + json.dumps(command), flush=True)
    shown = [30]

    def on_step(step, total):
        progress = 30 + 55 * min(step, total) // max(total, 1)  # training spans 30-85%
        if progress != shown[0]:
            shown[0] = progress
            write_status(work, "running", f"Training Gaussian splat (step {step:,} of {total:,})", progress)

    run_trainer(command, work, env, on_step)
    ply = run_dir / "scene.ply"
    if not ply.is_file():
        alternate = run_dir / f"splat_{s['splat_iterations']}.ply"
        if alternate.is_file():
            ply = alternate
        else:
            raise RuntimeError("LichtFeld completed without the expected Gaussian PLY.")
    # The trainer's project checkpoint is over a gigabyte and is never part of the result.
    (run_dir / "project.licht").unlink(missing_ok=True)
    target = out / "splat"
    target.mkdir(exist_ok=True)
    shutil.move(ply, target / "scene.ply")  # up to ~3 GB; never kept twice on the worker
    shutil.copyfile(dataset / "masks_preview.jpg", target / "masks_preview.jpg")
    shutil.copyfile(dataset / "dataset.json", target / "dataset.json")
    write_status(work, "running", "Rendering Gaussian splat previews", 85)
    width, height = report["width"], report["height"]
    preview_scale = min(1.0, 1280 / width)
    width = max(2, round(width * preview_scale / 2) * 2)
    height = max(2, round(height * preview_scale / 2) * 2)
    for source, name in [
        ("camera_path.json", "camera_preview.mp4"),
        ("nearby_path.json", "nearby_preview.mp4"),
    ]:
        command = [
            str(executable),
            "--render-camera-path",
            str(dataset / source),
            "--render-load",
            str(target / "scene.ply"),
            "--render-output",
            str(target / name),
            "--render-width",
            str(width),
            "--render-height",
            str(height),
            "--render-fps",
            str(max(1, round(report["fps"]))),
            "--render-crf",
            "18",
            "--no-download",
        ]
        subprocess.run(command, cwd=work, env=env, check=True)
    if digest(out / "camera.npz") != before:
        raise RuntimeError("Splat stage changed the solved camera.")
    m = json.loads((out / "result.json").read_text())
    m["version"] = 4
    m["splat"] = dict(
        schema="vipe-gaussian-splat",
        version=1,
        trainer="LichtFeld Studio",
        strategy="mrnf",
        file="splat/scene.ply",
        previews=["splat/camera_preview.mp4", "splat/nearby_preview.mp4"],
        mask_preview="splat/masks_preview.jpg",
        dataset_report="splat/dataset.json",
        camera_sha256=before,
        camera_unchanged=True,
        settings=s,
        elapsed_seconds=time.monotonic() - start,
        coordinates="ViPE world (OpenCV), like the dense samples: parent under the ViPE alignment object with an identity transform",
        training_plate=report["training_plate"],
        views=report["count"],
        training_size=[report["width"], report["height"]],
        depth_guidance=depth,
        note="Static scene appearance. Moving subjects are ignored. Depth initializes geometry"
        + ("; the solve's full-video depth also guides training (scale-invariant depth loss)" if depth else "; no depth loss")
        + "; no camera refinement.",
    )
    for name in [
        "scene.ply",
        "camera_preview.mp4",
        "nearby_preview.mp4",
        "masks_preview.jpg",
        "dataset.json",
    ]:
        f = target / name
        m["files"]["splat/" + name] = {"sha256": digest(f), "bytes": f.stat().st_size}
    if sum(x["bytes"] for name, x in m["files"].items() if not name.startswith("splat/")) > 500 * 1024**2:
        raise RuntimeError("The camera result exceeds the 500 MiB bundle budget.")
    if m["files"]["splat/scene.ply"]["bytes"] > 2900 * 1024**2:
        raise RuntimeError("The Gaussian PLY exceeds the 2.9 GiB transfer budget; lower the Gaussian limit.")
    (out / "result.json").write_text(json.dumps(m, indent=2))
    write_status(work, "running", "Gaussian splat and previews ready", 94)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--request", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    run(a.request, a.config)
