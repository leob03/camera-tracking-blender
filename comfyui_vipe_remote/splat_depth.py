"""Depth guidance for splat training: the dense stage's full-video depth, written as LichtFeld depth priors.

splat_stage.py runs this in its own process, so the depth models leave the GPU before LichtFeld starts:
    python splat_depth.py --work WORK --dataset DATASET [--no-keep-ceilings]
Writes DATASET/depth/<image>.png for every training image (16-bit; 0 = no prior there) and DATASET/depth.json.

Splat study, November 2026: this depth gave the most continuous walls, floors and ceilings in new views (skateboard
alley, boxing) and did no harm on an aerial shot (Ford). LichtFeld fits each map's scale and shift per frame
(--depth-loss-mode ssi-depth), so only the depth's shape matters.
"""
import argparse
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np

from dense_stage import NEAR_SKY_FACTOR, frozen_inputs, load_frozen_slam, read_masks
from worker import write_status

MODEL = "adaptive_unidepth-l_svda"  # the dense stage's "Full video depth" mode
EDGE = 0.1  # leave out pixels where the 3x3 depth spread exceeds 10% of the depth: edges blur two surfaces together


def depth_prior(depth, train_mask, sky, keep_ceilings=True):
    """One training image's depth prior: uint16 depth / (frame's 99.9th percentile), 0 where there is no prior.

    depth: metric depth at any size; train_mask: the training image's mask (True = static, trained); sky: the solve's sky
    mask at any size. Kept: static, finite, positive depth, away from depth edges and mask borders. Sky-labelled pixels
    are kept only when keep_ceilings and within NEAR_SKY_FACTOR x the frame's median static depth (indoor ceilings);
    real sky is far, or at the depth model's limit, and gets no prior.
    """
    h, w = train_mask.shape
    depth = cv2.resize(np.asarray(depth, np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    sky = cv2.resize(np.asarray(sky, np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    with np.errstate(invalid="ignore"):
        valid = train_mask & np.isfinite(depth) & (depth > 0)
        static = valid & ~sky
        if keep_ceilings and static.any():
            valid &= ~sky | (depth <= NEAR_SKY_FACTOR * float(np.median(depth[static])))
        else:
            valid &= ~sky
        safe = np.where(valid, depth, 0).astype(np.float32)
        kernel = np.ones((3, 3), np.uint8)
        valid &= (cv2.dilate(safe, kernel) - cv2.erode(safe, kernel)) <= EDGE * depth
    top = float(np.percentile(depth[valid], 99.9)) if valid.any() else 1.0
    value = np.clip(np.where(valid, depth, 0) / top, 0, 1)
    png = np.where(valid, np.maximum(np.rint(value * 65535), 1), 0).astype(np.uint16)
    stats = dict(valid=float(valid.mean()), sky=float(sky.mean()), sky_kept=float((sky & valid).sum() / max(int(sky.sum()), 1)))
    return png, stats


def run(work, dataset, keep_ceilings=True):
    import torch
    from vipe.pipeline.processors import AdaptiveDepthProcessor
    from vipe.streams.base import ProcessedVideoStream
    from vipe.streams.raw_mp4_stream import RawMp4Stream
    from vipe.utils.logging import configure_logging

    request = json.loads((work / "request.json").read_text())
    report = json.loads((dataset / "dataset.json").read_text())
    # Training image j (1-based, as named by splat_dataset.prepare_dataset) is solved frame frame_indices[j - 1].
    names = {int(i): f"{j:06d}" for j, i in enumerate(report["frame_indices"], 1)}
    out = dataset / "depth"
    out.mkdir(exist_ok=True)
    started = time.monotonic()
    torch.set_num_threads(2)
    configure_logging()
    slam, intrinsic = load_frozen_slam(work)
    frames = []
    with zipfile.ZipFile(work / "solve_masks.zip") as masks:
        stream = ProcessedVideoStream(RawMp4Stream(work / "plate.mp4"), [frozen_inputs(slam, intrinsic, masks), AdaptiveDepthProcessor(slam)])
        for index, frame in enumerate(stream):
            if index not in names:
                continue
            name = names[index]
            train_mask = cv2.imread(str(dataset / "masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE) > 0
            _, sky, _ = read_masks(masks.read(f"{index:06d}.npz"))
            png, stats = depth_prior(frame.metric_depth.detach().float().cpu().numpy(), train_mask, sky, keep_ceilings)
            if not cv2.imwrite(str(out / f"{name}.png"), png):
                raise RuntimeError(f"Could not write the depth prior for frame {index}.")
            frames.append(dict(frame_index=index, **{k: round(v, 4) for k, v in stats.items()}))
            if len(frames) % 20 == 0 or len(frames) == len(names):
                print(f"[ViPE splat] Depth guidance {len(frames)}/{len(names)}", flush=True)
                write_status(work, "running", f"Depth guidance (frame {len(frames)} of {len(names)})", 12 + 16 * len(frames) // len(names))
    if len(frames) != len(names):
        raise RuntimeError(f"Depth guidance covered {len(frames)} of {len(names)} training images.")
    summary = dict(model=MODEL, loss="ssi-depth", keep_ceilings=keep_ceilings, near_sky_factor=NEAR_SKY_FACTOR, edge_limit=EDGE,
                   frames=len(frames), valid_mean=round(float(np.mean([f["valid"] for f in frames])), 4),
                   sky_kept_mean=round(float(np.mean([f["sky_kept"] for f in frames])), 4),
                   seconds=round(time.monotonic() - started, 1), job=request.get("job_id"))
    (dataset / "depth.json").write_text(json.dumps(dict(summary=summary, frames=frames), indent=1))
    print("[ViPE splat] Depth guidance ready: " + json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--no-keep-ceilings", action="store_true")
    a = p.parse_args()
    run(a.work, a.dataset, keep_ceilings=not a.no_keep_ceilings)
