# Changes

## Blender add-on 0.6.3 / ComfyUI node pack 0.5.5

- **Depth guidance** (Gaussian Splat option, on by default). Before training, the worker computes the camera solve's full-video depth (the same depth as Dense environment's **Full video depth** mode) for every training image and LichtFeld uses it as a scale- and shift-invariant depth loss (`--use-depth-loss --depth-loss-mode ssi-depth`). In the November splat study this kept walls, floors and ceilings continuous from new angles (skateboard alley, boxing) and did no harm on an aerial shot (Ford).
- Depth priors cover static pixels only: masked objects, real sky, depth edges and frame borders get no prior. Indoor ceilings that the sky detector labels as sky keep their prior when **Keep ceilings** is on (same 2.5x median-depth rule as the dense environment).
- Adds about 1-3 minutes on the worker (Ford, 128 training images: 112 s on a Quadro RTX 5000). The splat manifest records the depth model, coverage and time under `depth_guidance`.
- Needs the camera job's retained `plate.mp4`, `depth_context.npz` and `native_slam_map.pt` (kept by every 0.5.x solve); if they are gone, untick **Depth guidance** or resubmit the camera solve.
- **No new model files**: it uses UniDepth (camera solve) and Video Depth Anything Small (dense environment), both already in the model manifest. Offline workers that only ever ran the sampled (fast) dense mode must still have the Video Depth Anything Small weights cached.
- Older workers (node pack 0.5.4 and earlier) do not advertise the option; the add-on leaves it out and they train without depth guidance, as before.
- Possible follow-up: surface-normal guidance (MoGe-2 normals, `--use-normal-loss`) would need a new model on the worker.

## ComfyUI node pack 0.5.4

- Fix camera jobs failing with "Video preparation produced N-1 decoded frames" on 23.976 and 29.97 fps plates (for example 97 frames at 24000/1001, or the 137-frame 29.97 fps barnab clip). 0.5.2 fixed the same symptom at whole-number frame rates, but the MP4 edit list is also rounded at the movie timescale (1/1000 s), which still cut the last frame at fractional rates. The prepared plate is now written without an edit list; it is read frame by frame, so nothing else changes.
- Existing camera solves are still reused: reuse is keyed on the source and the solve settings, and a reused solve keeps its own prepared plate.

## Blender add-on 0.6.2 / ComfyUI node pack 0.5.3

- **Keep ceilings** (Dense environment option, on by default). ViPE's sky detector also labels indoor ceilings, walls and pipes as sky (boxing: 62% of the frame), so the dense environment, and with it the Gaussian splat's starting points, lost most of the room. Sky-labelled pixels whose depth is within 2.5x the view's median scene depth are now kept; distant real sky (Ford: 3.5-45x the median) is still left out. In the splat study, boxing went from 87k to 472k Gaussians with a visibly more solid ceiling.
- The dense manifest records the setting and, per view, the fraction of sky-labelled pixels kept.
- Older workers ignore the option (they keep dropping all sky); the camera solve and its reuse are unaffected.

## ComfyUI node pack 0.5.2

- Fix camera jobs failing with "Video preparation produced 87 decoded frames; expected 88" on some clips. The prepared plate's MP4 edit list was rounded at the muxer's default track timescale and cut the last frame; it depends only on frame rate and frame count (e.g. 88 frames at 30 fps, 61 at 24 fps, 100 at 60 fps). The plate now uses a timescale that is a multiple of the frame rate.
- Plates that already prepared correctly are frame- and timestamp-identical (framemd5), so existing camera solves are still reused.
- ffmpeg no longer reads standard input during preparation.

## Blender add-on 0.6.1

- The add-on is now called **Camera Track** (sidebar tab, panel, Preferences). New imports are named `Camera Track | <shot> | <job>` with a **Camera Track alignment** object; scenes and settings from earlier versions keep working.
- Resubmitting a shot whose camera solve the worker reuses (same plate and solve settings) adds the newly requested outputs (review witnesses, dense environment) to the existing collection instead of creating a second copy of the camera, tracks and cloud. A changed solve, or a changed start frame, scene scale, marker count, point limit or filmback, still imports as a new collection.
- After an import, the Outliner shows the job collection with its groups (01 Camera and source plate, 02 Static tracks, ...) closed.

## ComfyUI node pack 0.5.1

- Fix preparation failures on MP4s whose stored sample count differs from the frames exposed by their playback edit list. Source ranges now use decoded display frames.
- Verify constant cadence from decoded timestamps before using the nominal frame rate. Preserve exact rational timing and one prepared frame per selected source frame; retain count and rate guards.
- Record the original metadata and preparation method in the result. Bump the solve-cache recipe so a prior solve with different frame indexing or timing is not reused.
- Validated the affected hand_signs clip: 338 stored samples, 323 displayed frames at 60 fps; full and trimmed preparation passed. Fractional-rate tests verified both timing and selected frame identity.

## Blender add-on 0.6.0 / ComfyUI node pack 0.5.0

- **Train Gaussian Environment** extends a completed dense job using LichtFeld on the worker. Uses frozen ViPE cameras, retained motion masks and filtered dense initialization points plus the native map; no new camera solve.
- **Quick preview** and **Quality** presets. Quick: 10k steps, 1536 px, up to 1M Gaussians. Quality: the full 30k schedule, 2048 px, up to 3M Gaussians; image-sequence (EXR) plates upload a 2048 px training plate of the solved frames, since the solve proxy is only 1280 px. Shorter runs scale LichtFeld's whole schedule instead of stopping it early. Every solved frame trains (long shots are subsampled to 400 views); none are held out. Optional custom settings.
- Splat controls live in their own **Gaussian Splat** sub-panel. Every sub-panel now starts closed.
- **Show / Hide Gaussian Splat** draws the PLY with a built-in viewport splat renderer (3DGS projection, SH colour, sorted blending; looks like the trainer's previews, about 25 ms per redraw for 2M Gaussians on a Quadro RTX 5000) under the job's ViPE alignment, on Blender 4.4 to 5.2. The PLY stays on disk; the dense environment and point cloud hide while it is shown. Options: view-dependent colour (SH degree), Gaussians shown, behind scene objects.
- **Open in KIRI 3DGS Render** runs KIRI's Import PLY on the splat, places it on the solve and opens KIRI's 3DGS Render tab, for editing and relighting.
- The progress bar follows the trainer's steps instead of staying at 30% for the whole training.
- Version-4 bundles include the Gaussian PLY, camera and nearby-view previews, mask sheet and dataset report; the splat has its own 3 GiB transfer budget. The 1+ GB trainer checkpoint is deleted on the worker after export.
- Plate compositor works on Blender 5 (compositor node groups); the add-on is tested on Blender 4.4, 5.1.1 and 5.2.3 LTS.
- **Hide / Show Markers in Renders** no longer fails on Blender 5.2. Show Gaussian Splat recovers scenes made by earlier builds and always shows the latest training.
- Docs: production deployment checklist for the Gaussian trainer (LichtFeld build, GPU architectures, runtime libraries, gateway download size).
- Added a directly loadable ComfyUI workflow, offline worker setup guide, coordinate and geometry tests, and Blender attachment, viewing and end-to-end tests.

## Blender add-on 0.5.2

- The plate is visible with the markers everywhere: transparent film for Rendered/Material Preview views, and the plate composited under renders (only when the scene has no compositor setup of its own). F12 / Render Animation no longer give a black image.
- Static tracks get bright, render-visible marker crosses; review crosses render too. **Hide / Show Markers in Renders** toggle in Results.
- The scene view transform is set to Standard so the plate looks the same in viewport and renders.

## Blender add-on 0.5.1 / ComfyUI node pack 0.4.1

- Resubmitting reuses the earlier camera solve when the plate and solve settings are unchanged; only newly requested outputs run (for example dense or review witnesses).
- **Add Dense Environment** in Results adds dense geometry to a finished job and merges it into the scene, like Run Review Witnesses.
- **Show / Hide Dense Environment** toggle.
- Timeline, Dope Sheet and Graph Editors are framed to the imported frames after an import.
- Image-sequence proxies are byte-identical when rebuilt and cached in the download folder, so resubmitting the same frames skips both the proxy build and the upload.
- Clearer description of the per-frame review error.

## Blender add-on 0.5.0 / ComfyUI node pack 0.4.0

Workflow
- Plates already on the worker are not uploaded again: the add-on hashes locally and the worker stores uploads by SHA256.
- Review witnesses are off by default and can be added later to a finished job (**Run Review Witnesses**) without solving again; the result merges into the existing scene.
- Dense environment defaults to a fast mode that computes depth only for the 12 kept views (the original full-video mode remains available).
- EXR (and other image-sequence) plates: the add-on builds a tone-mapped proxy at the processing size (OpenImageIO + OpenColorIO in Blender), uploads it as a frame archive and keeps it locally for fast background playback. The camera is reported in original plate pixels and the timeline starts at the sequence's first frame.
- Live stage detail (SLAM pass percentage, CoTracker window, dense view) in Blender's progress.
- Worker settings for larger GPUs: CPU threads, TrackAnything batch size, depth alignment device, prefetching.

Camera quality and handoff
- Imported cameras use the real filmback (sensor presets), so the focal length reads in real millimetres; the constant solved lens is no longer keyed on every frame.
- Square-pixel plates get one focal length (horizontal field of view preserved); rounding the processing size no longer creates a pixel aspect.
- Experimental lens distortion: unified (MEI) model refined in bundle adjustment. Blender gets a pinhole camera for the undistorted plate plus a fitted polynomial lens on the movie clip with an undistorted background.
- Review error: held-out reprojection residuals of the independent landmarks are summarised in the panel and animated on the camera (`vipe_reprojection_px`) for the Graph Editor.
- Nuke export: camera `.nk` (Camera, Read, point cloud, ScanlineRender), `.chan`, Alembic, and undistort/redistort STMaps when distortion is solved.
- Scene alignment tools: Set Floor, Set Origin, Set Scale, Set X Axis, Reset.

UI
- Sidebar reorganised into sub-panels with plate information, stage checklist, results summary and job history.

## Blender add-on 0.4.1 / ComfyUI node pack 0.3.1

- Running jobs stream bounded incremental worker output to Blender's launch terminal and a per-job Text Editor.
- Open Live Log works while tracking. Follow live output can pause the editor for inspection and catch up later.
- Worker Python output is unbuffered. UTF-8 boundaries, log replacement/truncation, final errors and connection cleanup are handled without changing the solve.
- Server and display buffers are bounded; logging errors do not fail tracking. The existing plain-text snapshot endpoint remains compatible.

## Blender add-on 0.4.0 / ComfyUI node pack 0.3.0

- Independent review witnesses are optional and enabled by default. Camera-only jobs skip CoTracker/DeepLab evidence entirely.
- Dense environment reconstruction is optional and disabled by default. It uses post-SLAM video depth, actual solve exclusions and frozen final cameras.
- Version-3 bundles carry validated per-view geometry and textures. Blender imports a separate environment collection and provides Show Dense Environment. Existing version-1 and version-2 bundles remain supported.
- Worker receipts separate camera, witness and dense-stage timing. Matched full-shot benchmarks are included in the handoff.
- New imports retain Solid shading, source movie background, hidden native cloud and the original artist witness asset/placement method when enabled.

Earlier local packages and saved scenes are retained on the development workstation. This is the first public repository handoff.
