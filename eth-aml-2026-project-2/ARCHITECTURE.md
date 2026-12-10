# Project 2: pipeline architecture

**Task.** Segment the mitral valve in heart ultrasound (echo) videos: for every frame of every test video, predict a 0/1 mask of the valve.

**Score.** Kaggle computes the IoU on 3 hidden expert-labelled frames per test video and takes the median over all those frames. A median IoU of **0.40** gives a 4.0.

**Rules.** No pretrained models, no external data (including the rest of EchoNet-Dynamic), no manual labelling, and all code written by us.

**Deadline.** Tue 22 Dec 2026, 14:00 Zurich time.

## Data at a glance

| | Amateur (train) | Expert (train) | Test |
|---|---|---|---|
| Videos | 46 | 19 | 20 |
| Resolution | 112×112 | about 580–730 × 600–860 | about 580–730 × 610–1000 |
| Frames per video | 109–334 | 54–159 | 39–125 |
| Labelled frames | 3 per video | 3 per video | none (3 hidden ones are scored) |
| Box size (height × width) | about 30 × 43 px | about 135 × 191 px | not given |

- Each training video has one `box`: a rectangle around the valve, the same for every frame. Test videos have no box.
- Frames that aren't labelled are **not** "no valve". Nobody drew on them, so never train on them as empty masks.

## How we split the work

| Part | Job | Code | Hands over | Status (10 Dec) |
|---|---|---|---|---|
| **1. Data augmentation** | Random transforms of a **full frame** and its masks, applied on the fly during training, **before any crop**. Used by both U-Nets. | `augmentation/augment.py`, checks in `augmentation/augment.ipynb` | `augment(frame, *masks)`: a 0–1 frame and any number of masks in, the same random transform applied to all of them out. `rect_mask(box)`: the augmented box turned back into an axis-aligned rectangle. | Done |
| **2. Data processing** | Prepare the raw frames (see [Data processing](#data-processing)): cone mask, frames in 0–1, each video's mean/std, and `normalise`, applied right before the U-Nets. The way back: paste predictions back to the original size, threshold, score, encode the submission. | `preprocessing/preprocessing.py`, `preprocessing/preProcessing.ipynb` | `normalise(frame, stats, cone_mask)`; the 256×256 exports for the ROI U-Net. The way back, the score and the submission writer were written with the valve U-Net (`valve/valve_steps.py`, `valve_unet.ipynb`, `submission.ipynb`) | Done |
| **3. Boxing the ROI** | ROI U-Net that finds one rectangle around the valve per video, on any video. | `pipeline.ipynb`, `B_ROI_detection/` | `data/roi_output/rois.json`: one box per video (see *Box format* in the [shared conventions](#shared-conventions-everyone-uses-these)). The `UNet` class in `B_ROI_detection/roi_unet.py`. | Code done. Not yet on the shared folds |
| **Then: valve U-Net** | Cuts its own 160×224 crops from the full-size frames ([step by step](#valve-u-net-input-step-by-step)), trains on them and predicts the valve on every frame. Runs the loss comparison and validation. | `valve_unet.ipynb` (training, validation), `submission.ipynb` (test), shared steps in `valve/valve_steps.py` | Valve probability maps for every frame, `submission.csv` | First run trained (test median IoU 0.55), submission notebook ready |

- **The valve U-Net reuses `UNet` from `roi_unet.py`**, with 1 input channel, its own input size and its own target.
- **Part 3 hands over only the rectangle. The valve U-Net cuts its own crops.** In training the crop comes from the *augmented* true box, which only exists inside the valve U-Net's data loader. So `box_from_mask`, the ±10% jitter, the 20% margin and the crop are part of the valve input piping. Don't use `data/roi_output/crops/`: those crops have no margin and can't be augmented.
- **The valve U-Net can start before the box detector is ready**, by training on crops from the *true* boxes. Validating with predicted boxes needs `rois.json`.
- **Everyone follows the [shared conventions](#shared-conventions-everyone-uses-these).** Change one only together with every file that uses it.

## When each step happens

```mermaid
flowchart LR
    RAW["Raw video<br/>train.pkl / test.pkl<br/>H×W×T, uint8"]
    P1["2 · PROCESSING<br/>prepare_full_size(item): cone mask H×W,<br/>mean/std inside the cone<br/>frame t = video[:, :, t] / 255"]
    AUG["1 · AUGMENTATION<br/>augment(frame, valve, box, cone)<br/>on the full frame, TRAINING ONLY"]
    ROI["3 · ROI U-NET<br/>pipeline.ipynb<br/>rois.json: one box per video"]
    BX["BOXING, valve input piping<br/>training: augmented true box, ±10% jitter<br/>validation / test: box from rois.json<br/>+20% margin, crop, resize to 160×224"]
    NORM["2 · PROCESSING<br/>normalise(crop, stats, cone crop)"]
    UN["VALVE U-NET<br/>logits 160×224"]
    P2["2 · PROCESSING, way back<br/>sigmoid, paste_back, threshold<br/>then median_iou or encode"]

    RAW --> P1
    RAW --> ROI
    P1 -- "training" --> AUG --> BX
    P1 -. "validation / test: no augmentation" .-> BX
    ROI -. "validation / test" .-> BX
    BX --> NORM --> UN --> P2

    classDef proc fill:#dbe7fb,stroke:#4a6fd1,color:#000
    classDef box fill:#d9f2e3,stroke:#3a9a5b,color:#000
    classDef aug fill:#fde7cf,stroke:#d98a2b,color:#000
    classDef unet fill:#ece0f8,stroke:#8a5cc2,color:#000
    class P1,P2,NORM proc
    class BX,ROI box
    class AUG aug
    class UN unet
```

1. **Processing comes first**, on every video (train, validation, test), always the same way. Nothing in it is random. `prepare_full_size(item)` finds the cone and computes the video's mean and std inside it, at the original size. Frames are divided by 255 as they're loaded. **It doesn't normalise yet.**
2. **Augmentation comes second, on the full 0–1 frame, and only in training.** The frame, its valve mask, its box mask and its cone mask all get the same random transform, a fresh one each time the frame is loaded. The cone goes along because `normalise` needs it aligned with the frame.
3. **Boxing comes third.**
   - In training: the rectangle around the *augmented* true box mask, randomly moved and resized by ±10%, plus the 20% margin.
   - In validation and test: the box from `rois.json`, plus the 20% margin.
   - Then crop the frame, the valve and the cone to that rectangle and resize to 160×224. The rectangle is kept for the way back.
4. **Normalisation comes last, right before the U-Net:** `normalise(crop, stats, cone_crop)` with the video's mean and std, in training, validation and test alike.
5. **After the U-Net, processing runs backwards:** sigmoid, paste the crop prediction back into the original frame size, threshold, then score with `median_iou` (validation) or flatten and encode (test).

**The ROI U-Net has no crop.** As built in `pipeline.ipynb`, it reads the raw videos itself: frames stretched to 256×256, a motion channel next to the frame, no cone mask, no `normalise`, no augmentation (details in [Training](#1-training-detail)). The plan was the 256×256 export from processing, then `augment(frame, box, cone)`, `rect_mask`, `normalise` and the box U-Net. Moving to the plan doesn't block the valve U-Net.

### Why normalise after augmentation

- **Brightness augmentations have to act on real intensities.** On normalised frames the average is 0 and the dark blood pool is negative. Multiplying by a gain would then make dark parts darker *and* bright parts brighter, which changes contrast instead of brightness.
- **Normalising afterwards is just as cheap:** it's `(frame − mean) / std` with the video's statistics from processing, then 0 outside the cone.

### Why augment before cropping

- **Rotating, shifting or zooming a small crop pulls in empty black corners and edges.** Test crops never look like that, because they are always cut from real frames with real tissue all around.
- **Augmenting the full frame first** means the crop is always filled with real image.
- **The box moves along with the frame**, so after augmentation the crop would still be perfectly centred on the valve. The ±10% jitter after augmentation is what teaches the model to cope with an imperfect predicted box, so it stays.

### Why augmentation isn't applied to everything

- **In training it is applied to everything:** every labelled frame the valve U-Net trains on (all 195), with a new random version each time it's loaded. The plan for the box model is the same, on the 195 labelled frames + every 5th unlabelled frame = 2,141. `pipeline.ipynb` doesn't augment yet.
- **Not in validation:** the score has to measure real frames, the way Kaggle will. Rotated or stretched frames would give a different, meaningless number.
- **Not in test:** Kaggle scores pixel positions in the original frame. A prediction made on a rotated frame no longer lines up with those pixels unless the rotation is undone exactly, and it gains nothing for a first version.
- **Not on unlabelled frames for the valve U-Net:** they have no mask, so there is nothing to train against, augmented or not.

## Shared conventions (everyone uses these)

| What | Value |
|---|---|
| Processing output, valve U-Net | Computed on the fly from `train.pkl` / `test.pkl` by `prepare_full_size(item)`, at the **original** size. Cone mask `(H, W)`: pixels non-zero in at least one frame. `stats = {"mean", "std"}`: mean and std of the cone pixels ÷ 255, std at least 1e-6. Frames: `video[:, :, t] / 255`, float32, already 0 outside the cone. No denoising. Same formulas as `preProcessing.ipynb`. |
| Processing output, ROI U-Net | `data/processed/train_roi.pkl.gz` and `test_roi.pkl.gz`, written by `preProcessing.ipynb`, loaded with `load_preprocessed_data(path)`. A list with one dict per video: `name`; `video` `(256, 256, T)` float32 in 0–1, aspect ratio kept, zero padding; `geometry` (`original_hw`, `resized_hw`, `padding_top`, `padding_left`); `cone_mask` `(256, 256)`; `cone_mask_original` `(H, W)`; `stats`; `denoising`. Train videos also have `dataset`, `frames` and `box` `(256, 256)`. **No valve labels and no full-size frames**, so the valve U-Net doesn't use these files. |
| Normalisation | `normalise(frame, stats, cone_mask)` = `(frame − mean) / std`, then 0 outside the cone. Applied **after** augmentation and cropping, right before the U-Net, in training, validation and test alike. The cone mask must go through every geometric step the frame goes through (resize, augmentation, crop). |
| Box format | `(top, left, height, width)` in whole pixels of the **original** frame: the box itself, **without** the margin. `rois.json` = `{name: [top, left, height, width]}` for every train and test video. |
| Box model input | As built: frame stretched to 256×256 + motion channel, both in 0–1, no cone mask, no normalisation, no augmentation. Planned: the 256×256 export, augmented in training, then normalised. |
| Valve model input | Box + 20% margin on each side, clipped to the frame, resized to **160×224** (height × width), then normalised: `x` of shape `(N_FRAMES, 160, 224)`, float32. `N_FRAMES` = 1 (frame t) or 3 (frames t−1, t, t+1, the middle channel is frame t) |
| Tensor format | Frames `(C, H, W)` float32, masks `(1, H, W)` with values 0/1, batches `(B, C, H, W)`. `UNet` returns **logits** of shape `(B, H, W)`: the sigmoid is inside the loss (`BCEWithLogitsLoss`) and applied at prediction. |
| Randomness | `augment` and the box jitter both draw from torch's random generator, so `torch.manual_seed` makes a run repeatable. Use `DataLoader(num_workers=0)` when the dataset class is defined in a notebook. |
| Validation split | The split of `pipeline.ipynb` (seed 0): 3 expert videos for validation (early stopping, tuning), 3 for test (final local score), the rest + all amateur videos for training. Always split by video, never by frame. **Both U-Nets hold out the same videos:** if the box U-Net trained on a validation video, its boxes there would be too good and the valve score too optimistic. **5 folds dropped (10 Dec), for time:** a change is judged on one run, by the Kaggle public score (about 10 videos, 30 frames) without lowering the local test score. Differences under about 0.02 are noise. |
| Metric | `median_iou`: IoU per labelled frame at the **original** resolution (after pasting the crop back), then the median over all labelled frames of the held-out videos |
| Submission | Mask of shape `(H, W, T)`, flattened in that order (position `(h·W + w)·T + t`), then run-length encoded. CSV with columns `id,value`, one row per run of 1s: `id` = `name_i` (i = run number, from 0), `value` = `"[start, length]"` with `start` counted from 0, as in `data/sample.csv` and `get_sequences` in `task3.ipynb` |

## Data processing

**What is useless in a frame.** The image is a cone (the ultrasound fan) on a black background. In the videos we checked, **22–47% of each frame is black outside the cone** in every frame (expert 37–47%, amateur 22%, test 38–39%). The frames we looked at had no ECG trace or text overlay.

**What processing does**

1. **Cone mask per video:** pixels that are non-zero in at least one frame. Everything else is never part of the heart. At the original size, the frames are therefore already 0 outside the cone.
2. **Brightness statistics per video:** mean and standard deviation of the pixels *inside* the cone, ÷ 255, always computed on the original video (also for the 256×256 export). Videos differ in brightness and gain, and the black 40% would distort the statistics. Frames stay in 0–1. `normalise` uses these statistics later, after augmentation (see [Why normalise after augmentation](#why-normalise-after-augmentation)).
3. **Optional, keep only if validation improves:** histogram equalisation (suggested in the course slides) and light speckle smoothing.
   - `preProcessing.ipynb` has the smoothing as an option for the 256×256 export: a Gaussian with sigma 0.5 px, switched by `DENOISE_ENABLED`. The setting is recorded in each export and in `data/processed/manifest.json`.
   - The valve U-Net starts without it. A sigma in pixels doesn't mean the same at 256×256 and at full size, so the setting can't be copied from one U-Net to the other.
4. **Way back out:** see [The way back](#the-way-back).

**Rules for processing**

- Exactly the same steps on training, validation and test frames.
- Anything that changes the geometry (crop, resize, padding) has to be undone exactly before encoding. Kaggle scores positions in the original `H×W×T`.
- Mask the outside of the cone rather than cutting the frame. The black corners sit next to the cone inside the frame's rectangle, so cutting removes little and adds one more step to undo. The valve crop removes most of the black anyway.

## Valve U-Net input, step by step

One item is one labelled frame `t` of one video (`t` in `item["frames"]`). `ValveCrops` (*valve notebook*) is in `valve_unet.ipynb`. The crop and paste-back steps are in `valve/valve_steps.py`, shared by `valve_unet.ipynb` and `submission.ipynb`, so the submission crops exactly like training and validation. `CROP_HW`, `MARGIN` and `JITTER` are set there and nowhere else.

| # | Step | Function (where) | Output | Exact rule |
|---|---|---|---|---|
| 1 | Processing | `prepare_full_size(item)` (`preprocessing.py`) | `cone` `(H, W)`, `stats` | Once per video, when the dataset is built. Formulas in the [shared conventions](#shared-conventions-everyone-uses-these). |
| 2 | Load the frame | `ValveCrops.sample(i)` (*valve notebook*), `frame_stack(video, t, N_FRAMES)` (`valve_steps.py`) | `frame` `(N_FRAMES, H, W)`; `valve`, `box`, `cone` `(1, H, W)`, float32 | `frame` = frames t−k … t+k ÷ 255 with k = `N_FRAMES // 2` (neighbours outside the video repeat the first or last frame), `valve = label[:, :, t]`, `box = item["box"]`. Videos stay uint8 in memory: one frame is converted at a time. |
| 3 | Augmentation, training only | `augment(frame, valve, box, cone)` (`augment.py`) | Same shapes | One random transform for all four. 10% of calls return them untouched. |
| 4 | Box | `box_from_mask(box)` (`valve_steps.py`) | `(top, left, height, width)` | The axis-aligned rectangle around the box mask: the one `rect_mask` would fill. Validation and test: `rois.json[name]` instead. |
| 5 | Jitter, training only | `jitter_box(box)` (`valve_steps.py`) | `(top, left, height, width)`, floats | Centre moved by up to ±10% of the box height (vertically) and of its width (horizontally). Height and width each multiplied by 0.9–1.1. Four independent uniform draws. |
| 6 | Margin | `crop_rect(box, (H, W))` (`valve_steps.py`) | `rect` = `(top, left, height, width)`, whole pixels | 20% of the box height added above and below, 20% of its width left and right, rounded, then clipped to the frame. Keep `rect`: the way back needs it. |
| 7 | Crop and resize | `crop_resize(x, rect, mode)` (`valve_steps.py`) | `(C, 160, 224)`, same channels as the input | Frame: bilinear with antialiasing. Valve and cone: nearest, so they stay 0/1. A clipped `rect` gets slightly stretched; the way back undoes it. |
| 8 | Normalise | `normalise(frame_crop, stats, cone_crop)` (`preprocessing.py`) | `x` `(N_FRAMES, 160, 224)` | `(x − mean) / std`, 0 outside the cone. The valve crop is the target `y`. |
| 9 | Batch | `DataLoader(ValveCrops(items, train=True, repeats=10), batch_size=16, shuffle=True)` | `x` and `y`, `(16, 1, 160, 224)` | `repeats=10`: every labelled frame 10× per epoch, a different version each time (1,950 items for all 65 videos). |
| 10 | U-Net and loss | `UNet(in_channels=N_FRAMES, base_channels=32)` (`roi_unet.py`) | Logits `(16, 160, 224)` | `BCEWithLogitsLoss()(logits, y[:, 0])`: the class drops the channel dimension. |

`ValveCrops(items, train, boxes=None, repeats=1)` is a PyTorch `Dataset`. With `train=False` it skips steps 3 and 5 and takes the box from `boxes` (the loaded `rois.json`), or the true box when `boxes` is `None`. `sample(i)` returns every intermediate result, for plotting. `__getitem__(i)` returns `(x, y)`.

## The way back

| Step | Function | Exact rule |
|---|---|---|
| 1. Probabilities | `torch.sigmoid(logits)` | One `(160, 224)` map per frame |
| 2. Paste back | `paste_back(prob, rect, cone)` (`valve_steps.py`) | Resize the map to the crop's `(height, width)` with bilinear, write it at `(top, left)` into an all-zero `(H, W)` map, multiply by the cone. It exactly undoes `crop_rect` + `crop_resize`. |
| 3. Threshold | | 0.5 to start, then tuned between 0.3 and 0.7 on validation |
| 4. Cleanup | `postprocess(mask, min_frac, max_patches)` (`valve_steps.py`) | Per frame: remove spots smaller than `min_frac` × the largest region, then keep only the `max_patches` largest regions (2 = the 2 leaflets; removes separate false patches even when the model is confident). Both chosen on validation in `valve_unet.ipynb`, section 13, saved to `settings.json`; 0 = off. A higher threshold doesn't help: the false patches are as confident as the valve (measured 10 Dec) |
| 5. Score (validation) | `evaluate` (`valve_unet.ipynb`, section 8) | IoU per labelled frame at the original size, then the median over all labelled frames of the held-out videos |
| 5. Encode (test) | `run_length_encode` (`submission.ipynb`) | Stack into `(H, W, T)`, flatten, run-length encode, write `id,value` rows (see *Submission* in the [shared conventions](#shared-conventions-everyone-uses-these)) |

## Look at samples before training

Run this before the first training, and again after any change to the piping. It needs only `train.pkl`, not `rois.json`.

**The figure:** `show_samples(item, k=0, n_draws=4)`, for one expert and one amateur video. It shows labelled frame `k` of the video in 5 columns.

- Column 1 is what validation and test see: no augmentation, true box, no jitter. Columns 2–5 are random training versions of the same frame.
- **Top row**, the full frame: red = valve, yellow = box (tilted after augmentation), cyan = the crop rectangle.
- **Bottom row**, the U-Net input `x` (normalised, 160×224) with the valve outline. The title gives the share of valve pixels inside the crop.

**It's right if**

- The cyan crop surrounds the yellow box with some margin, even on rotated or warped frames, and is a bit off-centre in the training columns.
- In the bottom row, the red outline sits exactly on the valve, in every column.
- On the amateur frame, the thin valve is still *visible* after being enlarged about 4×, not just present in the mask.
- Outside the cone, the input is flat: `normalise` sets it to 0.

**Numbers to print**

- One batch: `x` and `y` both `(16, 1, 160, 224)` float32, and `y` contains only 0 and 1.
- The share of valve pixels inside the crop over 200 random training draws. The minimum should stay close to 100%. If it drops, the ±10% jitter is too strong for the 20% margin.
- The BCE of the untrained U-Net on that batch: around 0.7. A much larger value means the input scale is off.

## 1. Training (detail)

```mermaid
flowchart TD
    D["train.pkl<br/>65 videos: 46 amateur (112×112) + 19 expert (full res)"]
    F["Split of pipeline.ipynb (seed 0)<br/>3 validation + 3 test expert videos<br/>amateur videos always in training<br/>same held-out videos for both U-Nets"]
    D --> F

    subgraph BOXT["ROI U-Net training, as built in pipeline.ipynb"]
        B1["20 evenly spaced frames per video<br/>the box is the same for the whole video<br/>held out: 3 + 3 random expert videos"]
        B3["Frame stretched to 256×256 (bilinear)<br/>box mask resized (nearest)"]
        B2["2 input channels, both in 0–1<br/>frame / 255<br/>motion = abs(frame − per-pixel median over time)<br/>NeuMF Ŝ instead, once roi_factorization.py is finished"]
        B5["UNet(in_channels=2, base_channels=16)<br/>logits 256×256 = inside the box"]
        B6["Loss: BCE against the box mask<br/>Adam 1e-3, batch 16<br/>early stopping on the validation loss"]
        B1 --> B3 --> B2 --> B5 --> B6
    end

    subgraph VALVET["Valve U-Net training"]
        V1["Only the labelled frames<br/>3 per video = 195 frames, each 10× per epoch"]
        V2["PROCESSING: prepare_full_size(item)<br/>cone mask, mean/std; frame / 255"]
        V3["AUGMENTATION on the full 0–1 frame<br/>augment(frame, valve, box, cone)"]
        V4["BOXING<br/>box_from_mask(augmented TRUE box)<br/>jitter ±10%, +20% margin, clip to the frame<br/>crop, resize to 160×224"]
        V7["PROCESSING<br/>normalise(crop, stats, cone crop)"]
        V5["UNet(in_channels=N_FRAMES, base_channels=32)<br/>logits 160×224 = valve"]
        V6["Loss: BCE or BCE + soft Dice<br/>whichever gives the higher validation median IoU"]
        V1 --> V2 --> V3 --> V4 --> V7 --> V5 --> V6
    end

    F --> B1
    F --> V1

    classDef proc fill:#dbe7fb,stroke:#4a6fd1,color:#000
    classDef box fill:#d9f2e3,stroke:#3a9a5b,color:#000
    classDef aug fill:#fde7cf,stroke:#d98a2b,color:#000
    classDef unet fill:#ece0f8,stroke:#8a5cc2,color:#000
    class B2,B3,V2,V7 proc
    class B5,B6,V4 box
    class V3 aug
    class V5,V6 unet
```

The valve model is trained on crops around the **augmented true** box, moved and resized randomly by up to ±10% *after* augmentation. Augmentation moves the box along with the frame, so without this jitter every crop would be perfectly centred. At test time the box comes from the ROI U-Net and won't be perfect, so the model has to cope with crops that aren't.

**±10% is a starting value.** Once `rois.json` exists for held-out expert videos, compare its boxes with the true boxes (centre and size, relative to the box size), and set the jitter to match those errors. The [sample check](#look-at-samples-before-training) prints the share of valve pixels each crop keeps.

**The ROI U-Net differs from the plan in three ways.**

1. It holds out only its own 3 validation and 3 test videos, which the valve U-Net uses too. On the other expert videos its boxes are too good.
2. It doesn't use the 256×256 export, augmentation or `normalise` yet.
3. It trains on 20 frames per video instead of the labelled frames + every 5th frame.

## 2. Predicting a test video (detail)

```mermaid
flowchart TD
    TV["One test video<br/>H×W×T, e.g. 586×821×103"]
    PR["PROCESSING: prepare_full_size(item)<br/>cone mask, mean/std; frame / 255<br/>same as training, nothing random"]
    TV --> PR

    subgraph S1["Step 1: find the box (once per video, pipeline.ipynb)"]
        A1["Stretch every frame to 256×256<br/>add the motion channel"]
        A2["ROI U-Net on every frame, sigmoid<br/>T maps of P(inside box)"]
        A3["Average the T maps<br/>centre of mass of the average"]
        A4["Fixed-size window at that centre<br/>size = median expert box at 256×256<br/>scaled back to H×W: (top, left, height, width)"]
        A5["rois.json"]
        A1 --> A2 --> A3 --> A4 --> A5
    end

    subgraph S2["Step 2: segment the valve (every frame t, no augmentation)"]
        C1["crop_rect: box + 20% margin, clipped<br/>crop frame t and the cone, resize to 160×224<br/>normalise(crop, stats, cone crop)"]
        C2["Valve U-Net, sigmoid<br/>160×224 map of P(valve)"]
        C1 --> C2
    end

    subgraph S3["Step 3: way back (processing)"]
        M1["paste_back: resize the map to the crop's size<br/>write it into an all-zero H×W map, × cone"]
        M2["Stack into H×W×T, threshold (tuned on validation, 0.3–0.7)"]
        M3["Optional cleanup: remove small blobs<br/>only if it raised the validation score"]
        M4["Flatten in (H, W, T) order: index = (h·W + w)·T + t<br/>run-length encode<br/>one CSV row per run: id = name_i, value = [start, length]"]
        M1 --> M2 --> M3 --> M4
    end

    TV --> A1
    PR --> C1
    A5 --> C1
    C2 --> M1

    classDef proc fill:#dbe7fb,stroke:#4a6fd1,color:#000
    classDef box fill:#d9f2e3,stroke:#3a9a5b,color:#000
    classDef unet fill:#ece0f8,stroke:#8a5cc2,color:#000
    class PR,M1,M2,M3,M4 proc
    class A1,A2,A3,A4,A5,C1 box
    class C2 unet
```

**Validation runs this same pipeline** on the held-out expert videos, using the box from `rois.json`, and scores them with `median_iou`. With the true box instead, the score looks better than what Kaggle will give us. The predicted box is only honest on videos the ROI U-Net also held out.

## 3. Inside the U-Net

```mermaid
flowchart TD
    I["Input crop<br/>1×160×224"]
    E1["Encoder 1: 2× (conv 3×3 + ReLU)<br/>32×160×224"]
    E2["Encoder 2: max-pool 2×2, then 2× conv<br/>64×80×112"]
    E3["Encoder 3: pool, 2× conv<br/>128×40×56"]
    E4["Encoder 4: pool, 2× conv<br/>256×20×28"]
    BN["Bottleneck: pool, 2× conv<br/>512×10×14"]
    D4["Decoder 4: up-conv 2×2, join with E4, 2× conv<br/>256×20×28"]
    D3["Decoder 3: up-conv, join with E3, 2× conv<br/>128×40×56"]
    D2["Decoder 2: up-conv, join with E2, 2× conv<br/>64×80×112"]
    D1["Decoder 1: up-conv, join with E1, 2× conv<br/>32×160×224"]
    O["1×1 conv: logits 160×224 (channel dropped)<br/>sigmoid in the loss and at prediction = P(valve)"]
    I --> E1 --> E2 --> E3 --> E4 --> BN --> D4 --> D3 --> D2 --> D1 --> O
    E4 -. skip .-> D4
    E3 -. skip .-> D3
    E2 -. skip .-> D2
    E1 -. skip .-> D1
```

- **Code:** `UNet(in_channels, base_channels)` in `B_ROI_detection/roi_unet.py`. The channels are `base_channels` × 1, 2, 4, 8 and 16. Height and width must be divisible by 16 (160, 224 and 256 are). `forward` returns logits of shape `(B, H, W)`.
- **Layout** follows Corinzia et al. 2020: 18 convolutions of size 3×3 and 4 poolings. Padding 1 keeps the output the same size as the input. The paper gives no channel counts, so 32 → 512 is our starting choice for the valve U-Net: `UNet(in_channels=N_FRAMES, base_channels=32)`; with `N_FRAMES = 1` as drawn above.
- **Starting settings from the paper:** Adam, learning rate 0.001, batch size 16, stop when the validation score stops improving, threshold 0.5 (tuned later).
- **The ROI U-Net** (as built) is `UNet(in_channels=2, base_channels=16)` on a 2×256×256 input, so 16 → 256 channels and a 256×16×16 bottleneck.

## What the U-Nets predict

- **A map, not coordinates or a class.** The output has the same height and width as the input, with one number per pixel. After the sigmoid it's between 0 and 1.
  - Valve U-Net: the probability that this pixel is valve.
  - Box U-Net: the probability that this pixel is inside the box.
- **During training**, the loss compares that map pixel by pixel with the true mask.
- **It becomes a 0/1 mask only after thresholding.** The box maps are averaged over the video, and a fixed-size window is placed at the centre of mass of the average: one rectangle per video. The valve maps are pasted back into full frames and thresholded.
- **The valve U-Net learns from 195 frames but predicts on every frame**, since we don't know which frames Kaggle scores.

## Augmentation settings

| Use | Don't use |
|---|---|
| Rotation ±15°, zoom 0.9–1.1, shift up to about 10%, shear ±5°, deformation grid (random shifts on a 6×6 grid, std 2% of the frame size), depth gain ±30%, gain ×0.9–1.1, gamma 0.85–1.15 | **Left–right flip**: the mirror image of the mitral valve is roughly where the tricuspid valve sits, so the model would learn to segment the wrong valve. **Upside-down flip**: real scans never look like that. |

- **Call it as** `augment(frame, valve, box, cone)` for the valve model (on the full frame, before cropping), and `augment(frame, box, cone)` for the box model (on the 256×256 frame). Frames must be in **0–1, before normalisation**. The cone mask goes along because `normalise` sets everything outside it to 0, so it has to stay aligned with the frame.
- **Then the box becomes a rectangle again.** Rotation and deformation tilt and bend the box, but the real boxes are always axis-aligned rectangles. For the box U-Net, `rect_mask(box)` gives the target mask. For the valve crop, `box_from_mask(box)` gives the same rectangle as `(top, left, height, width)`.
- **10% of calls skip augmentation entirely**, so the models also see untouched frames like the test frames. Without this, only about 1% of draws would come out untouched.
- `torchvision.transforms.v2` applies one random transform to a frame and all its masks when they are passed in the same call, with the masks wrapped as `tv_tensors.Mask`. Masks are always resized with nearest-neighbour, so they stay 0/1.
- **Elastic deformation is a hand-written deformation grid**, not `v2.ElasticTransform`. ElasticTransform's strength is in pixels, so the same setting is about 5× stronger on 112×112 amateur frames than on 600×800 expert frames, and strong settings smear the image. The grid's strength is a fraction of the frame size. See `augmentation/augment.ipynb`, section 5.
- **Brightness by hand: depth ramp, gain and gamma**, on 0–1 frames before normalisation, clamped to 0–1. All three keep black at 0, so no cone mask is needed.
  - **No additive shift:** it would skip the pixels that are exactly 0, about a quarter of the pixels inside the cone, and leave black patches in the blood pool.
  - **Not on normalised frames:** there, a multiplication changes contrast instead of brightness (see [Why normalise after augmentation](#why-normalise-after-augmentation)).
- **Check** (`augmentation/augment.ipynb`, section 9): plot augmented frames with the valve and box outlines on top, for an **expert and an amateur** frame, including the final 160×224 crop. The valve outline must still sit exactly on the valve, the valve must stay inside the box, and both masks must stay 0/1. On the 112×112 amateur frames the thin valve must still be *visible* after being enlarged about 4×, not just present in the mask. The whole chain, with jitter, crop and normalisation, is checked in [Look at samples before training](#look-at-samples-before-training).
- **Speed:** full expert frames (about 600×800) are slower to augment than crops. The valve U-Net only uses 195 frames per epoch, so this is fine; for the box model, augment after resizing to 256×256.

## Choosing the loss

IoU can't be trained on directly, because thresholding has no gradient. So we train with a stand-in loss and choose it by the real score.

1. Two candidates:
   - **BCE.** The paper's U-Net used it, and weighting it towards the valve pixels didn't help.
   - **BCE + soft Dice.** Dice is a smooth version of overlap and isn't fooled by the 99% background. Compute it **per frame**, then average over the batch, because Kaggle scores each frame separately.
2. Train the same model with each loss: same seed, same split, only the loss changes.
3. Compare the **Kaggle public score and the local test median IoU**, not the loss values. Values from different losses can't be compared.
4. Tune the threshold for each candidate on validation (0.3–0.7).
5. Keep the winner. From then on, change one thing at a time.

The box U-Net uses plain BCE: the box covers 6–10% of the image, which isn't very imbalanced.

## Why this design (from the papers)

- **Training on labels beats the methods without them on this data.** With 3 labelled frames per video, the U-Net reached a mean IoU of **0.47** on the expert videos. The best method without labels reached 0.33, and RNMF 0.26–0.29 (Corinzia et al. 2020, Table 1).
- **Every labelled frame matters.** The same U-Net dropped to 0.30 with 2 labelled frames per video and to 0.16 with 1. So we use all 195 frames, amateur included, and augment heavily.
- **A U-Net finds the box reliably.** The predicted window sat inside the true box 97% of the time.
- **Mask cleanup hurt the U-Net** (0.471 → 0.458), because erosion shrinks the masks. So cleanup is off unless validation says otherwise.
- **The U-Net's typical failures** are low-quality videos and videos where the tricuspid valve is clearly visible. Cropping to the box handles the second case.
- **Realistic target:** published 2D echo results through the chest are around 0.46–0.52 mean IoU. Kaggle uses the median, which is less affected by a few failed videos.

## Later experiments (one at a time, keep only what raises the Kaggle score without lowering the local test score)

1. **Neighbouring frames as input.** Stack frames t−1, t and t+1 as 3 input channels, so the model can see what moves. The valve is the fastest-moving thing in the crop. Ready: `N_FRAMES = 3` in `valve_unet.ipynb`, cell 1; it saves to `data/valve_output/frames3/`, and `submission.ipynb` with `RUN = "frames3"` submits it.
2. **Pseudo-labelling.** Predict on unlabelled training frames close to the labelled ones, keep confident predictions as extra labels, and retrain.
3. **Motion channel.** Add |frame − per-pixel median over the video| as an extra input. This is the idea behind RNMF (Dukler et al. 2018).
4. Crop margin and crop size.

## To do and timeline

**Done (10 Dec):** the valve input piping and the [sample check](#look-at-samples-before-training) (`valve_unet.ipynb`, sections 1–5); `rois.json` from `pipeline.ipynb`, with the valve 100% inside the ROI crop on all 19 expert videos (section 6).

**First training run (`valve_unet.ipynb`, sections 7–11)**

- [x] Split: the same 3 validation and 3 test expert videos as `pipeline.ipynb` (seed 0), so their ROI boxes are honest
- [x] `paste_back` and the median IoU score, in `valve_unet.ipynb` ([the way back](#the-way-back))
- [x] Training loop: Adam 1e-3, batch 16, BCE, early stopping on the validation median IoU, best weights saved to `data/valve_output/frames1/valve_unet.pt`
- [x] Run it: stopped at epoch 36, best epoch 26, validation median IoU 0.511, **test median IoU 0.552** (9 frames, so roughly ±0.05)


**Before the first submission**

- [x] Part 3: run `pipeline.ipynb` to write `data/roi_output/rois.json`
- [x] `submission.ipynb`: every frame of the 20 test videos, threshold and cleanup from `settings.json`, CSV checked against `sample.csv`
- [x] Submitted the 1-frame model: **Kaggle public 0.505** (local validation 0.51, test 0.55)

**Experiments (one run + one Kaggle submission each, 5 folds dropped for time)**

- [ ] Keep the 2 largest patches (`max_patches = 2`, no retraining): held-out validation median 0.511 → 0.549, test 0.552 → 0.547; run section 13, then `submission.ipynb`, and submit
- [ ] `N_FRAMES = 3`: frames t−1, t, t+1 as input
- [ ] BCE + soft Dice instead of BCE
- [ ] Final model: the best version retrained on all 65 videos for a fixed number of epochs (its best epoch)

**Later, not blocking**

- [ ] Part 3: train the ROI U-Net on the 256×256 export with `augment(frame, box, cone)` and `normalise`, as planned
- [ ] Part 3: replace the motion channel with NeuMF Ŝ once `roi_factorization.py` defines `compute_sparse_signal` (today it's a copy of `roi_unet.py`), then delete `data/roi_output/sparse/` so the cached signals are recomputed

**Dates**

- **By Mon 14 Dec:** the three parts joined, valve U-Net trained, first real submission.
- **15–19 Dec:** experiments, judged on the Kaggle public score without lowering the local test score. Few decisions only, so the public leaderboard isn't overfitted.
- **20–21 Dec:** choose the 2 graded submissions, check the code reruns from scratch, and each person writes their own Moodle description (not shared within the team).

## Repo notes

- `data/*.pkl`, the PDFs and `*.pt` / `*.pth` checkpoints are git-ignored. Put your own copy of the data in `data/`.
- Everything the notebooks generate is under the git-ignored `data/`, so each person regenerates it from their own `train.pkl` and `test.pkl`:
  - `data/processed/`: the ROI exports from `preProcessing.ipynb` (about 1.4 GB) and `manifest.json`
  - `data/roi_output/`: `rois.json`, `unet_roi.pt`, the cached motion signals in `sparse/` and the crops in `crops/`, from `pipeline.ipynb`
  - `data/valve_output/frames<N>/`, one folder per `N_FRAMES` setting: `valve_unet.pt` (the best weights) and `settings.json` (threshold and cleanup, tuned on validation), from `valve_unet.ipynb`; `submission.csv`, from `submission.ipynb`
- Clear notebook outputs before committing. Embedded videos made `task3.ipynb` 40 MB.
- Read papers for ideas, but don't copy code from their repositories, e.g. `lucori/NN-MitralSeg` (it also contains EchoNet labels, which count as external data).

## References

- Corinzia et al. 2020, *Neural collaborative filtering for unsupervised mitral valve segmentation in echocardiography*: <https://arxiv.org/abs/2008.05867>
- Dukler et al. 2018, *Automatic valve segmentation in cardiac ultrasound time series data*: <https://ww3.math.ucla.edu/camreport/cam18-09.pdf>
- Ronneberger et al. 2015, *U-Net*: <https://arxiv.org/abs/1505.04597>
- *Mitral Valve Segmentation and Tracking from Transthoracic Echocardiography Using Deep Learning*, Ultrasound Med. Biol. 2024: <https://pubmed.ncbi.nlm.nih.gov/38341361/>
