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

| Part | Job | Hands over |
|---|---|---|
| **1. Data augmentation** | Random transforms of a **full frame** and its masks, applied on the fly during training, **before any crop**. Used by both the box model and the valve U-Net. | `augment(frame, *masks)`: a 0–1 frame and any number of masks in, the same random transform applied to all of them out. `rect_mask(box)`: the augmented box turned back into an axis-aligned rectangle. |
| **2. Data processing** | Prepare the raw frames (see [Data processing](#data-processing)): cone mask, frames in 0–1, each video's brightness statistics, and `normalise`, applied right before the U-Nets. Also the way back out: paste predictions back to the original size, threshold, encode the submission. Plus the shared `folds.csv` and `median_iou`. | 0–1 frames + cone mask + mean/std per video; `normalise`; the submission writer; the metric |
| **3. Boxing the ROI** | Box U-Net that finds the region of interest on any video, turns it into one rectangle per video, and crops frames to it. Also `box_from_mask`: the rectangle around an augmented box mask, used to crop augmented training frames. Sets the ±10% crop jitter from the box detector's measured errors (see [Training](#1-training-detail)). | A rectangle per video, `box_from_mask`, and 160×224 crops |
| **Then: valve U-Net on the box** | Same U-Net code as the box model, trained on the crops to predict the valve. Run the loss comparison and validation. | Valve probability maps for every frame |

- **Part 3 writes a U-Net anyway** (the box detector), so the valve U-Net reuses that class with a different input size and target.
- **The valve U-Net can start before the box detector is ready**, by training on crops from the *true* boxes. Whoever finishes their part first starts it.
- **Agree on the [shared conventions](#shared-conventions-everyone-uses-these) on day 1.** Then each part can start on raw frames divided by 255 and switch to processed frames later without changing anything else.

## When each step happens

```mermaid
flowchart LR
    RAW["Raw video<br/>H×W×T, uint8"]
    P1["2 · PROCESSING<br/>cone mask, frames in 0–1,<br/>video mean/std"]
    AUG["1 · AUGMENTATION<br/>full frame + valve mask + box mask<br/>TRAINING ONLY"]
    BX["3 · BOXING<br/>box (true in training, predicted in test)<br/>crop, resize to 160×224"]
    NORM["2 · PROCESSING<br/>normalise with the video's mean/std"]
    UN["VALVE U-NET<br/>P(valve) per pixel"]
    P2["2 · PROCESSING, way back<br/>paste back, threshold, encode"]

    RAW --> P1
    P1 -- "training" --> AUG --> BX
    P1 -. "validation / test: no augmentation" .-> BX
    BX --> NORM --> UN --> P2

    classDef proc fill:#dbe7fb,stroke:#4a6fd1,color:#000
    classDef box fill:#d9f2e3,stroke:#3a9a5b,color:#000
    classDef aug fill:#fde7cf,stroke:#d98a2b,color:#000
    classDef unet fill:#ece0f8,stroke:#8a5cc2,color:#000
    class P1,P2,NORM proc
    class BX box
    class AUG aug
    class UN unet
```

1. **Processing comes first**, on every frame of every video (train, validation, test), always the same way. Nothing in it is random. It finds the cone, keeps the frames in 0–1 and computes each video's mean and std. **It doesn't normalise yet.**
2. **Augmentation comes second, on the full 0–1 frame, and only in training.** The frame, its valve mask and its box mask all get the same random transform, a fresh one each time the frame is loaded.
3. **Boxing comes third.**
   - In training: the rectangle around the *augmented* true box mask, plus the 20% margin, randomly moved and resized by ±10%.
   - In validation and test: the predicted box.
   - Then crop and resize to 160×224.
4. **Normalisation comes last, right before the U-Net**, with the video's mean and std, in training, validation and test alike.
5. **After the U-Net, processing runs backwards:** paste the crop prediction back into the original frame size, threshold, flatten, encode.

The box model has no crop. Its order is: processing, resize to 256×256, augmentation (frame + box mask), box mask turned back into a rectangle (`rect_mask`), normalisation, box U-Net.

### Why normalise after augmentation

- **Brightness augmentations have to act on real intensities.** On normalised frames the average is 0 and the dark blood pool is negative. Multiplying by a gain would then make dark parts darker *and* bright parts brighter, which changes contrast instead of brightness.
- **Normalising afterwards is just as cheap:** it's `(frame − mean) / std` with the video's statistics from processing.

### Why augment before cropping

- **Rotating, shifting or zooming a small crop pulls in empty black corners and edges.** Test crops never look like that, because they are always cut from real frames with real tissue all around.
- **Augmenting the full frame first** means the crop is always filled with real image.
- **The box moves along with the frame**, so after augmentation the crop would still be perfectly centred on the valve. The ±10% jitter after augmentation is what teaches the model to cope with an imperfect predicted box, so it stays.

### Why augmentation isn't applied to everything

- **In training it is applied to everything:** every frame the box model sees (the 195 labelled frames + every 5th unlabelled frame = 2,141) and every labelled frame the valve U-Net trains on (all 195), with a new random version each epoch.
- **Not in validation:** the score has to measure real frames, the way Kaggle will. Rotated or stretched frames would give a different, meaningless number.
- **Not in test:** Kaggle scores pixel positions in the original frame. A prediction made on a rotated frame no longer lines up with those pixels unless the rotation is undone exactly, and it gains nothing for a first version.
- **Not on unlabelled frames for the valve U-Net:** they have no mask, so there is nothing to train against, augmented or not.

## Shared conventions (everyone uses these)

| What | Value |
|---|---|
| Processing output | Frames as float32 in **0–1** at the **original** size, 0 outside the cone. Plus a cone mask `(H, W)` and the mean and std (inside the cone) per video. |
| Normalisation | `normalise(frame, stats)` = `(frame − mean) / std` with the video's statistics, applied **after** augmentation and cropping, right before the U-Net, in training, validation and test alike |
| Box model input | Full frame resized to **256×256** (augmented in training), then normalised |
| Valve model input | Frame cropped to the box + 20% margin on each side, resized to **160×224** (height × width), then normalised |
| Tensor format | Frames `(C, H, W)` float32, masks `(1, H, W)` with values 0/1 |
| Validation split | `folds.csv`: the 19 expert videos in 5 folds. Amateur videos are always in training. Always split by video, never by frame. **Both U-Nets hold out the same videos:** if the box U-Net trained on a validation video, its boxes there would be too good and the valve score too optimistic. |
| Metric | `median_iou`: IoU per labelled frame at the **original** resolution (after pasting the crop back), then the median over all labelled frames of the held-out videos |
| Submission | Mask of shape `(H, W, T)`, flattened in that order (position `(h·W + w)·T + t`), then run-length encoded as `[start, length]` |

## Data processing

**What is useless in a frame.** The image is a cone (the ultrasound fan) on a black background. In the videos we checked, **22–47% of each frame is black outside the cone** in every frame (expert 37–47%, amateur 22%, test 38–39%). The frames we looked at had no ECG trace or text overlay.

**What processing does**

1. **Cone mask per video:** pixels that are non-zero in at least one frame. Everything else is never part of the heart.
2. **Brightness statistics per video:** mean and standard deviation computed only from pixels *inside* the cone. Videos differ in brightness and gain, and the black 40% would distort the statistics. Frames stay in 0–1 with the outside set to 0. `normalise` uses these statistics later, after augmentation (see [Why normalise after augmentation](#why-normalise-after-augmentation)).
3. **Optional, keep only if validation improves:** histogram equalisation (suggested in the course slides) and light speckle smoothing.
4. **Way back out:** paste each crop prediction back into a full-size zero map at the box position, set everything outside the cone to 0, threshold, flatten in `(H, W, T)` order, run-length encode.

**Rules for processing**

- Exactly the same steps on training, validation and test frames.
- Anything that changes the geometry (crop, resize, padding) has to be undone exactly before encoding. Kaggle scores positions in the original `H×W×T`.
- Mask the outside of the cone rather than cutting the frame. The black corners sit next to the cone inside the frame's rectangle, so cutting removes little and adds one more step to undo. The valve crop removes most of the black anyway.

## 1. Training (detail)

```mermaid
flowchart TD
    D["train.pkl<br/>65 videos: 46 amateur (112×112) + 19 expert (full res)"]
    F["folds.csv<br/>19 expert videos split into 5 folds<br/>amateur videos always in training<br/>same held-out videos for both U-Nets"]
    D --> F

    subgraph BOXT["Box detector training"]
        B1["Labelled frames + every 5th unlabelled frame<br/>2,141 frames: the box is the same for the whole video"]
        B2["PROCESSING<br/>cone mask, frames in 0–1, video mean/std"]
        B3["BOXING<br/>resize full frame to 256×256"]
        B4["AUGMENTATION<br/>same transform on frame + box mask<br/>then box back to a rectangle (rect_mask)"]
        B7["PROCESSING<br/>normalise with the video's mean/std"]
        B5["Box U-Net<br/>output 1×256×256, each pixel = P(inside box)"]
        B6["Loss: BCE against the rectangle box mask"]
        B1 --> B2 --> B3 --> B4 --> B7 --> B5 --> B6
    end

    subgraph VALVET["Valve U-Net training"]
        V1["Only the labelled frames<br/>3 per video = 195 frames"]
        V2["PROCESSING<br/>cone mask, frames in 0–1, video mean/std"]
        V3["AUGMENTATION on the full 0–1 frame<br/>same transform on frame + valve mask + box mask"]
        V4["BOXING<br/>rectangle around the augmented TRUE box mask<br/>+20% margin, randomly moved/resized ±10%<br/>crop, resize to 160×224"]
        V7["PROCESSING<br/>normalise with the video's mean/std"]
        V5["Valve U-Net<br/>output 1×160×224, each pixel = P(valve)"]
        V6["Loss: BCE or BCE + soft Dice<br/>whichever gives the higher validation median IoU"]
        V1 --> V2 --> V3 --> V4 --> V7 --> V5 --> V6
    end

    F --> B1
    F --> V1

    classDef proc fill:#dbe7fb,stroke:#4a6fd1,color:#000
    classDef box fill:#d9f2e3,stroke:#3a9a5b,color:#000
    classDef aug fill:#fde7cf,stroke:#d98a2b,color:#000
    classDef unet fill:#ece0f8,stroke:#8a5cc2,color:#000
    class B2,B7,V2,V7 proc
    class B3,B5,B6,V4 box
    class B4,V3 aug
    class V5,V6 unet
```

The valve model is trained on crops around the **augmented true** box, moved and resized randomly by about ±10% *after* augmentation. Augmentation moves the box along with the frame, so without this jitter every crop would be perfectly centred. At test time the box comes from the box detector and won't be perfect, so the model has to cope with crops that aren't.

**±10% is a starting value.** Once the box U-Net works, measure how far its boxes are off on held-out expert videos (centre and size), and set the jitter to match those errors. Also check what share of the valve pixels each crop keeps.

## 2. Predicting a test video (detail)

```mermaid
flowchart TD
    TV["One test video<br/>H×W×T, e.g. 586×821×103"]
    PR["PROCESSING<br/>cone mask, frames in 0–1, video mean/std<br/>same as training, nothing random"]
    TV --> PR

    subgraph S1["Step 1: find the box (once per video)"]
        A1["Resize every frame to 256×256, normalise"]
        A2["Box U-Net on every frame<br/>gives T maps of P(inside box)"]
        A3["Average the T maps<br/>threshold 0.5, keep the largest blob"]
        A4["Rectangle around the blob<br/>scale back to H×W, add 20% margin"]
        A1 --> A2 --> A3 --> A4
    end

    subgraph S2["Step 2: segment the valve (every frame t, no augmentation)"]
        C1["Crop frame t to the predicted box<br/>resize to 160×224, normalise"]
        C2["Valve U-Net gives a 160×224 map of P(valve)"]
        C1 --> C2
    end

    subgraph S3["Step 3: way back (processing)"]
        M1["Resize each map to the crop's size<br/>paste into an all-zero H×W map, 0 outside the cone"]
        M2["Stack into H×W×T, threshold (tuned on validation, 0.3–0.7)"]
        M3["Optional cleanup: remove small blobs<br/>only if it raised the validation score"]
        M4["Flatten in (H, W, T) order: index = (h·W + w)·T + t<br/>run-length encode, write name_i, [start, length]"]
        M1 --> M2 --> M3 --> M4
    end

    PR --> A1
    PR --> C1
    A4 --> C1
    C2 --> M1

    classDef proc fill:#dbe7fb,stroke:#4a6fd1,color:#000
    classDef box fill:#d9f2e3,stroke:#3a9a5b,color:#000
    classDef unet fill:#ece0f8,stroke:#8a5cc2,color:#000
    class PR,M1,M2,M3,M4 proc
    class A1,A2,A3,A4,C1 box
    class C2 unet
```

**Validation runs this same pipeline** on the held-out expert videos, using the *predicted* box, and scores them with `median_iou`. With the true box instead, the score looks better than what Kaggle will give us.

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
    O["1×1 conv + sigmoid<br/>1×160×224, each value 0–1 = P(valve)"]
    I --> E1 --> E2 --> E3 --> E4 --> BN --> D4 --> D3 --> D2 --> D1 --> O
    E4 -. skip .-> D4
    E3 -. skip .-> D3
    E2 -. skip .-> D2
    E1 -. skip .-> D1
```

- **Layout** follows Corinzia et al. 2020: 18 convolutions of size 3×3 and 4 poolings. Use padding 1 so the output has the same size as the input. The paper gives no channel counts, so 32 → 512 is our starting choice.
- **Starting settings from the paper:** Adam, learning rate 0.001, batch size 16, stop when the validation score stops improving, threshold 0.5 (tuned later).
- **The box U-Net** is the same network with a 1×256×256 input, so its bottleneck is 512×16×16.

## What the U-Nets predict

- **A map, not coordinates or a class.** The output has the same height and width as the input, with one number per pixel between 0 and 1.
  - Valve U-Net: the probability that this pixel is valve.
  - Box U-Net: the probability that this pixel is inside the box.
- **During training**, the loss compares that map pixel by pixel with the true mask.
- **It becomes a 0/1 mask only after thresholding.** The box maps are averaged over the video and turned into one rectangle. The valve maps are pasted back into full frames and thresholded.
- **The valve U-Net learns from 195 frames but predicts on every frame**, since we don't know which frames Kaggle scores.

## Augmentation settings

| Use | Don't use |
|---|---|
| Rotation ±15°, zoom 0.9–1.1, shift up to about 10%, shear ±5°, deformation grid (random shifts on a 6×6 grid, std 2% of the frame size), depth gain ±30%, gain ×0.9–1.1, gamma 0.85–1.15 | **Left–right flip**: the mirror image of the mitral valve is roughly where the tricuspid valve sits, so the model would learn to segment the wrong valve. **Upside-down flip**: real scans never look like that. |

- **Call it as** `augment(frame, valve_mask, box_mask)` for the valve model (on the full frame, before cropping), and `augment(frame, box_mask)` for the box model (on the 256×256 frame). Frames must be in **0–1, before normalisation**.
- **Then turn the box back into a rectangle** with `rect_mask(box_mask)`. Rotation and deformation tilt and bend the box, but the real boxes are always axis-aligned rectangles. The rectangle is the box U-Net's target and the area the valve crop is taken from.
- **10% of calls skip augmentation entirely**, so the models also see untouched frames like the test frames. Without this, only about 1% of draws would come out untouched.
- `torchvision.transforms.v2` applies one random transform to a frame and all its masks when they are passed in the same call, with the masks wrapped as `tv_tensors.Mask`. Masks are always resized with nearest-neighbour, so they stay 0/1.
- **Elastic deformation is a hand-written deformation grid**, not `v2.ElasticTransform`. ElasticTransform's strength is in pixels, so the same setting is about 5× stronger on 112×112 amateur frames than on 600×800 expert frames, and strong settings smear the image. The grid's strength is a fraction of the frame size. See `augmentation/augment.ipynb`, section 5.
- **Brightness by hand: depth ramp, gain and gamma**, on 0–1 frames before normalisation, clamped to 0–1. All three keep black at 0, so no cone mask is needed.
  - **No additive shift:** it would skip the pixels that are exactly 0, about a quarter of the pixels inside the cone, and leave black patches in the blood pool.
  - **Not on normalised frames:** there, a multiplication changes contrast instead of brightness (see [Why normalise after augmentation](#why-normalise-after-augmentation)).
- **Check** (`augmentation/augment.ipynb`, section 9): plot augmented frames with the valve and box outlines on top, for an **expert and an amateur** frame, including the final 160×224 crop. The valve outline must still sit exactly on the valve, the valve must stay inside the box, and both masks must stay 0/1. On the 112×112 amateur frames the thin valve must still be *visible* after being enlarged about 4×, not just present in the mask.
- **Speed:** full expert frames (about 600×800) are slower to augment than crops. The valve U-Net only uses 195 frames per epoch, so this is fine; for the box model, augment after resizing to 256×256.

## Choosing the loss

IoU can't be trained on directly, because thresholding has no gradient. So we train with a stand-in loss and choose it by the real score.

1. Two candidates:
   - **BCE.** The paper's U-Net used it, and weighting it towards the valve pixels didn't help.
   - **BCE + soft Dice.** Dice is a smooth version of overlap and isn't fooled by the 99% background. Compute it **per frame**, then average over the batch, because Kaggle scores each frame separately.
2. Train the same model with each loss: same seed, same folds, only the loss changes.
3. Compare the **5-fold median IoU**, not the loss values. Values from different losses can't be compared.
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

## Later experiments (one at a time, keep only what raises the 5-fold score)

1. **Neighbouring frames as input.** Stack frames t−1, t and t+1 as 3 input channels, so the model can see what moves. The valve is the fastest-moving thing in the crop.
2. **Pseudo-labelling.** Predict on unlabelled training frames close to the labelled ones, keep confident predictions as extra labels, and retrain.
3. **Motion channel.** Add |frame − per-pixel median over the video| as an extra input. This is the idea behind RNMF (Dukler et al. 2018).
4. Crop margin and crop size.

## Timeline

- **Day 1:** agree on the shared conventions. Each part starts on raw frames divided by 255.
- **By Mon 14 Dec:** the three parts joined, valve U-Net trained, first real submission.
- **15–19 Dec:** experiments, judged on the 5-fold expert score, not the public leaderboard (only 10 videos).
- **20–21 Dec:** choose the 2 graded submissions, check the code reruns from scratch, and each person writes their own Moodle description (not shared within the team).

## Repo notes

- `data/*.pkl`, the PDFs and `*.pt` / `*.pth` checkpoints are git-ignored. Put your own copy of the data in `data/`.
- Clear notebook outputs before committing. Embedded videos made `task3.ipynb` 40 MB.
- Read papers for ideas, but don't copy code from their repositories, e.g. `lucori/NN-MitralSeg` (it also contains EchoNet labels, which count as external data).

## References

- Corinzia et al. 2020, *Neural collaborative filtering for unsupervised mitral valve segmentation in echocardiography*: <https://arxiv.org/abs/2008.05867>
- Dukler et al. 2018, *Automatic valve segmentation in cardiac ultrasound time series data*: <https://ww3.math.ucla.edu/camreport/cam18-09.pdf>
- Ronneberger et al. 2015, *U-Net*: <https://arxiv.org/abs/1505.04597>
- *Mitral Valve Segmentation and Tracking from Transthoracic Echocardiography Using Deep Learning*, Ultrasound Med. Biol. 2024: <https://pubmed.ncbi.nlm.nih.gov/38341361/>
