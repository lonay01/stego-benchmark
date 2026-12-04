# Physical channel protocol

**Revision: 5 December 2026 — four-message boards, four modes, seven conditions.** The planned main run uses 29 methods, 100 COCO images, four saved messages per image, and all four modes: **Native and Matched PSNR 39, 42, and 45 dB**. Each photograph contains four versions of the same image from one method and one mode, with different messages. This revision replaces the earlier four-method board, five-message physical plan. It does not change the embedding bank, earlier results, or the digital and neural protocols.

**Evaluation policy:** report [author reference results, our clean baseline, and paired channel degradation](https://github.com/lonay01/stego-benchmark/blob/main/docs/evaluation-baselines.md). Show absolute recovery and the change from the same saved carrier's clean decoding; published results are contextual references, not the subtraction baseline. The frontal photograph is not a distortion-free control.

This protocol tests watermark recovery after **screen–camera transmission**. It reuses the saved COCO carriers from the [digital](https://github.com/lonay01/stego-benchmark/blob/main/docs/digital-channel-protocol.md) and [neural](https://github.com/lonay01/stego-benchmark/blob/main/docs/neural-channel-protocol.md) experiments, selecting four of their five full-payload messages and retaining all four mode configurations. The marked images are displayed on a monitor and captured with an iPhone 15. Printing is not part of this experiment.

**Payload policy: full native payload, revision 21 September 2026.** The three channel protocols use one shared embedding bank. The earlier common-30-bit evaluation is not the policy for this run.

**Method update, 29 September 2026:** [Meta Revisited HiDDeN](https://github.com/lonay01/stego-benchmark/blob/main/docs/meta-hidden-revisited.md) replaces the old HiDDeN benchmark entry. Its saved carrier is 256×256 with 48 message bits, identical across all channels. The screen-camera implementation must explicitly record any display scaling and its rectification grid; the 512-pixel COCO source is not this method's marked carrier. Do not silently upsample the embedding bank or pool old HiDDeN scores with Meta. After removing the three blocked entries, the active scope is 29 entries.

The acquisition uses a **2 × 2 grid of four message variants of the same image**, with **one captured photograph per board and physical condition**. There are no three-shot repeats and no best-frame selection. Extraction is assisted by external geometric markers; this is not a test of unaided image localisation.

## 1. Images, messages, and methods

Use the same fixed set of N COCO source images, prepared as 512 × 512 RGB PNG files. This is the source-corpus resolution, not a requirement that every method's saved carrier be 512 × 512. Source IDs, preprocessing, and file hashes must agree with the corresponding digital and neural runs. N = 5 is the small validation run; N = 100 is the planned main run. Increasing N must not change the settings or task assignments of existing images.

### Carrier, display, and decoder resolutions

For method i, let H_i × W_i be the height and width of its **saved marked PNG in the shared bank**. Reuse that PNG and its corresponding unmarked reference crop x_i exactly as recorded in the bank manifest. In the [production bank](https://github.com/lonay01/stego-benchmark/blob/main/embedding-bank/production/README.md#frozen-configurations), smaller carriers are central pixel crops of the frozen RGB512 source, without external resizing. The selected carrier sizes are 128, 224, 256, 400, and 512 pixels per side. These are frozen implementation settings, not sizes selected from physical-channel results.

| Stage | Resolution and rule |
|---|---|
| Saved carrier and quality reference | H_i × W_i; the marked PNG and its unmarked reference crop have the same size. Keep the existing bank files and hashes unchanged. |
| Display tile | 512 × 512 physical panel pixels for every method. Render a separate display raster using one frozen resampling implementation and coordinate convention; record the scale factors 512/W_i and 512/H_i. A 512 × 512 carrier needs no geometric resampling. |
| Rectified photograph | H_i × W_i RGB pixels. Map the photographed tile directly to this grid in one geometric resampling step; do not first produce a 512 × 512 crop and resize it again. |
| Decoder input | The H_i × W_i rectified PNG enters the same decoder adapter and preprocessing used for that carrier's digital Clean control. Internal model preprocessing remains unchanged and is recorded separately. |

For example, Meta Revisited HiDDeN keeps its 256 × 256 bank carrier, is displayed in a 512 × 512 tile, and receives a 256 × 256 rectified photograph through its existing adapter. Display enlargement is part of the physical channel; it does not change the bank's carrier resolution or payload capacity. Equal tile size means equal screen footprint, not equal source resolution, scene field of view, or camera sampling per carrier pixel. Report those differences rather than treating all methods as 512 × 512 encoders.

### Messages and methods

For method i, use its **full supported message length L_i**, following the capacity definition, message generation, and interface rules in [Section 1 of the digital protocol](https://github.com/lonay01/stego-benchmark/blob/main/docs/digital-channel-protocol.md#1-images-and-messages). This is the capacity of the selected checkpoint and configuration at the fixed carrier resolution, not a theoretical maximum of the architecture or a guarantee of error-free recovery. For configurable lengths, document the finite supported candidate set and validate the selected length on a separate setup set before freezing the run. Do not shorten messages for a difficult screen, angle, image, or PSNR target.

Select the existing message replicates **m01, m02, m03, and m04**, before inspecting physical results. Keep m05 in the bank but do not capture it in this campaign. Do not generate replacement messages: load the complete expected bits, keys, and payload metadata belonging to each saved carrier. The bank's seeded assignment is unchanged; equal-length interfaces share messages, while different capacities can share a prefix but **all L_i bits are scored**. This gives N × 4 image–message pairs per method in Native mode and another N × 4 at each Matched target (39, 42, and 45 dB), subject to recorded availability. Cross-method and cross-channel pairing uses COCO ID, message ID, and mode; full messages need not have the same length across methods.

Do not repeat a short message to fill a larger payload, add benchmark-level ECC, or score only the first or last 30 bits. Mandatory native ECC remains part of the selected implementation. Record L_i, raw/coded output length, reserved positions, bit order, and ECC configuration separately. Reserved detection bits and parity bits are not independent message capacity and must not be overwritten. For a raw-bit interface, score all exposed variable message bits; for a mandatory-ECC interface, score the complete useful message after native decoding and report raw coded-bit errors separately where available. Label these interfaces in every comparison. Keys and reserved-bit settings remain identical between modes and channels.

The planned set contains the same 29 existing-image entries as the neural protocol:

| Selected carrier size | Entries | Methods |
|---|---:|---|
| 128 × 128 | 6 | FIN HEAVY, ARWGAN, PIMoG, SSRH, MBRS, CIN |
| 224 × 224 | 1 | SepWater |
| 256 × 256 | 6 | Meta Revisited HiDDeN, RoSteALS, VINE-B, VINE-R, MaskWM, SepMark (robust tracing) |
| 400 × 400 | 1 | StegaStamp ONNX benchmark |
| 512 × 512 | 15 | TrustMark-Q, TrustMark-B, TrustMark-P, WAM, VideoSeal, PixelSeal, ChunkySeal, InvisMark, RivaGAN benchmark, DWT-DCT-SVD, SSL Watermarking (multibit), Robust-Wide, EditGuard (copyright component), FNNS (OmniSealBench implementation), DistSeal (post-hoc DC-AE) |
| **Total** | **29** | Entries include checkpoint variants; they are not 29 independent architectures. |

The nine generation-time methods are excluded. Inclusion here does not establish that an adapter or checkpoint has passed validation. The [catalogue](https://github.com/lonay01/stego-benchmark/blob/main/docs/model-catalogue.md) implementation and payload-interface restrictions remain in force; carrier resolution is taken from the selected production-bank configuration, not from an older 512 × 512 adaptation. Missing weights, dependencies, or an incompatible payload interface are explicit blockers, not permission to substitute another method.

Use the shared preflight records for full-message decoding at the selected carrier resolution and after PNG saving and reloading, with the frozen decoder preprocessing. Historical author-resolution and resolution-adaptation diagnostics remain separately labelled; do not add a new 512 × 512 bank adaptation for this channel. Validate the payload interface before the full run; do not hide clean recovery errors by selecting favourable images or reducing message length.

## 2. Reuse of the existing embedding bank

**No new encoding is required for this physical campaign.** The production notebook's default persistent location was `MyDrive/watermarking_production_bank_v1`; locate and confirm the actual bank rather than assuming that a directory name proves completeness. Reuse its PNGs, unmarked reference crops, messages, keys, configuration records, and compatible Clean results. Copy the required subset to local persistent storage for acquisition, preserving file bytes and provenance. Acquisition must not depend on downloading a carrier from Drive for every photograph.

Check that selected files exist, their hashes and dimensions match their records, and each joins unambiguously to its message, mode, checkpoint, and Clean record. Missing or unmatched carriers are explicit coverage statuses, not a reason to silently re-embed or substitute m05. If reconstruction of genuinely lost files is needed, request separate approval and preserve the original provenance. Do not rerun an embedding notebook over the existing bank.

### Native

- Load the exact saved Native PNG from the selected production bank.
- Keep its reviewed method-specific export/quantisation and decoder configuration unchanged; do not re-serialise the bank to a different rounding rule.
- Use its measured quality relative to the corresponding unmarked crop. Do not adjust PSNR.

### Matched Quality: 39, 42, and 45 dB

Select saved carriers at **39, 42, and 45 dB**, each with the bank's tolerance **±0.05 dB**, measured against the corresponding unmarked H_i × W_i reference crop **before display and capture**. All three targets are included and analysed separately. A missing target remains unmatched or unavailable; do not substitute another PSNR target or Native for it.

For provenance, the selected production bank constructs matched candidates using the scalar residual between x (the unmarked crop x_i) and y (the exact saved Native RGB8 carrier), on the same H_i × W_i grid:

$$
y_\alpha = Q\left(\operatorname{clip}\left(x + \alpha(y-x),\,0,\,1\right)\right).
$$

Q rounds the matched candidate to the 8-bit grid. One scalar alpha controls the entire residual. The production specification uses alpha in [0, 4], 64 bisection iterations, and PSNR only, without decoder feedback. **No pixel-wise correction or mixing of neighbouring candidates is allowed.** Reuse the bank's matching records; do not repeat or retune this search for photography.

Retain alpha, achieved PSNR, matching status, and failure reason for every selected pair and target. A candidate outside tolerance is not labelled matched. Search failure does not prove mathematical unattainability. If matching succeeded but the watermark does not decode, that remains a valid robustness result.

Matched Quality aligns pixel distortion **while retaining each method's full selected payload**; it does not equalise payload length, carrier resolution, or perceptual quality. Also report SSIM and LPIPS. The reference remains the corresponding unmarked COCO crop x_i, not an autoencoder reconstruction or an enlarged display raster. Encoder and decoder settings do not change in response to physical-channel results. **Do not adjust PSNR after display scaling, photography, or rectification.**

Native and matched carriers retain their original shared-bank provenance. Reuse previously saved PNGs only when source hashes, complete messages, payload-interface metadata, keys, checkpoint, embedding settings, and the scalar-matching specification agree. The physical experiment adds display rasters and captured derivatives; it does not overwrite bank files or re-embed specifically for a different condition.

## 3. Pipeline and four-image acquisition

```mermaid
flowchart TD
    S["Existing bank: unchanged H_i × W_i PNGs<br/>Native and Matched 39 / 42 / 45 dB; m01–m04"]
    S --> G["Render a 2 × 2 board; 512 × 512 panel pixels per tile<br/>One method, one image ID, one mode; four messages"]
    C["One of seven registered conditions<br/>Distance, angle, or lighting"] --> P["One iPhone capture"]
    G --> P
    P --> O["Archive original photograph<br/>Board ID and acquisition metadata"]
    O --> R["Find external markers<br/>Rectify each region directly to its H_i × W_i grid"]
    R --> D["Same decoder adapter and preprocessing as Clean"]
    D --> B["Score all L_i message bits<br/>Record capacity and recovery"]
    M["Expected full messages from bank<br/>Scoring only"] -.-> B
    S --> K["Reuse compatible Clean decoding<br/>and pre-display embedding quality"]
    B --> T["Results by image, condition, method, and mode<br/>Absolute recovery and paired degradation"]
    K --> T
```

### Display board

- The primary display is one monitor operating at **2560 × 1440 physical pixels**, subject to hardware verification. Record its exact model, panel dimensions, refresh rate, display profile, brightness setting, and connection. The label “2K” alone does not identify these properties.
- Display each image in a **512 × 512 panel-pixel tile** in a centred 2 × 2 layout. Produce the tile from its unchanged H_i × W_i bank PNG using the frozen display resampler, including its library/version, kernel, coordinate convention, clipping, and quantisation rules. Use the same rule across methods, modes, and conditions; do not choose a filter by BER. Verify that the completed board raster maps 1:1 to panel pixels with a pixel-grid test; a 512-pixel UI rectangle is not sufficient evidence. This board-to-panel mapping is distinct from the deliberate carrier-to-tile scaling. Disable fit-to-window scaling and transitions. Freeze colour-management settings and record them.
- Put fiducial markers, borders, and a board identifier **outside** the four image regions. Fix their geometry, colours, and background before the run. Markers identify geometry and jobs; they do not encode the hidden message or recovered bits. Archive the complete board layout and displayed raster.
- Each board contains **one method, one COCO image ID, and one mode**, with m01, m02, m03, and m04 in the four slots. All four carriers therefore share the same reference crop and payload length. Different methods are captured on different boards. One complete board is needed per method–image–mode combination; do not group four methods together or make four separate message boards.
- Precompute message-to-slot assignment and board order from fixed image IDs and a frozen seed. Balance each message ID across the four positions over the image set; preserve the assignment across methods, conditions, and modes. Increasing N must preserve existing assignments. Do not require extra photographs to rotate an individual task through all positions.
- If a reserved slot is blocked or unmatched, retain its assignment and show the corresponding unmarked reference crop, rendered by the same display rule, as a labelled placeholder in the manifest. It is not a completed watermark trial. Do not move other methods into a more favourable slot after seeing results. A board with no eligible trials can be skipped with all affected statuses recorded.

### Camera and capture loop

Use one iPhone 15 on a stable mount, with the selected rear camera, orientation, capture resolution, and capture software fixed for the campaign. A Mac controls presentation and acquisition. USB [Continuity Camera](https://support.apple.com/en-us/102546) is a candidate transport, not a claim that captured frames are identical to the iPhone's stock Camera photos. Verify the actual capture interface, output format, resolution, and processing before the main run; do not mix video-stream frames and full-resolution still-photo modes within one campaign.

Disable optional portrait/background effects, automatic reframing, beauty filters, and flash where applicable. Fix the focus/exposure/white-balance policy for the whole run: record which settings can be locked and which remain automatic. Do not claim unavailable manual controls are fixed, or that automatic exposure values stay constant when lighting changes. Keep monitor auto-brightness, HDR, and adaptive/night colour settings off. Use the registered lighting profile for each condition, record measured illuminance at a stated location where available, and log any session changes. If no calibrated light meter is available, mark illuminance as unmeasured rather than inventing lux values. Avoid uncontrolled daylight drift.

For each scheduled board:

1. Present the complete board and wait for the predefined display/camera settling interval.
2. Trigger **one acquisition**, or accept the one predetermined post-settling frame if the fixed interface is stream-based. Do not use a burst and choose the sharpest or best-decoding frame.
3. Save the original capture and metadata locally, verify the board identity and file integrity, and checkpoint the job to persistent storage.
4. Advance only after the capture record has been committed. Cropping and watermark decoding may run later; they do not need to hold up acquisition.

The settling rule is chosen on a separate setup pilot and then frozen. Five seconds per board is a planning assumption, not a measured guarantee. A failed command or incomplete transfer can be retried under a fixed logged infrastructure-retry policy. All attempts remain in the acquisition log. A valid capture is not replaced because it is blurred, its markers are difficult to locate, or its watermark decodes poorly.

### Extraction of the four regions

Use one marker-based geometric procedure for all methods and modes. Estimate the planar mapping from the external markers and known board geometry, then resample each inner image region directly to that tile's **H_i × W_i RGB carrier grid**, read from the frozen bank manifest. The common procedure has a per-method output size, not a per-method search for favourable geometry. Compose the board/tile coordinate mapping and target-grid mapping into one geometric resampling step; do not introduce an intermediate 512 × 512 rectified image. A [homography](https://docs.opencv.org/4.13.0/d9/dab/tutorial_homography.html) provides perspective rectification; it does not recover optical detail lost in capture. Fix the marker detector, correspondence rules, any independently calibrated lens correction, interpolation, pixel-centre convention, colour conversion, and PNG export before evaluation. Avoid repeated resize/warp stages.

Archive the source photograph, marker coordinates, transforms, source-region dimensions in camera pixels, display scale factors, per-tile target H_i × W_i, rectification status, and the four rectified PNGs. Check each crop's dimensions against its bank carrier before passing it to the unchanged decoder adapter. A 512 × 512 display tile does not imply 512 independently resolved camera pixels, and rectification is not an inverse that restores detail lost during display or capture. Do not sharpen, denoise, colour-match to the original, or search for the crop with the lowest BER. Manual rescue crops, if examined, belong in a separate diagnostic analysis.

The tested system is therefore **screen–camera capture with common marker-assisted rectification**. Results do not establish that a watermark decoder can locate its image unaided or tolerate the same perspective without correction.

## 4. Physical conditions

The main matrix contains **seven physical conditions**, with **one capture per board per condition**. Change one distance, angle, or lighting factor relative to the baseline. This is not a full Cartesian product and does not estimate interactions such as distance plus angle plus glare. Intermediate 15° angles, opposite-side angles, and combined stresses are outside this revision.

| ID | Nominal lens-to-board-centre distance | Yaw | Pitch | Lighting | Captures per board |
|---|---:|---:|---:|---|---:|
| `screen_baseline` | 70 cm | 0° | 0° | Fixed diffuse room lighting | 1 |
| `screen_near` | 30 cm, subject to setup validation | 0° | 0° | Baseline lighting | 1 |
| `screen_far` | 100 cm | 0° | 0° | Baseline lighting | 1 |
| `screen_yaw30` | 70 cm | 30°, one fixed side | 0° | Baseline lighting | 1 |
| `screen_pitch30` | 70 cm | 0° | 30° upwards | Baseline lighting | 1 |
| `screen_dark` | 70 cm | 0° | 0° | External room lights off | 1 |
| `screen_glare` | 70 cm | 0° | 0° | Baseline lighting plus a fixed reflection source | 1 |

These are nominal setup targets, not measurements already obtained from the user's equipment. Validate visibility of all four tiles and markers on the setup pilot. If the whole board does not fit at 30 cm, select the nearest feasible distance using geometric visibility on setup targets, record the measurement, and amend the protocol for the entire campaign before collecting main-run data. Do not compensate by shrinking tiles, switching lenses, or adapting distance separately for difficult methods.

For the angle conditions, place the lens on an arc around the board centre at the stated distance and aim it at the centre. Horizontal displacement is to one fixed side, and vertical displacement is upwards; record the side and actual measured pose. Keep camera roll at zero. The angles describe an off-axis view of the screen, not a rotation of the saved photograph. Record nominal and measured distances/angles and the apparatus measurement precision. Do not move closer or zoom in to restore tile size after changing condition.

Define the three lighting profiles before the run. Baseline uses fixed diffuse room lighting. Dark means external lights are off, not zero light: the display remains illuminated. Glare uses the baseline lighting plus a directed lamp whose position, orientation, output setting, and resulting reflection location are fixed on setup targets. Do not move the lamp to attack one method or select its position by BER. Record the reflection footprint across the four tiles and keep message placement balanced. The three profiles are apparatus conditions, not claimed evenly spaced lux levels.

Monitor brightness, refresh rate, screen size, lens/zoom, capture format, and camera-control policy remain fixed. Lighting changes only in `screen_dark` and `screen_glare`; geometry changes only as specified in the table. Each condition starts from the same saved marked PNGs, never from a previously photographed image. Record the actual apparatus configuration, not just labels such as “bright” or “dark”.

Reuse compatible **digital Clean control** records for each exact saved marked PNG. If a necessary Clean record is missing, decode only that saved carrier with the frozen adapter and save the new record separately; no re-encoding is required. This control needs no photograph and is not the physical baseline: even a frontal photograph already includes the screen–camera channel.

### Workload

Let M be the number of methods, N the number of images, S the number of selected modes, and C the number of physical conditions. Here M = 29, S = 4, C = 7, and all four messages fit on one board:

- Existing marked PNGs selected from the bank: **M × N × S × 4 = 464 × N**. These are not newly encoded files.
- Physical captures: **M × N × S × C = 812 × N**. Do not multiply this count by four messages or divide it by four methods.
- Physical tile evaluations: **4 × M × N × S × C = 3,248 × N**.
- Digital Clean controls: **464 × N** selected carrier records, reused when compatible.

| Stage | N | Modes | Selected bank PNGs | Physical captures | Physical tile evaluations | Capture time at 5 seconds per board |
|---|---:|---:|---:|---:|---:|---|
| End-to-end canary | 5 | 4 | 2,320 | 4,060 | 16,240 | 5 h 38 min 20 s |
| Main run | 100 | 4 | 46,400 | 81,200 | 324,800 | 112 h 46 min 40 s |

These are upper planning counts assuming all selected carriers and modes are available. Five seconds is an unmeasured scheduling assumption. Setup, moving the camera, changing lights, infrastructure retries, extra storage delays, and decoding are additional. Estimate storage from measured pilot file sizes, including original photographs and all four crops; do not assume that the full run fits a particular SSD.

All four modes are part of the planned campaign; do not limit later modes to methods that performed well in Native. A completed compatible canary can be part of the 100-image run; its 4,060 captures are then already included in 81,200, not added again. Additional displays or phones are separate campaigns. Blocked and unmatched tasks remain visible in coverage records.

## 5. Metrics

| Quantity | Measurement |
|---|---|
| Payload | Full variable message length L_i in bits; L_i / (H_i × W_i) in bits per saved-carrier pixel; raw/coded length, reserved positions, and ECC reported separately. Display-tile area is not the embedding-density denominator. |
| Message errors | Full-message BER: number of incorrect information bits divided by L_i, at the declared raw or post-ECC message interface |
| Bit accuracy | 1 − BER |
| Paired channel degradation | Physical BER minus the same saved carrier's digital Clean BER, where both bit strings are valid; report paired sample size |
| Additional physical stress | BER in a non-baseline condition minus frontal-baseline BER for the same method, image, message, and mode, where both are valid; this does not replace the Clean comparison |
| Exact recovery | Fraction of full L_i-bit messages recovered without error; secondary and length-dependent, not a direct ranking across unequal lengths; distinguish conditional decoder recovery from the end-to-end result below |
| Embedding quality | PSNR, SSIM, and LPIPS between the unmarked reference crop x_i and marked PNG on their shared H_i × W_i grid **before display scaling** |
| Quality matching | Achieved PSNR, alpha, fraction within tolerance, and failure reason |
| Acquisition and rectification | Capture completion, correct board association, localisation/rectification success, H_i × W_i, display scale factors, and tile dimensions in the original photograph |
| Computational cost | Embedding, acquisition, rectification, and extraction time separately, with hardware and software settings |

Use reference bits only after extraction for scoring. Score complete decoded bit strings even when many bits are wrong. Report BER together with its coverage; do not invent a BER for a missing crop, missing string, length mismatch, or process crash. A native ECC rejection is a failed full-message recovery; post-ECC BER is unavailable if no message is returned. For valid, correctly associated photographs, also report **end-to-end exact recovery** over eligible tiles: a tile that cannot be rectified or for which the decoder returns no message is an unsuccessful recovery. Infrastructure failures, blocked methods, and failed matching are listed separately from captured-but-unsuccessful trials. Keep Clean failures in the records and include their valid bit strings in Clean and attack statistics; do not condition the physical results on successful Clean recovery.

As channel diagnostics, compute PSNR, SSIM, and LPIPS between each saved marked PNG and its rectified photograph on their common H_i × W_i grid using a fixed colour-conversion implementation. These include display resampling, display/camera colour response, and alignment error; they are not interchangeable with embedding quality and are not used to re-match PSNR or reject photographs. Record unmarked placeholder tiles as controls only if their separate control role is specified; their presence does not establish a calibrated false-positive rate.

## 6. Aggregation and comparison

- Average the four selected messages within each image, then average across images. There are **no repeated captures to average** in the main matrix. Show valid-message counts; incomplete groups must not be presented as complete four-message means.
- Report all seven physical conditions separately, along with digital Clean. The frontal physical baseline is not labelled distortion-free.
- Per-condition results are primary. If a secondary stress summary is reported, average within three families (distance: near/far; angle: yaw30/pitch30; lighting: dark/glare), then give these three families equal weight. Report the frontal baseline separately and show coverage in every contributing cell. This descriptive score does not estimate interactions and is not numerically interchangeable with the digital or neural macro-average.
- Keep Native, Matched 39, Matched 42, and Matched 45 in separate tables. Show L_i, H_i × W_i, bits per saved-carrier pixel, display scale factors, raw/ECC interface, actual embedding quality, Clean BER, physical BER, paired degradation, exact recovery, and costs together. Each mode's degradation uses its own exact carrier's Clean baseline. Do not pool modes or raw and post-ECC BER into an unqualified ranking, or pool bits across methods into one capacity-weighted average.
- Pairwise matched comparisons use common eligible image IDs and message-replicate indices and state the sample size; full messages may differ in length. Show both matching and acquisition/rectification coverage; do not hide missing cases behind averages over survivors.
- For 95% confidence intervals, use 2,000 paired image-level bootstrap resamples with a fixed seed. Each resampled image carries all its messages, modes, conditions, boards, and tiles across methods. Because a board contains only one COCO image, this preserves the shared-frame dependence rather than treating its four tiles as independent photographs.
- Preserve frame IDs, tile positions, device/display IDs, timestamps, and session blocks. These intervals describe image-sampling uncertainty conditional on the apparatus and sessions, not independent replication across phones, displays, or repeated captures. A single capture per task cannot estimate its shot-to-shot variance.
- Schedule methods and modes in balanced, interleaved order within each fixed physical condition. Record interruptions and session changes. Do not put one method consistently in a favourable slot or a different lighting session.
- Compare channels using the same pre-attack PNG and source records, restricted to m01–m04 and matched separately by Native, Matched 39, Matched 42, or Matched 45. Recompute the corresponding digital/neural four-message subset summaries rather than directly subtracting an old five-message or pooled-mode aggregate. Keep the original full-channel reports unchanged. Interpret the physical result as performance on this marker-assisted screen–camera setup, not all possible physical transmission.

This is a **capacity–quality–robustness comparison, not an equal-payload experiment**. BER normalises bit errors, not embedding load; exact recovery depends on message length. Interpret the joint trade-off and within-method channel changes rather than declaring a universal winner from BER alone. An equal-payload claim requires separately specified compatible configurations with equal actual information length, not a shorter scoring window. Do not present L_i × (1 − BER) as guaranteed usable throughput or channel capacity.

## 7. Scope, reuse, and run records

The primary campaign uses **one QHD display and one iPhone 15**, with the seven conditions above. Full HD and MacBook displays or another phone can be evaluated later using separately registered apparatus settings; their results must not be pooled as if only resolution changed. Different physical sizes, pixel densities, display profiles, and brightness can also differ. Printing, scanning, paper deformation, hand-held shake, varying tile sizes, combined distance/angle/light stresses, and generation-time watermarking are outside this version.

Before the main run:

1. Use separate setup targets and a few technical captures to verify carrier-to-tile rendering for every selected size, 1:1 board-raster-to-panel mapping, four-tile visibility, camera resolution, marker detection, native-size rectification, unchanged decoder preprocessing, colour conversion, lighting profiles, settling time, and persistent saving. Choose geometry from apparatus feasibility, not watermark BER.
2. Freeze the bank selection, display resampler, layout, placement schedule, camera geometry/control policy, lighting profiles, capture software, and rectification configuration. Give the campaign a new protocol/configuration ID.
3. Run the five-image canary for all 29 methods, all four modes, and all seven conditions. Check capture association, completeness, decodability of the files, coverage, runtime, and storage. Low watermark recovery alone is not an infrastructure failure and does not justify removing a method or image.
4. Once the pipeline is functioning, extend to N = 100. Reuse valid canary captures only if their full input/configuration provenance is identical. If a setting changes, retain the old captures under their original run ID and do not silently pool them into the new run.

Do not optimise acquisition or rectification separately for each method, or choose the layout by retaining only favourable decoding cases. Saving this protocol does not authorize or automatically start the long acquisition run.

Keep the source and marked PNGs, full board manifest, messages and required key state, matching records, original captures, crop transforms, rectified PNGs, per-task results, logs, and file hashes in persistent storage. The board manifest links each tile to its bank carrier and reference-crop hashes, H_i × W_i, panel-pixel bounds, display scale factors, display-resampler configuration, rectification grid, and decoder-preprocessing configuration. Record camera/display and software versions, checkpoint hashes, precision, actual exposure metadata where available, and the dates and measured geometry of each session. Preserve original capture files without messenger recompression; decoded RGB derivatives do not replace those originals.

Resume by validated job specification and input/output hashes, not filenames alone. Include the protocol revision, bank identity, board layout, message assignment, actual geometry, lighting profile, and decoder configuration in the job provenance. Do not recapture or re-embed completed valid tasks. Use committed completion records and targeted checks for incomplete or changed artifacts; provide full archive verification as a separate audit rather than rereading every photograph on every restart. Partial transfers remain incomplete, and retries retain their provenance. Prevent concurrent writers to the same run. Decoding can resume independently from saved photographs in the existing Linux/NVIDIA environments; moving acquisition to a Mac does not imply porting every model to macOS. A technically complete queue is not proof that every planned method or matching target was available.

This document specifies the next physical campaign; it is not evidence that the acquisition platform or this full physical matrix has already been tested. The September VideoSeal pilot, older common-30-bit runs, four-method boards, and pixel-wise PSNR-matching runs keep their original descriptions and files. Full-message metrics may be recomputed only from verified complete expected/decoded strings; re-scoring does not turn fixed filler into new random messages. This revision selects a subset of the existing bank and does not alter payloads, adapters, or bank files. New board composition requires new capture provenance; old photographs do not become compatible merely because a condition name matches. No released notebook, digital/neural protocol, or historical result is changed by this documentation update.
