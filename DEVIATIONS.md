# Methods and limitations · Mission 02

The dashboard distinguishes the original precomputed survey from a new import. The **Synthetic demo** badge identifies the original data. Both sample buttons run the new local analysis code and carry a **Synthetic test** badge. The Field lab practice cases are a separate training exercise for the reviewer.

## From evidence to a decision

| PS2 area | Current implementation | What to check in the field |
| --- | --- | --- |
| A · Integration | `analysis.py` pairs files by CSV filename or stem, accepts acoustic features, normalizes labels, collapses exact duplicate media pairs and reports conflicts or missing values. | Cropping or recompression can hide a duplicate. Confirm sensor IDs and timestamps. |
| B · Recognition | Audio is mixed to mono and resampled to 48 kHz for BirdNET, with 3-second segments. A spectral profile, peak frequency, spectral contrast and flatness support quality checks. SSD finds up to five animal regions. MobileNetV2 proposes labels from the full frame and crops. | Simultaneous peaks may be harmonics. Broad animal classes, obscured animals and unfamiliar local taxa need expert review. The image model has a limited vocabulary. |
| C · Combined evidence | Spectral and peak-frequency distances are averaged into one acoustic distance. Audio and image distances then use weights based on the poorer quality of each pair. The inspector reports the weights for the nearest reference. Quality also scales direct model suggestions. Clean audio, usable images and local reference matches supply suggestions. Disagreement among strong suggestions or multiple detected subjects triggers review on unlabelled records. Habitat match and circular hour proximity describe ecological fit to the nearest labelled group. | BirdNET common and scientific names share an identifier. Selected broad visual groups can agree with more specific labels. Aliases outside the bundled vocabulary may still require review. A habitat or time mismatch may reflect sampling bias. |
| D · Discovery | With at least four valid descriptors of a type, the program masks 22% of entries in three copies and fits a regularized linear reconstruction model. It combines the reconstructed and original vectors. Complete-link clustering groups eligible rows at distance 0.14 with a minimum of two members. | This is batch-level self-supervision. The pretrained networks stay fixed. The grouping can change when you add examples. Shared background sounds may cluster. |
| E · Open-set decisions | Strong matches, unfamiliar candidates, ambiguity and noise have separate decisions. `SKIPPED` records have no usable signal. Distant or repeated unmatched patterns prompt a field check. | An unfamiliar pattern cannot establish a new species. Environmental noise and model errors can both look unusual. |
| F · Review priority | The interface exposes the matching evidence, decision scores, image regions, spectrogram, site and time context, and five priority factors. | Review priority ranks leads. It provides no estimate of population size or conservation status. |

### Decision thresholds for imports

- References have their own annotations and are excluded from scoring. A record cannot use itself or a shared media file as its own nearest reference.
- A local match requires distance below 0.09. Very similar competing labels, poor ecological fit, competing high scores and multiple detected subjects can produce ambiguity. Reliable single-source evidence may still produce a decision when the other modality is missing.
- A top score of 0.70 can support a provisional known match. Intermediate scores trigger review. At low model scores, distance at least 0.20 from the supplied references can support a candidate. Without comparable references, a weakly matched singleton stays ambiguous until similar evidence recurs.
- Spectral contrast estimates signal quality. It differs from a laboratory SNR measurement. Low-contrast audio, a strong background class or silence can lead to a noise decision. Blurred images lose influence. Repeated interference still needs human checking.
- The priority score assigns 25% to cluster size, 20% to distinct sensors, 15% to distinct hours, 25% to novelty and 15% to usable evidence. Saturation occurs at eight observations, three sensors and five hours. Missing sensor and hour metadata reduce those contributions.
- Similarities and decision scores are uncalibrated. Thresholds are prototype choices. Use expert-labelled validation data to tune them before a field deployment.

## Results and boundaries

The archived pipeline reports **41 of 42** robustness checks passed. Under the −6 dB shift, re-estimating the noise threshold left the count at 31, equal to baseline. The check expected an increase. Keeping the original cutoff raised the count to 43. Both the archived result and its failed check remain visible in Field lab.

The current import path has separate automated tests in `tests.py`. The included feature CSV is a small controlled demonstration. Its test labels are withheld from decisions and the table counts status predictions separately from exact names. No independent camera-trap or field-recording benchmark is included.

The 3D observatory and gradient images belong to the archived synthetic data. New uploads use the dashboard, local model detections and evidence notes. Saved imports, media and observation review history live in the local SQLite archive. Temporary imports and Field lab practice progress last for the browser session. The local server is intended for a single trusted computer.

See [README](README.md) for installation, credits and the presentation sequence. [The original notes](ORIGINAL-NOTES.md) apply to the earlier project.
