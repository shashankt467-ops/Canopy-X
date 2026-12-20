# Canopy X · Beyond the Canopy

Ooty Hacks 2026 · Mission 02

## Run online

[Open Canopy X on GitHub Pages](https://shashankt467-ops.github.io/Canopy-X/). Use a current desktop browser with WebAssembly, IndexedDB and Web Locks enabled. The dashboard loads the demo data first. The first analysis downloads Python and scientific libraries through Pyodide, plus ONNX Runtime Web and the relevant models for image or audio files. Large batches may exceed browser memory.

The Pages version runs the analysis and SQLite database in your browser. Each browser profile has its own archive in IndexedDB. Clearing site data removes that archive. Keep copies of your source files and export important results. This version has no shared cloud database. Gemini and Adaption account connections require the desktop version.

To test the static build locally, serve the project directory with a static HTTP server and append `?browser` to the localhost URL. The desktop launcher below continues to use the native Python server.

Canopy X helps a field team review recordings, photos and ecological measurements together. It flags recurring unfamiliar evidence for investigation. A candidate is a lead for a naturalist to verify.

## Start on Windows

1. Extract the entire ZIP to a writable folder. Keep the model and media folders together.
2. With 64-bit Python 3.12 on your PATH, double-click **Start Canopy.cmd**. If dependencies are missing, the launcher creates a local `.venv` and installs them from PyPI. This first install needs internet access. The model files are already included.
3. Keep the terminal open. The browser opens the dashboard at [127.0.0.1:8765](http://127.0.0.1:8765/). If that port is busy, use the address printed by the launcher. Press Ctrl+C in the terminal to stop.

The prepared copy on the original Windows computer includes two local runtime packages for Python 3.12. The portable ZIP omits machine-specific packages. Opening the HTML file directly does not start the analysis server.

For manual installation from the project folder on Windows, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe server.py
```

For macOS or Linux use `python3 -m venv .venv`, then run the last two commands with `.venv/bin/python`. The app was tested on Windows. Use a current browser with WebGL for the optional 3D view.

## Two-minute presentation

1. **Overview** opens a synthetic forest survey. Switch **Hourly** to **Habitat**, then select a habitat or hour to see the observations behind it.
2. **Observations** lets you play a recording and inspect its spectrogram, camera image, nearest match and explanation. Filter to candidates and export the filtered rows. Imported BirdNET detections offer timestamp playback. Observations matched to a local reference offer side-by-side evidence comparison.
3. **Clusters** ranks recurring signals. Select a group to compare its members, sensor coverage, time spread and next field check. A repeating device artefact can also form a cluster.
4. Choose **Import data → Run sample CSV**. Eight synthetic records contain two reference patterns and six labelled tests. The two unusual calls form one cluster. The analysis log and held-out table show what matched. Change the sample CSV and re-import it for a live experiment.
5. Choose **Import data → Test bird image**. Open the evidence to see local detection and classification on the generated hornbill artwork. This exercises the actual model path. The image is synthetic.
6. **Field lab** provides a reviewer quiz and the original project's archived robustness checks. **3D view** opens the original interactive demonstration for the seven archived runs.

## Bring field data

Choose all of the relevant files together in **Import data**. Match a recording and a photograph by stem, for example `ridge01.wav` and `ridge01.jpg`. You can also reference different filenames in a UTF-8 CSV. See [the working sample](assets/template.csv).

| Column | Use |
| --- | --- |
| `obs_id` | Unique identifier. A matching filename stem can link media automatically. |
| `audio`, `image` | Basenames of files included in the same selection. Either can be empty. |
| `sensor`, `habitat` | Sensor ID and habitat name for spread and ecological context. |
| `hour` | Local hour from 0 to 23. A `timestamp` containing the time of day also works. |
| `peak_freq_hz`, `snr_db` | Acoustic measurements for feature-only records. Decoded recordings supply their own estimates. |
| `reference_label` | Trusted reference name. `species` and `label` are aliases. Leave blank on records to predict. |
| `truth` | Optional evaluation target. Use an exact reference name or `KNOWN`, `UNKNOWN_CANDIDATE`, `AMBIGUOUS`, `NOISE` or `SKIPPED`. Predictions never use this column. |

Select up to 100 observations and 128 MB per batch. CSV files can be up to 2 MB. Audio supports WAV, FLAC, MP3 and OGG subject to codec availability. Analysis reads the first 30 seconds. Images support JPEG, PNG and WebP up to 30 megapixels. Exact duplicate media pairs are collapsed and conflicts are reported. Unreadable or missing evidence appears in the analysis log.

The server listens on this computer only. Imports are processed locally. With **Save import locally** selected (the default), the app stores the results and associated media in canopy.sqlite3 beside server.py. Reopen a saved import in the dataset selector. In Observations, record a reviewer name, decision and note to append to its review history. Clear the save checkbox for a temporary batch. The export contains derived observations and may include your metadata. **Clear filters** before exporting if you want the entire batch.

## Adaption Labs

Field lab starts with six locally written exercises. To use a completed Adaption instruction dataset, select **Field lab → Load JSONL**. Each line should have a short observation and a response starting with one of the four review codes. Chat-style `messages` with user and assistant roles are supported too.

```json
{"instruction":"Two distant recorders captured the same unfamiliar dawn call on different mornings. Both clips are clear.","response":"UNKNOWN_CANDIDATE · Compare the clips with regional references and rule out a recurring device sound."}
```

Use **Connect Adaption.cmd** for live Field Lab access. Estimate the cost before selecting **Generate**, which spends Adaption credits. The request uses a fixed description. Sensor files stay local. For existing completed datasets under 4 MB use **Find completed datasets** and **Sync cases**. See [Adaption setup](ADAPTION.md).

## Test and interpret the results

Run `python -B tests.py` in the environment used by the server, or `.\.venv\Scripts\python.exe -B tests.py` after a launcher installation. The tests cover offline inputs, real model execution on synthetic fixtures, missing data, noise, duplicates, multiple tones, withheld labels, routes and a simulated Adaption download.

The held-out table reports precision and recall per decision. Named targets count as known in this table. Exact name matching is reported separately. A missing denominator displays a dash. Only reference labels are used for matching. Feature learning and clustering use the current batch, so labels held out within a batch are a diagnostic. Use independent sites, dates and expert annotations for any claim about field performance.

Read [Methods and limitations](DEVIATIONS.md) for thresholds, failure cases and archived results. [Original notes](ORIGINAL-NOTES.md) describe the earlier project and may mention tools and settings outside this edition.

## Model and asset credits

- Powered by [BirdNET](https://birdnet.cornell.edu/) v2.4, developed by the K. Lisa Yang Center for Conservation Bioacoustics at the Cornell Lab of Ornithology and Chemnitz University of Technology. The [ONNX conversion](https://huggingface.co/tphakala/BirdNET-v2.4) and labels are bundled for non-commercial use under CC BY-NC-SA 4.0. See [license](models/BirdNET-license.txt) and [model card](models/BirdNET.md). The included weights are unchanged.
- [SSD MobileNet v1](https://github.com/onnx/models/tree/main/validated/vision/object_detection_segmentation/ssd-mobilenetv1) and [MobileNetV2](https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet) from the ONNX Model Zoo, with [ImageNet labels](https://github.com/pytorch/hub/blob/master/imagenet_classes.txt). See [ONNX license](models/onnx-license.txt).
- Original project data, synthetic media and 3D observatory. [Three.js](vendor/three-license.txt) and [Lucide icons](assets/lucide-license.txt). The forest and hornbill illustration is AI-generated.

## Evaluate held-out field sites

In **Import data**, select the survey CSV and its media together, then check **Evaluate held-out sites**. Use a consistent site identifier for each recording location. Every row needs a site, and the batch needs at least two distinct sites. A CSV can look like this (illustrative filenames):

```csv
obs_id,site,audio,image,reference_label,truth
A01,north,a01.wav,a01.jpg,Great Hornbill,Great Hornbill
B01,south,b01.wav,b01.jpg,Great Hornbill,Great Hornbill
B02,south,b02.wav,,,UNKNOWN_CANDIDATE
A02,north,a02.wav,,,NOISE
```

Supply independent expert annotations in `truth`. Use a species name for exact recognition, `UNKNOWN_CANDIDATE` for an expert-designated unfamiliar observation, or one of the other decision codes. Leave truth empty on unscored observations. The unknown truth label is explicit. Omitting a species from local references alone does not establish that it was unseen during network pretraining.

The **Held-out field sites** report on Overview scores each labelled observation once per mode. In each fold, the other sites supply the local reference labels and fit the feature reconstruction. Held-out observations are classified against those references and clustered together to allow repeated signals within the held-out survey. The fixed pretrained networks and decision thresholds are shared across folds. Audio-only includes supplied acoustic measurements. For a paired-media comparison, provide usable recordings and images for every scored observation.

Named-species accuracy uses all named targets, including missed decisions. Macro F1 averages species represented among named targets. Unknown recall measures detected expert-labelled unknowns. Unknown precision measures correct alerts among all candidate alerts. False alert rate uses all labelled non-unknown observations as its denominator. Missing evidence remains in the comparison. Expand a site or the individual predictions to inspect failures.

### Demo reference photographs

Synthetic observations use illustrative reference photos based on the nearest demo label. The photos do not establish the identity of an unknown signal or replace its original analysis data. Uploaded observations use their own images. The example blackbird (thrush family) comes from the included CC0 wildlife catalog, record CX-ADED40E2. Additional public-domain and CC0 references from Wikimedia Commons are [Yellow Warbler by Nate Rathbun, USFWS](https://commons.wikimedia.org/wiki/File:Yellow_Warbler_(34723079482).jpg), [Green tree frog by Jane M. Rohling, USFWS](https://commons.wikimedia.org/wiki/File:Green_tree_frog_on_green_leaf.jpg) and [Cretan Cicada by Iainmccurdy](https://commons.wikimedia.org/wiki/File:Cretan_Cicada.jpg).
