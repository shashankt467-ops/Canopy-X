# Adaption Labs · Reviewer practice

Run **Connect Adaption.cmd** and enter your API key at the hidden prompt. In the local Field Lab select **Estimate credits**, review the quoted cost and choose **Generate** to start a paid job. Only a fixed synthetic task description and generation settings are sent. Use **Check status and import** to retrieve the latest job in this tab. If you restart, use **Find completed datasets** and **Sync cases**. Generated cases with invalid features can still appear in practice. Check the training source and accepted count before presenting results.

Field lab also runs a local five-neighbour triage experiment. Every fourth example within each baseline decision goes to the fixed test set. Local simulation perturbs the other minority-class records with missing metadata, missing images and a 1 dB signal shift. These are synthetic labels and their agreement measures imitation of the archived decisions. The experiment does not retrain BirdNET or MobileNet or alter field evaluation.

Download training seeds from Field lab, then use the displayed generation instructions in Adaptive Data. Load the generated JSONL or sync the configured dataset. Structured examples replace the simulation in this session. Duplicate feature vectors, including exact baseline test examples, are excluded. Ordinary prose cases remain available for practice. Inspect a matching observation for a similar case explanation. Refreshing restores local simulation.

The project uses the Adaption instruction-data workflow for reviewer training. Generated text exercises are kept separate from observations, species predictions, clustering and performance measurement.

## Dataset design

The draft requests 40 synthetic examples. No sensor files or account details belong in this prompt.

> CANOPY-X field triage. Generate synthetic examples for training biodiversity reviewers of forest microphone and camera-trap records. Each instruction is a short realistic English observation, under 35 words, with sensor evidence, habitat and time. Each response starts with exactly KNOWN, UNKNOWN_CANDIDATE, AMBIGUOUS or NOISE then a brief reason and one actionable verification step. Mix clear local reference matches, repeated novel calls across sites, conflicting sound and image evidence, blur, missing modalities, overlapping calls, wind and rain. Never claim a new species. No real locations or identifiers.

## Use a completed dataset

1. In [Adaption Labs](https://adaptionlabs.ai/app/dashboard), open a completed dataset and export JSONL. Inspect examples for factual errors and contradictory labels.
2. Choose **Field lab → Load JSONL**. The browser reads the file locally. A compatible row has `instruction` and `response` fields, or `messages` with a user and assistant entry. Responses must begin with a supported label. Unlabelled responses are ignored.
3. Choose a decision and compare it with the supplied explanation. The score measures agreement with that answer key.
4. For a configured dataset, **Sync cases** calls the local `/api/adaption` endpoint. The server uses a bearer key from its environment to read [the dataset download API](https://docs.adaptionlabs.ai/api/resources/datasets/methods/download). It accepts up to 4 MB and returns only the review prompt and response. Generated examples need domain review.

The shipped file `assets/review.jsonl` contains six local examples. The portable project contains no private draft ID or account key. The read-only API flow is covered by mocked and missing-key tests. No automatic generation or credit use occurs during launch, testing, or import.
