# Stage 2: catalogue Zero-shot and source controls

## Added
- `POST /api/classification/catalog?batch_size=2&force=false` starts an in-process background job for CLIP Zero-shot classification of catalogue images.
- Classification is stored under each material's `classification` field, including model identity/version, class list, Top-5 scores and timestamp.
- Existing results from the same model id/version are skipped unless `force=true`.
- `GET /api/analytics/classification` returns total/classified/unclassified counts, class distribution, source distribution and model metadata.
- Web UI includes a Data Acquisition view for enabling/disabling configured sources, editing limits, saving settings, and launching collection and Zero-shot jobs.

## Important behavior
- Softmax scores are relative to the selected class list and are not calibrated probabilities.
- Classification requires a working CLIP artifact and local images. The reduced Colab export has neither model weights nor image files, so the endpoint can be wired and tested structurally but cannot complete inference until those assets are installed.
- Collection currently uses the existing NASA and ESA/Hubble adapters. The source registry controls those adapters; it does not dynamically create arbitrary new scrapers.
- Jobs are in-process and are lost if the API process stops. Persistent/distributed queueing is a later deployment improvement.

## Run
```powershell
python .\scripts\run.py all
```
Open Data Acquisition to configure the supported sources. Start classification after model weights and image files are present.
