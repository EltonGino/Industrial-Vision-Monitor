# API reference

The FastAPI service defaults to `http://127.0.0.1:8000`. OpenAPI documentation is available at `/docs` while the service is running.

## Start the service

```bash
make run-api
```

The browser dashboard origins `http://localhost:5173` and `http://127.0.0.1:5173` are allowed by CORS.

## Endpoints

| Method | Path                                        | Purpose                                                                  |
| ------ | ------------------------------------------- | ------------------------------------------------------------------------ |
| `GET`  | `/health`                                   | Service name, version, and health status                                 |
| `POST` | `/videos/process`                           | Upload a video and queue a run                                           |
| `GET`  | `/videos/{video_id}`                        | Read lifecycle status, result counts, error, and links                   |
| `GET`  | `/videos/{video_id}/events`                 | Read structured event records                                            |
| `GET`  | `/videos/{video_id}/workers`                | Read worker-level PPE profiles                                           |
| `GET`  | `/videos/{video_id}/metrics`                | Read processing and result metrics                                       |
| `GET`  | `/videos/{video_id}/detection-diagnostics`  | Read the optional bounded person-detection/tracking diagnostics artifact |
| `GET`  | `/videos/{video_id}/screenshots`            | List event screenshot metadata and URLs                                  |
| `GET`  | `/videos/{video_id}/screenshots/{filename}` | Read one screenshot                                                      |
| `GET`  | `/videos/{video_id}/annotated-video`        | Stream the annotated MP4                                                 |

## Submit a video

`POST /videos/process` expects `multipart/form-data`.

| Field                           | Required | Allowed values                                  | Notes                                                                                         |
| ------------------------------- | -------- | ----------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `file`                          | yes      | `.avi`, `.m4v`, `.mkv`, `.mov`, `.mp4`, `.webm` | Non-empty video upload; filename extension is validated                                       |
| `detector`                      | no       | `mock`, `yolo`                                  | Omitted value uses the active detector in `configs/detection.yaml`; `yolo` selects YOLO-World |
| `tracker`                       | no       | `simple_iou`, `iou`, `bytetrack`                | Omitted value uses the active tracker; `iou` is normalized to `simple_iou`                    |
| `max_frames`                    | no       | integer `1`–`1,000,000`                         | Omit to process the full readable stream                                                      |
| `person_preset`                 | no       | `fast`, `balanced`, `accuracy`                  | Omit for the configured default, currently `balanced`; `baseline` is evaluation-only          |
| `person_confidence`             | no       | number `0`–`1`                                  | Overrides the selected person preset for this run                                             |
| `person_image_size`             | no       | integer `320`–`4096`                            | Person-model inference input size in pixels                                                   |
| `enable_tiled_person_detection` | no       | boolean                                         | Omit to inherit the preset; explicit `false` disables preset tiling                           |
| `tile_size`                     | no       | integer `128`–`4096`                            | Full-frame crop size in pixels; relevant when tiling is enabled                               |
| `tile_overlap`                  | no       | number `0`–`0.9`                                | Fraction shared by adjacent tiles                                                             |
| `enable_detection_diagnostics`  | no       | boolean                                         | `true` writes the optional diagnostics artifact; default `false`                              |
| `diagnostic_frame`              | no       | integer `0`–`999,999`                           | Retain details for one zero-based frame when diagnostics are enabled                          |

The default maximum upload size is 1,024 MB and is configured by `app.max_upload_mb` in `configs/app.yaml`.

```bash
curl -sS -X POST http://127.0.0.1:8000/videos/process \
  -F 'file=@data/raw/sample.mp4' \
  -F 'detector=mock' \
  -F 'tracker=simple_iou' \
  -F 'max_frames=36' \
  -F 'person_preset=balanced' \
  -F 'enable_detection_diagnostics=true' \
  -F 'diagnostic_frame=12'
```

All person fields are optional overrides. Lower confidence, larger inputs, and tiles can increase small-person candidates and processing cost; they do not guarantee better results. The dashboard exposes the same three presets and advanced fields. Camera-specific ROI geometry remains in `configs/detection.yaml` rather than accepting unreviewed polygons through this endpoint.

A successful request returns HTTP `202 Accepted`:

```json
{
  "video_id": "video_f5d2...",
  "status": "queued",
  "links": {
    "self": "/videos/video_f5d2...",
    "events": "/videos/video_f5d2.../events",
    "workers": "/videos/video_f5d2.../workers",
    "metrics": "/videos/video_f5d2.../metrics",
    "screenshots": "/videos/video_f5d2.../screenshots",
    "annotated_video": "/videos/video_f5d2.../annotated-video",
    "detection_diagnostics": "/videos/video_f5d2.../detection-diagnostics"
  }
}
```

The server-generated `video_id` is the only identifier used for subsequent requests.

## Poll status

```bash
VIDEO_ID='video_f5d2...'
curl -sS "http://127.0.0.1:8000/videos/${VIDEO_ID}"
```

Possible states are:

- `queued`: upload and run metadata are persisted.
- `processing`: the frame pipeline is executing.
- `completed`: required result artifacts were written and result routes are available.
- `failed`: processing stopped; inspect the response's `error` and local processing state.

The summary includes original filename, chosen backends, optional frame limit, accepted `processing_options`, byte size, timestamps, terminal error, result counts, and endpoint links. On completion, `result.detection_diagnostics_available` reports whether the optional artifact exists. The dashboard polls approximately every 1.2 seconds.

## Read results

After `completed`:

```bash
curl -sS "http://127.0.0.1:8000/videos/${VIDEO_ID}/metrics"
curl -sS "http://127.0.0.1:8000/videos/${VIDEO_ID}/workers"
curl -sS "http://127.0.0.1:8000/videos/${VIDEO_ID}/events"
curl -sS "http://127.0.0.1:8000/videos/${VIDEO_ID}/screenshots"
curl -sS "http://127.0.0.1:8000/videos/${VIDEO_ID}/detection-diagnostics"
curl -o annotated_video.mp4 \
  "http://127.0.0.1:8000/videos/${VIDEO_ID}/annotated-video"
```

`events.json` is wrapped as `{"events": [...]}`. Every event includes an ID, video ID, timestamp, frame/time position, event type, severity, optional worker and PPE fields, optional screenshot path, confidence, and rule metadata.

`workers.json` is wrapped as `{"video_id": "...", "workers": [...]}`. A worker contains first/last seen frames, last person box, bounded frame/path/confidence histories, per-item PPE states, and alert history.

`metrics.json` is a plain object containing frame counts, source duration/FPS, processing/detection throughput, detector/tracker names, event totals, and severity/PPE/event-type counts. `confirmed_track_ids_total` is the cumulative number of confirmed run-local tracker IDs, while `peak_confirmed_tracks` is the maximum visible in one processed frame. Legacy `workers_detected` and `total_workers_detected` fields remain cumulative track-ID aliases; none of these fields performs unique-person identification.

When enabled, `detection_diagnostics.json` is a versioned object with:

- sampling configuration, records written, and records dropped at the cap;
- all-frame aggregate person-detection, internal-tile-boundary rejection, fusion, lifecycle, and timing values;
- the effective person configuration;
- detailed records only for the selected frame, including rejection reasons and crop-boundary or containment metadata when applicable.

The API processing surface caps detailed records at the pipeline default of 100 and accepts one selected frame. The CLI additionally supports repeated `--diagnostic-frame`, `--diagnostic-every-n`, and `--diagnostics-max-records`. A completed run without diagnostics returns `404` from the diagnostics route. Before any run completes, the route returns `409`, like the other result endpoints.

Raw, rejected, fused, and track details depend on what the selected detector can expose. In `metrics.json` for a run with diagnostics disabled, a `null` rejected-confidence count means rejection detail was not collected; it does not mean zero rejections. Diagnostics contain model outputs rather than manual ground truth and must not be interpreted as accuracy metrics.

Screenshot listings expose browser-safe URLs and event metadata; the API never accepts arbitrary filesystem paths.

Annotated MP4 artifacts use H.264/AVC (`avc1`) for HTML video compatibility. If that encoder is unavailable, processing fails visibly instead of returning a browser-incompatible black player.

## Error behavior

| HTTP status | Meaning                                                                                          |
| ----------- | ------------------------------------------------------------------------------------------------ |
| `400`       | Empty upload                                                                                     |
| `404`       | Unknown/unsafe run ID or missing artifact, including diagnostics not enabled for a completed run |
| `409`       | Results requested before the run completed, including failed runs                                |
| `413`       | Upload exceeded the configured byte limit                                                        |
| `415`       | Unsupported filename extension                                                                   |
| `422`       | Invalid form value, person/tile bound, diagnostic frame, or frame limit                          |
| `500`       | Persistence, corrupt artifact, or processing-access error                                        |

Backend failures are persisted as a `failed` run rather than converted to mock results. A valid extension does not guarantee the file is decodable; unreadable or empty video streams fail during processing.

## Operational notes

- Uploads live under `data/raw/uploads/{video_id}` and are not deleted automatically.
- Results live under `data/processed/runs/{video_id}`.
- Processing uses FastAPI's in-process background task mechanism. A service restart can interrupt work, and this is not a durable queue.
- The API has no authentication or delete endpoint. Bind it to localhost unless access controls are added.
- Use one Uvicorn worker for the current local repository and task design.
