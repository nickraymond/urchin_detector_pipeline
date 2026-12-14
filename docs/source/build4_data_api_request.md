# Build 4 — Data API request for the dashboard project

*Source for SPEC §Goal "Build 4". Written 2026-12-13 by the ML project for the Nereus dashboard project
(a separate repo); the same text was handed over as the doc "Data API request for the dashboard project".
It is a request, not yet an agreed contract: the dashboard project may change paths and names, and this
file is then updated to match.*

The ML app runs only on Nick's laptop. It needs seven staff-only calls on the Nereus dashboard service to
read a customer's media and to publish results to R2. The dashboard project's "Nereus ML job API contract
v1" stays as written, for the later move to a remote GPU; these calls are added beside it, and the laptop
app is the caller.

## The calls

Base path: `/api/v1/ml/local` (Nick, 2026-12-13). `/api/v1/ml` itself stays free for the later remote version. Each call needs a staff API key sent as
`Authorization: Bearer`. Reads need the `data:read` scope, writes need `ml:write`.

| # | Method and path | Request | Answer |
|---|---|---|---|
| 1 | `GET /orgs` | `limit`, `cursor` | Page of `{org_id, name}` |
| 2 | `GET /orgs/{org_id}/cameras` | `limit`, `cursor` | Page of `{camera_id, name, owned_from, owned_to, lat, lon}` |
| 3 | `GET /orgs/{org_id}/media` | Optional `camera_id`, `from`, `to`, `kind` (`image`, `video`); `limit`, `cursor` | Page of `{media_id, camera_id, kind, content_type, bytes, sha256, captured_at, lat, lon, url, url_expires_at}`. `url` is a signed GET valid 1 hour. Camera items are capped to the ownership window |
| 4 | `GET /orgs/{org_id}/media/{media_id}` | | The same item with a fresh signed link |
| 5 | `POST /orgs/{org_id}/result-sets` | Header `Idempotency-Key`; body = the manifest below plus `files`, a list of `{name, bytes, sha256, content_type}` | 201: `result_set_id`, state `uploading`, one signed PUT link per file, valid 1 hour |
| 6 | `POST /orgs/{org_id}/result-sets/{result_set_id}/complete` | | The dashboard checks each object's size with a HEAD and marks the set `ready`. A ready set never changes |
| 7 | `POST /orgs/{org_id}/media` | `kind`, `filename`, `bytes`, `sha256`, `content_type`, `captured_at`, `lat`, `lon` | A new media item and multipart upload links, in the shape of contract v1's upload calls (parts, then complete) |

## Result sets

A result set is one run's output over a set of media: auto-labels, a trained model's detections, or
on-camera inferences. Many sets can cover the same images, so the dashboard can let a user pick the source
and then the model version. Files are stored under `orgs/{org_id}/results/{result_set_id}/{name}` in the
`nereus-ml` bucket.

| Manifest field | Type | Values |
|---|---|---|
| `source` | string | `auto_label` (OWL and SAM), `model` (a model we trained, run on the laptop or a server), `edge` (inference made on a camera) |
| `generator` | object | Auto-labels: OWL and SAM model names and the rules version. Model: its id, its architecture, whether it is the quantized build. Edge: the same, plus device type, device id and firmware |
| `model_version` | string | The model's id and training date; empty for auto-labels |
| `classes` | list | `{id, name}` for every class in the run |
| `produced_at` | time | When the run finished, UTC |
| `produced_by` | string | The person and machine that ran it |
| `review` | string | `none`, `spot_checked` or `full` |
| `media_ids` | list | The media items the set covers |

The main file is `annotations.coco.json`, standard COCO with four additions:

- each entry in `images` carries `media_id`; for a video there is one entry per frame, with `frame_index`
  and `time_s`;
- each annotation carries `score`, from 0 to 1;
- each annotation in a video carries `track_id`;
- the `info` block repeats the manifest.

Boxes are `[x, y, width, height]` in pixels of the original image. Masks are COCO polygons or RLE.

## Rules

- Ids, times, pagination and the error shape follow contract v1. An unknown `org_id`, `media_id` or
  `result_set_id` answers 404.
- File names match `[A-Za-z0-9._-]{1,128}`. Storage keys are built from ids, never from user text.
- The laptop holds no R2 keys; every download and upload uses a signed link from these calls.
- The dashboard has no class controls for now; it reads class names from the manifest.

## Open points for the dashboard project

- Whether a staff API key with these scopes already exists.
- Whether `sha256` and `captured_at` are known for camera media (if `sha256` is not stored it may be null
  and the laptop checks size only).
- Whether 4K HEVC source video plays in the dashboard's player, or a web-playable copy is needed.
