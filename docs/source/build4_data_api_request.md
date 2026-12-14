# Build 4 — Data API request for the dashboard project

*Source for SPEC §Goal "Build 4". Written 2026-12-13 by the ML project for the Nereus dashboard project
(a separate repo); the same text was handed over as the doc "Data API request for the dashboard project".
It is a request, not yet an agreed contract: the dashboard project may change paths and names, and this
file is then updated to match.*

The ML app runs only on Nick's laptop. It needs six staff-only calls on the Nereus dashboard service to
read a customer's media and to publish results to R2, and a media upload tool in the dashboard that prepares
video for both the web player and the laptop. The dashboard project's "Nereus ML job API contract
v1" stays as written, for the later move to a remote GPU; these calls are added beside it, and the laptop
app is the caller.

## The calls

Base path: `/api/v1/ml/local` (Nick, 2026-12-13). `/api/v1/ml` itself stays free for the later remote version. Each call needs a staff API key sent as
`Authorization: Bearer`. Reads need the `data:read` scope, writes need `ml:write`.

| # | Method and path | Request | Answer |
|---|---|---|---|
| 1 | `GET /orgs` | `limit`, `cursor` | Page of `{org_id, name}` |
| 2 | `GET /orgs/{org_id}/cameras` | `limit`, `cursor` | Page of `{camera_id, name, owned_from, owned_to, lat, lon}` |
| 3 | `GET /orgs/{org_id}/media` | Optional `camera_id`, `from`, `to`, `kind` (`image`, `video`); `limit`, `cursor` | Page of ready media items, each `{media_id, camera_id, kind, content_type, bytes, sha256, captured_at, lat, lon, width, height, url, url_expires_at}`, and for a video also `fps`, `frame_count`, `duration_s` and `original_url`. `url` is a signed GET valid 1 hour; for a video it is the web copy. Camera items are capped to the ownership window |
| 4 | `GET /orgs/{org_id}/media/{media_id}` | | The same item with fresh signed links |
| 5 | `POST /orgs/{org_id}/result-sets` | Header `Idempotency-Key`; body = the manifest below plus `files`, a list of `{name, bytes, sha256, content_type}` | 201: `result_set_id`, state `uploading`, one signed PUT link per file, valid 1 hour |
| 6 | `POST /orgs/{org_id}/result-sets/{result_set_id}/complete` | | The dashboard checks each object's size with a HEAD and marks the set `ready`. A ready set never changes |

The laptop uploads no media. Media reaches an account from a camera or through the upload tool below.

## Media upload tool (Nick, 2026-12-13)

A simple page in the dashboard where a signed-in user uploads stills and video to their own account. Each upload
becomes a media item beside the account's camera media, and the laptop then sees it through calls 3 and 4.

- The user gives the file and, where the file does not hold them, capture time and GPS position (a site position
  may stand in for GPS).
- Stills (JPEG, PNG) are stored as uploaded.
- Video is converted once on the server into a web copy every browser plays: H.264 in an MP4, constant frame rate.
  The item is listed as ready only when the web copy exists.
- The web copy is what the laptop works on, so frame N of a result set is frame N in the dashboard's player.
- For a video, every field of the media item describes the web copy: `content_type` is `video/mp4`, and `url`,
  `bytes`, `sha256`, `width`, `height`, `fps`, `frame_count` and `duration_s` are the H.264 MP4's. The original
  has its own field, `original_url`, and nothing else. The laptop names the file it saves from `content_type`,
  never from the uploaded file's name or extension.
- The original file is also kept in R2 and offered as `original_url` (Nick's decision, 2026-12-13): a conversion
  cannot be undone, and a later model can be run on the untouched pixels. One extra copy per video, not per model.
- Uploads up to 20 GB, in parts, as in contract v1's upload calls.

Conversion settings the ML project asks for, because they decide how well small animals can be detected:

| Setting | Asked for | Why |
|---|---|---|
| Frame rate and frame count | Same as the original, constant frame rate | Keeps result-set frames in step with the player |
| Resolution | The original's, up to 3840 x 2160 | Small urchins cover few pixels; halving the picture removes them |
| Quality | Visually lossless (x264 CRF 18 or better) | Compression smears the fine texture OWL and SAM rely on |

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
- API calls answer directly, never with a redirect: the laptop refuses a redirect on a call that carries the
  staff key. A signed link may redirect, to https only.
- The dashboard has no class controls for now; it reads class names from the manifest.

## Open points for the dashboard project

- Whether a staff API key with these scopes already exists.
- Whether `sha256` and `captured_at` are known for camera media (if `sha256` is not stored it may be null
  and the laptop checks size only).
- What the conversion service can do: resolution and quality limits, and how long a 3-minute 4K clip takes.
