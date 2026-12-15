# Build 4 — Data API request for the dashboard project

*Source for SPEC §Goal "Build 4". Written 2026-12-13 by the ML project for the Nereus dashboard project
(a separate repo); the same text was handed over as the doc "Data API request for the dashboard project".
The dashboard project answered on 2026-12-14 with the doc "ML_worker_local: media upload and conversion on the
Mac": calls 1 to 6 and the five conversion calls 7 to 11 are live on its staging; the upload page is not built yet
and nothing has run against real R2 storage. This file follows that answer.*

The ML app runs only on Nick's laptop. It needs six staff-only calls on the Nereus dashboard service to
read a customer's media and to publish results to R2, a media upload tool in the dashboard, and five calls through
which the laptop converts an uploaded video into the web copy the player and the laptop both use. The dashboard project's "Nereus ML job API contract
v1" stays as written, for the later move to a remote GPU; these calls are added beside it, and the laptop
app is the caller.

## The calls

Base path: `/api/v1/ml/local` (Nick, 2026-12-13). `/api/v1/ml` itself stays free for the later remote version. Each call needs the `ml_worker_local` staff API key sent as
`Authorization: Bearer`. Reads need the `data:read` scope, writes need `ml:write`.

| # | Method and path | Request | Answer |
|---|---|---|---|
| 1 | `GET /orgs` | `limit`, `cursor` | Page of `{org_id, name}` |
| 2 | `GET /orgs/{org_id}/cameras` | `limit`, `cursor` | Page of `{camera_id, name, owned_from, owned_to, lat, lon}` |
| 3 | `GET /orgs/{org_id}/media` | Optional `camera_id`, `from`, `to`, `kind` (`image`, `video`); `limit`, `cursor` | Page of ready media items, each `{media_id, source, camera_id, kind, content_type, bytes, sha256, captured_at, lat, lon, width, height, url, url_expires_at}`, and for a video also `fps`, `frame_count`, `duration_s` and `original_url`. `url` is a signed GET valid 1 hour; for a video it is the web copy. Camera items are capped to the ownership window |
| 4 | `GET /orgs/{org_id}/media/{media_id}` | | The same item with fresh signed links |
| 5 | `POST /orgs/{org_id}/result-sets` | Header `Idempotency-Key`; body = the manifest below plus `files`, a list of `{name, bytes, sha256, content_type}` | 201: `result_set_id`, state `uploading`, one signed PUT link per file, valid 1 hour |
| 6 | `POST /orgs/{org_id}/result-sets/{result_set_id}/complete` | | The dashboard checks each object's size with a HEAD and marks the set `ready`. A ready set never changes |
| 12 | `GET /orgs/{org_id}/result-sets/{result_set_id}` | | The set as call 6 answers it, plus `files[].download_url` (signed GET, 1 hour) once it is ready. Needs `data:read`. The laptop reads each set back after it publishes (dashboard lead, 2026-12-15; D181) |
| 13 | `DELETE /orgs/{org_id}/result-sets/{result_set_id}` | | 204: the set, its files and its idempotency key are removed, in any state. 404 for an unknown id. Needs `ml:write` |

Media reaches an account from a camera or through the upload tool below. The laptop uploads one kind of media
only: the web copy of a video that a person uploaded first (calls 7 to 11).

Media item fields differ by source (dashboard project, 2026-12-14):

| Field | Camera media | Uploaded media |
|---|---|---|
| `media_id` | The row number as text, such as `43291` | `med_` and 22 characters |
| `source`, `camera_id` | `camera`, the camera | `upload`, null |
| `sha256` | null (not stored today): the laptop checks size and first bytes only | Stills: as given at upload. Video: the web copy's, as the laptop reported it |
| `lat`, `lon` | null (not stored per item); the camera's position from call 2 stands in | As given at upload, or the site position |
| `width`, `height` | Stills: from the file. Video: null | Stills: from the file. Video: as the laptop measured |
| `fps`, `frame_count`, `duration_s` | null today; the laptop measures them itself before it publishes on a camera video | As the laptop measured |
| `url` | Signed GET, 1 hour. Video: the camera's original file, a raw H.264 stream (`video/h264`); the small browser copy is `playback_url` | Signed GET, 1 hour. Video: the web copy |
| `original_url` | Absent | Video only |

## Conversion calls (dashboard project, 2026-12-14; Nick chose the Mac as the place for conversion)

The dashboard's staging server cannot convert 4K video, so the laptop does it. An uploaded video waits in state
`awaiting_conversion` until the app next runs; nothing is lost while the Mac is off.

| # | Method and path | Request | Answer |
|---|---|---|---|
| 7 | `GET /conversions` | `limit`, `cursor` | Page of videos waiting or with an expired claim, oldest first: `{media_id, org_id, content_type, bytes, sha256, uploaded_at, original_url, url_expires_at}` |
| 8 | `POST /conversions/{media_id}/claim` | Optional `lease_id` to renew | `lease_id`, `lease_expires_at` (30 minutes ahead), a fresh `original_url`. 409 when another live claim holds it |
| 9 | `POST /conversions/{media_id}/web-copy` | `lease_id`, `bytes`, `sha256` of the finished web copy | `part_bytes` and one signed PUT link per part, valid 1 hour |
| 10 | `POST /conversions/{media_id}/complete` | `lease_id`, `parts` as `[{part_number, etag}]`, `width`, `height`, `fps`, `frame_count`, `duration_s`, `converter` | The media item, now `ready`. 409 when a part is missing or the stored size differs |
| 11 | `POST /conversions/{media_id}/fail` | `lease_id`, `code`, `message` | State `conversion_failed`; a staff retry puts it back |

- Call 7 needs `data:read`, the rest `ml:write`. Calls 8 to 11 are safe to repeat with the same `lease_id`.
- A claim is renewed by calling 8 with its `lease_id`. A stale `lease_id` answers 409. The sixth claim of a video
  that never finished marks it `conversion_failed` (`too_many_attempts`).
- A new claim drops the web-copy upload of an earlier one: call 9 again after every new claim.
- Parts are 64 MiB except the last; the `ETag` response header of each PUT goes into call 10.
- `original_url` supports range requests, so a 20 GB download can resume.
- **Assumed, to be confirmed by the dashboard project:** call 9's links come as `parts: [{part_number, url}]`.
  The laptop's stand-in answers that shape.

Web copy settings (the dashboard project's table; the first three rows were this project's asks): the original's
frame rate made constant; the original's resolution up to 3840 x 2160; x264 CRF 18 or better, software encoder
only; `yuv420p` 8-bit; MP4 with `+faststart`; at least one keyframe a second; AAC audio if the original has sound.
The frame count is measured on the web copy after conversion and is the reference for result sets.

This project's answers to the dashboard project's open points (Lead calls, D168):

- **Audio:** keep it as AAC. Detection ignores it and a reviewer may want it.
- **Ten-bit and HDR originals:** detection runs on the 8-bit web copy, like every other video, so a result set's
  frames and pixels are the ones the player shows. The original stays available for a later model.
- **Polling:** the app asks call 7 once a minute while it is open, and at once when Import is opened.
- **A second, smaller player copy:** Nick's decision. If he wants one, it must keep the web copy's frame rate and
  frame count.

## Media upload tool (Nick, 2026-12-13)

A simple page in the dashboard where a signed-in user uploads stills and video to their own account. Each upload
becomes a media item beside the account's camera media, and the laptop then sees it through calls 3 and 4.

- The user gives the file and, where the file does not hold them, capture time and GPS position (a site position
  may stand in for GPS).
- Stills (JPEG, PNG) are stored as uploaded.
- Video is converted once, by the laptop (calls 7 to 11), into a web copy every browser plays: H.264 in an MP4,
  constant frame rate. The item is listed as ready only when the web copy exists.
- The web copy is what the laptop works on, so frame N of a result set is frame N in the dashboard's player.
- For a video, every field of the media item describes the web copy: `content_type` is `video/mp4`, and `url`,
  `bytes`, `sha256`, `width`, `height`, `fps`, `frame_count` and `duration_s` are the H.264 MP4's. The original
  has its own field, `original_url`, and nothing else. The laptop names the file it saves from `content_type`,
  never from the uploaded file's name or extension.
- The original file is also kept in R2 and offered as `original_url` (Nick's decision, 2026-12-13): a conversion
  cannot be undone, and a later model can be run on the untouched pixels. One extra copy per video, not per model.
- Uploads up to 20 GB, in parts. Staff only until login is built. Stored as
  `orgs/{org_id}/media/{media_id}/original.{ext}` and `.../web.mp4` in the `nereus-ml` bucket.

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

## Answered by the dashboard lead (2026-12-14)

- Call 9's answer is `part_bytes`, `parts: [{part_number, url}]` and `parts_expire_at`; call 10 takes
  `parts: [{part_number, etag}]`.
- A refused or expired signed link is R2's own 403; one fresh link per 4xx is right.
- A camera video's `url` is the camera's original file (raw H.264, `video/h264`); the small browser MP4 is
  `playback_url`. The laptop imports camera video from `url` (D176).
- Call 5's upload links are signed with the `content_type` sent in call 5, which must be lowercase; the laptop
  sends exactly that `Content-Type` header.

## Answered by the dashboard lead (2026-12-15)

- Nothing draws result sets yet; no page reads them. Keep standard COCO: `images[]` with `width`, `height` and
  `media_id`, `bbox` as `[x, y, w, h]` in those pixels, polygons or RLE, stable category ids.
- Camera video rows will carry the camera's stated `fps`; `frame_count` and `duration_s` stay null. The
  `playback_url` copy is one re-encode at the same rate and is not checked: `frame_index` against `url` is the truth.
- `original_filename` comes on upload rows (calls 3, 4, 7). `sha256` stays empty for camera rows and uploaded
  stills: the laptop hashes what it downloads. The upload page refuses HEIC; HEIC comes from cameras only, and the
  viewer will draw on the upright image.
- A result set's `produced_by` is the fixed label "Nereus labeling machine" (D180), not a person or machine name.

## Open points for the dashboard project

None from the laptop's side as of 2026-12-15. The points below were answered that day and are kept for the record.

- Camera video frame rate: a raw H.264 stream carries no dependable frame rate. Please list `fps` and
  `frame_count` on camera video rows if the dashboard knows them. Until then the laptop numbers frames from 0 in
  stream order and sends `frame_index` without `time_s` for camera video.
- Does the `playback_url` copy of a camera video keep every frame of the original, in the same order? The
  laptop's `frame_index` counts the original's frames; the player draws on the copy.
- Upload rows: please add `original_filename` (the name the person's file had) to media rows and to call 7's
  rows. The laptop names files by media id and would only show the name to the person.
- SHA-256: staging lists an empty `sha256` on every row (2026-12-15). The laptop then checks size and first
  bytes only and marks the file not verified (D178). Please fill it where the dashboard can, at least for uploads.
- Content type: some uploads are listed as `application/octet-stream`; the laptop types those by their first
  bytes. HEIC photos are converted to JPEG on the laptop, keeping their media id. Does the dashboard draw result
  sets on a HEIC photo at the photo's upright pixel size? The laptop's boxes are in the upright JPEG's pixels.
