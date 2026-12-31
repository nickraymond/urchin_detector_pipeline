# The BM camera's packer: a copy, not ours to change

From the camera repository `bristlemouth-camera-n6`, commit `1e683d9` (2026-12-30), as the "BM camera - N6" project handed it
over that day; Nick owns both repositories. Used by `app/studio/camera.py` (D238, D241). It needs only Python 3.

| File | SHA-256 |
|---|---|
| `firmware/bm_n6c/fwup/pack.py` | `e5dbe5154b65216e901a701bb8aad86a0bca0a332f7ed0ece3d2d435bc95b0f1` |
| `firmware/bm_n6c/fwup/mcuimg.py` | `8621c81381e63e05c6cb9bd78665d69ff17d0bbce742a8c1edf3a08c4fcaf4f0` |
| `bmcam/modelsettings.py` | `c4871b3213987f9de63ad3af1b9a57749ac1039696b9c9350c065bc4b92c93bd` |
| `bmcam/sjson.py` | `aaeafcaf670f5bc87a35ca5327364782100eba7284f7fbe917a47b45501e401d` |
| `bmcam/floats.py` | `23424c2af8152fd27825fd5c025020a36ede77aa47f4d2b6e3c698051614cd90` |

`pack.py` finds the others by the folders, so keep them. `sample_settings.json` is that project's sample;
`tests/test_deploy_camera.py` packs it and compares the hashes of the files above and of the packages.

A new version: take all five files again and put the new hashes here and in the test.

This version makes packages up to 12,582,912 bytes and 80 parts, and the dashboard takes as much since 2026-12-31 (D249):
`LIMIT_BYTES` and `PARTS_MAX` in `app/studio/camera.py`. A package over 1,327,104 bytes needs Pi module software 1.0.9 and
camera firmware a110000a, or newer.
