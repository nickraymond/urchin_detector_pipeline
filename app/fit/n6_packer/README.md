# The BM camera's packer: a copy, not ours to change

From the camera repository `bristlemouth-camera-n6`, commit `19ee94d` (2026-12-30), as the "BM camera - N6" project handed it
over that day; Nick owns both repositories. Used by `app/studio/camera.py` (D238). It needs only Python 3.

| File | SHA-256 |
|---|---|
| `firmware/bm_n6c/fwup/pack.py` | `673d6b299fc5db97f357f349e070e43561bfe7fb9873fd33fd15d7242335ea26` |
| `firmware/bm_n6c/fwup/mcuimg.py` | `8621c81381e63e05c6cb9bd78665d69ff17d0bbce742a8c1edf3a08c4fcaf4f0` |
| `bmcam/modelsettings.py` | `5ab981877f0688e288c45ed59f53f0b35dcfd64b18f35368715881736cd170d5` |

`pack.py` finds the other two by the folders, so keep them. `sample_settings.json` is that project's sample;
`tests/test_deploy_camera.py` packs it and compares the hashes of the files above and of the packages.

A new version: take all three files again, put the new hashes here and in the test, and set `LIMIT_BYTES` in
`app/studio/camera.py` to its `MODEL_SLOT`. One is coming for larger models (12,582,912 bytes, up to 80 parts).
