"""Suggest clips, the screen (sprint SC, DESIGN D100, D101): screen whole videos for the project's
classes with OWLv2 and keep an index under <project>/screen/, so Pick clips can suggest clips.

    keyframes.py  decode only a video's keyframes, shrunk to 960 px (ffmpeg -skip_frame nokey)
    index.py      what the screen saves per still, the settings key, progress and the summary
    owl.py        OWLv2 whole frame: scores per prompt and the top-32 patch features
    job.py        the "screen" job kind on app/jobctl (params, job file, progress)
    worker.py     the job's worker process
"""
