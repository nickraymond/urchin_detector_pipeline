"""Optimize (D221): a trained model is tried with many camera settings on the dataset's Validate stills, and the best
one for detecting live and the best one for detecting after a recording are shown with every other run.

    settings.py     which settings are tried, how fast the N6 runs each, how the runs are ranked
    look.py         one look at a still with one setting, and what it found and got wrong
    predict.py      the model's 8-bit file on the laptop (int8_child.py runs it in the conversion environment)
    runs.py         a run's files, its results and what the page shows
    worker.py       the `optimize` job
"""
