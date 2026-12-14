"""Build 4 (SPEC goal "Build 4", D160): the app's two links to Nick's cloud, Import and Publish, both through the
Nereus dashboard service's data API (docs/source/build4_data_api_request.md).

    settings.py   the [cloud] table of config.local.toml and the staff key file
    client.py     the data API's calls; nothing else in the app talks to the dashboard
    fetch.py      Import's downloads: signed links into a local folder, every file checked
    standin.py    a local stand-in for that API, for tests and for building before the dashboard has it

Standalone: nothing here imports the rest of the app (a test checks), and nothing here opens an image.
"""
