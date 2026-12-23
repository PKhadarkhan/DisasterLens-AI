# DisasterLens AI frontend

These notes describe the original preview. For the converted build install requirements.txt as described in [the current setup guide](../README.md). Local Analysis is the default.

Team CodeNova · IGNITE 2026 · Hard 04

## Local launch

Open the DisasterLens-AI folder in VS Code. With the project environment installed and port 8501 free, press F5 and select **DisasterLens AI • Local preview**. If Streamlit is already running, open [the local dashboard](http://127.0.0.1:8501). Keep the server private.

For a new Windows checkout with Python 3.11, run these commands from the project root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-frontend.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q tests/test_frontend.py
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501
```

This workspace used Python 3.11.3 and `uv pip install --python .venv\Scripts\python.exe streamlit pandas plotly folium streamlit-folium Pillow pytest` after a pip download timed out. The seven direct versions are pinned in requirements-frontend.txt.

## Demonstration

Choose Cyclone and run the assessment in Development Preview. Select Madhurawada on the map, ranking or offline table. The example shows a clear-looking road with an urgent report about trapped people. The image contributes 10.8 points and the report 36.8 points. The scripted result is Moderate at 47.6 with 23% confidence. Move minimum confidence to 90%. The filtered ranking excludes this location while Urgent reports retains it.

Reset filters. Choose Flood and inspect Simhachalam for missing evidence. Choose Landslide and inspect Bheemili for a missing report. Priority Rankings compares complete scenarios already loaded in this browser session and data mode. Reports and Export provides UTF-8 CSVs. The filtered file follows the initial score order of the table. Full, critical and conflict files ignore filters. Blank scores are unavailable. Spreadsheet formula prefixes in text are escaped.

This preview illustrates the review workflow using fixed examples. It cannot measure real damage, validate a model, or provide emergency guidance. The frontend performs no inference. Model Evaluation remains pending without comparable reference cases.

## Handoff to Person 2

Place backend/, data/, requirements-backend.txt, tests/test_backend*.py and docs/backend.md alongside app.py as specified in the shared prompt. Include the sample inputs or reproducible generation steps. Exclude secrets, caches, local databases and virtual environments.

Only frontend/integration.py imports backend.service. Supply analyze_scenario(scenario_id) returning a list of dictionaries and get_evaluation(scenario_id) returning a valid comparison or None. The IDs are cyclone, flood and landslide. See frontend/records.py for validation and fixtures/*.json for example records. Use project-relative file paths, UTC timestamps, unrounded numbers, actual booleans and null for missing evidence. Use the same labelled cases with both modalities for all methods and High or Critical as the positive class.

Backend Analysis waits for Run Assessment. Filters and navigation reuse a snapshot per scenario and mode. Failed calls clear that snapshot and offer Retry. No automatic preview fallback occurs. Combine and verify both parts under Prompt 3 before changing the default mode. No public deployment has been authorized.

## Assets and tests

The simulated scenes are original reusable diagrams. Regenerate them with `.venv\Scripts\python.exe fixtures/render_scenes.py`. They are unrelated to any real satellite observations. The local map covers the demo area at a fixed detail level. Coordinates and contextual labels are approximate. Pan or zoom to inspect labels on small screens. The selectable table remains available even if the map cannot render.

The local map illustration uses © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL, extracted on 22 December 2026. Leaflet 1.9.4 is bundled with its license in assets/leaflet/. To rebuild the illustration, save the following Overpass query result as JSON and pass its path to assets/render_map.py.

```text
[out:json][timeout:50][bbox:17.59,83.055,17.98,83.53];(way[highway~"^(trunk|primary|motorway|secondary|tertiary|trunk_link|primary_link|secondary_link)$"];way[natural~"^(coastline|water|wood)$"];way[landuse~"^(forest|industrial)$"];way[railway=rail];);out geom qt;
```

Tests cover fixture validation, missing inputs, marker matching, CSV contents, filters, navigation, urgent reports, preview labelling, missing backend, retry, broken paths and reuse of results. AppTest uses a mock service for the retry path. Integration, model performance, SQLite persistence and public deployment require separate verification.
