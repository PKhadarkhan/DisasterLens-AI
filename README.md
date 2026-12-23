# DisasterLens AI

**Team CodeNova · Problem 4 · Multimodal disaster assessment**

The Streamlit dashboard combines before/after imagery and prepared reports at the same study location. It ranks locations for review and shows why the sources agree or disagree. This is a demonstration with illustrative reference labels. Never use it for operational response.

[Read the nine-point review and benchmark](Problem-4-review.html) · [Measured evaluation data](evaluation.json)

## Run on Windows

Extract the entire ZIP first. Run `start.bat` on a computer with Python 3.11 or newer and the core dependencies installed. It uses the project virtual environment when available, then falls back to the active Python installation. Open [the dashboard](http://localhost:8501) after it starts.

For a clean setup, run these commands in PowerShell from the extracted project directory.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost --server.port 8501
```

The core installation runs without external data requests. It uses colour changes and a TF-IDF logistic classifier when cached neural encoders are unavailable. Optional CLIP and MiniLM or DINOv2 and BGE require additional packages and local weights. See [local model details](docs/local-evidence.md). Scores change with model availability. The dashboard records the methods in evidence details and JSON. Model weights are excluded from the ZIP.

## Independent references for requirement 8

No compatible independent local priorities were found in the public event sources reviewed. **Historical performance is unavailable.** The measured results shipped with the project are illustrative only.

Choose **Local Analysis → Model Evaluation** and a historical case. Download the blank CSV, supply independently assigned priorities with their publication and record identifiers, and inspect the validation results. Confirm only after reviewing the original source. Download the audit JSON before leaving. No imported labels feed the model or enter its saved run. Results are separate for each spatial unit and release. At present, each eligible group can contain only one observation.

[Source evidence, CSV dictionary, explicit exclusions and limitations](docs/external-references.md)

## Two-minute demonstration

1. Start in **Local Analysis** with **Cyclone · Demo**. The app computes all seven locations. The map and list share the same ranking.
2. Choose **Madhurawada** and **Load images and reports**, or select its map marker. Compare the clear-looking road with the scripted report of a blocked exit. Inspect the image and report contributions, confidence and review warning.
3. In **Try a different report or image pair**, replace the report with “All approaches clear safe passage” and select **Compare trial**. Observe how the trial score and rank change. This trial leaves the saved run untouched.
4. Use **Compare priority rankings** to check the image-only, report-only and fused ranks. In **Model Evaluation**, inspect a missed priority or false alarm. Switch to **Port cyclone · Demo** for pairwise ranking agreement.
5. Under **Filter locations**, adjust the minimum confidence until a subset remains. **Response CSV** exports the displayed order. **Download Centre** also offers a filtered PDF. Urgent reports can remain visible outside the filtered list.
6. For a historical example select **Pakistan floods 2022** and **Satellite Intelligence**. Regional imagery is shared across locations. The summaries are prepared and there are no verified local labels.

## Data and methods

| Cases | Locations per case | Evidence and references |
|---|---:|---|
| Cyclone, flood, landslide | 7, 7, 5 | Simulated aligned diagrams, scripted reports and illustrative binary labels |
| Port cyclone, flash flood, cloud cover | 18 each | Simulated tiles, scripted reports and synthetic severity scores |
| Vijayawada floods | 5 | Simulated diagrams and reports, illustrative labels independent of the linked ISRO documents |
| Pakistan floods, Cyclone Fani, Hokkaido landslides | 4, 1, 1 | Bundled NASA Earth Observatory images and prepared summaries, no local validation labels |

The dashboard estimates visual change and urgency separately on a 0–100 scale. It divides each source’s support factor by the sum of both factors to obtain its weight. The priority score is the sum of weighted points. A gap of at least 35 points triggers review. Report scores of at least 80 stay in the urgent queue. Confidence = (100 − absolute score gap) × weaker support factor. One source carries all points at 40% support. No usable source means unassessed at 0%. Moderate starts at 35, High at 60 and Critical at 80.

Labels enter evaluation only after inference. All three methods use the same complete labelled locations. The positive class is High or Critical. Pairwise ranking agreement excludes tied scores. Simulations reuse templates and the small test set cannot establish field performance.

## Verification

```powershell
python -m scripts.evaluate_dashboard
python -m pip install pytest
python -m pytest -q tests/test_references.py tests/test_demo_flow.py tests/test_judge_flow.py tests/test_frontend.py tests/test_local.py tests/test_evidence.py tests/test_advanced.py
```

The evaluation command scores all bundled scenarios in memory. It prints model names, confusion counts, per-case metrics and pooled results. The separate FastAPI project under `app/` has its own dependency set and test suite. Its outputs are separate from the root `app.py` dashboard. Legacy design notes in `docs/` describe earlier versions.

The app saves local runs in `runs.sqlite3`. Use only non-sensitive examples. Manual reports and optional network checks are separate from the saved location rankings. Map data © OpenStreetMap contributors under ODbL. Historical image credits and source links appear in Satellite Intelligence.
