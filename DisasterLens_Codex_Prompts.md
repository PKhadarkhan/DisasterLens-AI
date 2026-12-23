# DisasterLens AI | Codex prompts for Team CodeNova

IGNITE 2026 · Hard problem 04 · Multimodal Disaster Intelligence and Geospatial Damage Assessment Engine

## How to use this file

Place this file in the project folder on both laptops. Open the folder in Codex. Each person can start independently. Paste the command under the relevant heading. To run a section without this file, copy the shared instructions, the data contract and that section into Codex together.

| When | Who | Task |
| --- | --- | --- |
| Start now | Person 1 | Prompt 1 builds a working Streamlit preview |
| At the same time | Person 2 | Prompt 2 builds the analysis engine and SQLite storage |
| When both parts are in one folder | Person 1 | Prompt 3 connects the app and verifies the full workflow |
| Before judging | Both | Prompt 4 rehearses the demo and checks the submission |

For one developer working alone, run 1, 2, 3 and 4 in order in the same folder. The preview can run without the backend. The integrated demo must run real analysis.

## Shared instructions for Codex

Work directly in the open project. Inspect existing files, Git status, Python and local instructions first. Reuse existing work and keep unrelated changes intact. Use the open folder as the project root. Avoid creating nested copies. Use Windows PowerShell and a local .venv. Prefer a compatible installed Python 3.11. Use .\.venv\Scripts\python.exe directly if activation is restricted. Keep system settings unchanged.

Write full working files, install dependencies locally, run commands, test the work, inspect errors, fix them and repeat the checks. Execute the requested section through completion. Ask only for information or access that genuinely blocks progress. Keep the demo private. Do not push, deploy, publish or change repository visibility without explicit permission. Never commit secrets, local environments, databases or model caches. Keep each person's work in their own files. Avoid resetting or overwriting anyone's Git changes.

Use only authorized data. Label simulations, reference labels, predictions and missing inputs separately. Keep this a research prototype for a hackathon. Do not imply official emergency guidance or operational reliability. Use no paid services or secret keys. At the end, give the files changed, commands run, actual test outcomes, blockers, and a short explanation the team can give judges. State which checks you could not run.

## Shared data contract

Person 1 calls the following functions only from frontend/integration.py. Person 2 implements them in backend/service.py. No separate API server is needed.

```python
from backend.service import analyze_scenario, get_evaluation

rows = analyze_scenario(scenario_id)  # list of dictionaries
metrics = get_evaluation(scenario_id)  # dictionary or None
```

Use the exact scenario IDs cyclone, flood and landslide. Use at least three locations per scenario from Bheemili, Rushikonda, Madhurawada, MVP Colony, Gajuwaka, Dwaraka Nagar and Simhachalam. Label approximate demonstration coordinates. Each row represents one location in one scenario. Include these fields.

| Fields | Values |
| --- | --- |
| scenario_id, location, latitude, longitude | Stable ID, name, latitude and longitude in decimal degrees |
| image_path, before_image_path, report | Project-relative image paths and report text. Use null when missing |
| image_source, report_source, data_kind | Provenance and one of simulated, public or mixed |
| image_score, text_score, image_contribution, text_contribution | Numbers from 0 to 100 or null for unavailable evidence |
| priority_score, priority | Score from 0 to 100 or null. Use Critical, High, Moderate, Low or Unassessed |
| confidence, conflict, review_required | Confidence heuristic from 0 to 100 and two booleans |
| explanation, assessment_timestamp | Plain-language reasoning and UTC timestamp |

Use unrounded scores for calculations. Display each contribution in points. With both inputs present, use 0.6 times image severity plus 0.4 times text severity as a starting heuristic. Categories start at 80 for Critical, 60 for High and 35 for Moderate. A score below 35 is Low. Flag an absolute difference of at least 35 points for review. For one input, use its score alone, lower confidence and require review. With neither input, return Unassessed, null scores and zero confidence. Never treat missing evidence as proof of safety. Keep urgent reports visible in a separate review list even if filtered out of the main table. Mark a text score of 80 or above for review. These are demo assumptions. Explain them in the app.

get_evaluation returns None without defensible labelled comparisons. Otherwise return n, reference_type, positive_class, image_only, text_only and fused. Each method includes precision, recall and f1 from 0 to 1, with null for undefined metrics. Use the same labelled cases with both modalities for all three methods. Define High or Critical as the positive class. Keep reference labels out of inference.

## Prompt 1 | Person 1 | Frontend

```text
Read DisasterLens_Codex_Prompts.md. Apply the shared instructions and data contract. Execute Prompt 1 only. Build, run, test and fix the frontend now.
```

Own app.py, frontend/, assets/, fixtures/, .streamlit/config.toml, requirements-frontend.txt, tests/test_frontend*.py, docs/frontend.md and the initial .gitignore. Leave backend/, data/ and backend tests untouched.

1. Install Streamlit, pandas, Plotly, Folium, streamlit-folium, Pillow and pytest. Record tested dependency versions. Start with one working route from scenario selection to map to detail to CSV. Then complete the remaining views.
2. Build a responsive dark navy dashboard with teal accents, readable labels and a compact sidebar. Show DisasterLens AI, Team CodeNova, a research prototype notice and the current data mode. Make the map the main visual. Show key counts and a ranked list beside or below it.
3. Add Command Centre, Disaster Map, Evidence Analysis, Priority Rankings, Conflict Detection, Model Evaluation, Reports and Export, and About. Provide scenario and location selection, Run Assessment, Reset Filters, minimum confidence and priority filters. Preserve state across pages. Keep results tied to their scenario and mode. Avoid repeating analysis on ordinary UI changes.
4. Create an explicit Development Preview with clearly labelled simulated fixtures for all three scenarios. Include conflicting evidence, missing evidence and one high-severity report at low confidence. Validate the shared record format. Keep backend imports lazy. If analysis fails, explain the error and provide Retry. Never substitute preview rows automatically.
5. Center the map on Visakhapatnam, with clickable markers, priority colors, text labels and a legend. Marker selection must open the matching location's evidence. Always provide a selectable table for offline use. Show before and after imagery when available, the report, sources, both scores, weighted contributions, final priority, confidence and reason for review. Show missing evidence plainly.
6. Calculate counts, charts and ranking from the returned records. Keep the main map, table and CSV aligned with active filters. Support comparison of completed scenarios. Export full, filtered, critical and conflict CSVs with scenario, source, review flag and timestamp. Display Evaluation pending until valid metrics arrive. Do not implement scoring in the frontend.
7. Use pytest and Streamlit AppTest where supported. Test navigation, filtering, missing backend, invalid coordinates, empty results, broken paths, conflicts, preview labels and CSV contents. Start Streamlit on 127.0.0.1 port 8501 if free. Check the app in a browser if available. Return the actual local address and the handoff details for Person 2.

## Prompt 2 | Person 2 | Analysis and database

```text
Read DisasterLens_Codex_Prompts.md. Apply the shared instructions and data contract. Execute Prompt 2 only. Build the backend and database now. Run and verify it independently of Streamlit.
```

Own backend/, data/, requirements-backend.txt, tests/test_backend*.py and docs/backend.md. Keep frontend files untouched. Use Python, Pillow, NumPy, scikit-learn, built-in sqlite3 and pytest. Record tested versions.

1. Implement the two shared service functions. Keep data loading, image analysis, text analysis, fusion, evaluation and persistence in separate modules. Return ordinary Python values. Resolve paths safely relative to the project.
2. Provide small, reproducible inputs for the three scenarios. Prefer suitable licensed, aligned before/after aerial image pairs when available. Record their real source and geography. If unavailable, generate clearly labelled synthetic overhead scenes with visible changes such as covered roads or damaged roofs using a fixed seed. Include prepared reports. Never describe simulated scenes as satellite observations of Visakhapatnam.
3. Compute image scores from actual pixels. For aligned pairs, measure changed area from image differences with a documented noise threshold and normalization. Explain that change is a damage proxy. Do not score by file name, location, reference label or scenario ID. Reject unusable pairs with a reason.
4. Implement a small local text model using TF-IDF and logistic regression on separate labelled training reports. Include mild, severe and negated descriptions. Keep evaluation reports and close duplicates out of training. Document the severity mapping, training source and limitations. Never invent a prediction when the model is unavailable.
5. Apply the shared fusion and missing-data rules. Define and explain a reproducible confidence heuristic based on evidence availability and agreement. Include a case where a road looks unchanged but a report describes people trapped or access blocked. Show both contributions and preserve the warning even if the combined priority drops. Never hardcode that case's output.
6. Store scenarios, locations, evidence metadata, analysis runs and assessment rows in SQLite with parameterized queries. Make setup and seeding repeatable. Retain run history and avoid duplicate rows within a run. Provide a local smoke-test command that runs all scenarios, prints the top results and verifies persisted rows.
7. Prepare a small evaluation set with reference priorities assigned independently of model outputs. Label synthetic references explicitly. Compare image-only, text-only and fused results using the shared evaluation format. Explain sample size and limitations. If labels are missing, return None and document what is missing. Never derive reference labels from the scoring formula.
8. Test identical versus changed images, mild versus urgent reports, a disagreement, absent inputs, score boundaries, empty data, repeat initialization, database persistence and evaluation on a hand-checked example. Change the report while holding the image fixed, then change the image while holding the report fixed. Verify that the corresponding scores and contributions respond. Return the exact files needed by Person 1, excluding .venv, caches, secrets and the generated database.

## Prompt 3 | Person 1 | Integration and verification

```text
Read DisasterLens_Codex_Prompts.md. Apply the shared instructions and data contract. Execute Prompt 3. Both parts should now be in this project. Connect them, run the full app, test it and fix integration errors.
```

1. Inspect both implementations and reconcile field names, units, missing values and dependency versions. Preserve existing work. If one part is absent, report exactly what is missing and complete every check possible. Never present a preview as integrated.
2. Create a root requirements.txt covering both sets of dependencies. Install it in one environment and run the backend setup. Verify that a fresh checkout can generate or locate every sample input. Make Backend Analysis the default when integrated. Keep Development Preview separate and clearly labelled.
3. Run all tests and launch Streamlit locally. Exercise cyclone, flood and landslide. Select a map marker, compare its image and report, inspect the confidence and contributions, locate a disagreement, change filters and export CSV. Parse the download and compare its rows and order with the displayed ranking. Confirm changing filters does not create extra database runs.
4. Test failed backend imports, invalid input, offline map use and missing evidence. Check that an urgent report stays in the review list at a high confidence threshold. Verify a new input changes analysis and that switching scenarios clears stale evidence. Use a browser when available and mark any unverified interactions.
5. Fix failures and rerun the relevant tests. Save docs/testing_report.md with actual commands, outcomes, remaining limitations and the local URL. Explain how one real computed row moves from input through scoring to the map and CSV.

## Prompt 4 | Both teammates | Judge rehearsal

```text
Read DisasterLens_Codex_Prompts.md. Apply the shared instructions and data contract. Execute Prompt 4. Check the working project against the Hard 04 brief, fix gaps and prepare our private judging rehearsal.
```

1. Audit the nine requirements. Check manageable authorized inputs, real fusion, geospatial prioritization, visible evidence and uncertainty, selectable areas and ranking comparison, per-source contributions, disagreement handling, reference evaluation, and confidence filtering with export. Mark each as passed, failed or unverified with evidence.
2. Write a concise README with Windows setup and run commands, sample data, architecture diagram, model and data sources, licenses, AI assistance, assumptions, limitations, offline behavior and test instructions. Explain the text model, pixel change score, weighting and confidence in simple English.
3. Write docs/demo.md with a two-minute walkthrough split between the teammates. Use a tested case with actual values. Person 1 selects the area, shows the map and opens evidence. Person 2 explains contributions, disagreement and evaluation. Person 1 filters and exports the response list. Include five likely judge questions with honest short answers.
4. Check Git status and prepare a submission checklist for the GitHub link, working public URL, setup instructions, architecture, sample inputs and approach. The Hard tier requires a public demo for judging. Keep it pending until the team explicitly authorizes deployment. Do not invent links, test passes or metrics.
