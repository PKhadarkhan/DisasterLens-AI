> Archived project notes. See the [current guide](../README.md) and [Problem 4 review](../Problem-4-review.html) for the tested Streamlit application.

# DisasterLens AI core requirements check

Historical preview check. See [the current integrated audit](integration_audit.md) for the converted application.

Team CodeNova · IGNITE 2026 · Hard 04 · 22 December 2026

The four planned stages cover the nine requirements on page 6 of the official Hard problem statements. This review distinguishes a demonstrated interface from the full system required by the participant guidelines on page 13. It covers the local project only. Work on another laptop is unverified.

| # | Requirement | Local status | Evidence and remaining work |
|---|---|---|---|
| 1 | Manageable, authorized inputs | Present | 19 simulated records across three scenarios, scripted reports, original diagrams and an attributed OpenStreetMap basemap. |
| 2 | Meaningful multimodal analysis | Missing | frontend/integration.py reads fixed JSON in preview mode. Person 2 must process image pixels and report text, then combine scores. Verify by changing each input independently. |
| 3 | Map and prioritized locations | Partial | The map and ranking use the same records. Demonstrate prioritization computed from inputs after integration. |
| 4 | Evidence, uncertainty and provenance | Partial | The preview identifies simulations, sources, missing inputs and confidence. Verify confidence on computed results and distinguish any reference labels. |
| 5 | Selection, inspection and comparison | Partial | Area and scenario selection, evidence and scenario comparison work. Measured evaluation is pending. |
| 6 | Fusion explanation and contributions | Partial | About describes the 60/40 heuristic. Evidence shows points. The example values are scripted. Verify actual service contributions and single-source behavior. |
| 7 | Disagreement and review | Partial | Each scenario includes a conflict. The urgent queue survives filters. Demonstrate that changes to input actually trigger or clear a conflict. |
| 8 | Comparison against references | Missing | No labelled comparison results. Use independent labels and report precision, recall and F1 on the same cases for image only, text only and fusion. Report sample size, label source and undefined metrics. |
| 9 | Confidence filters and response export | Present in preview | Four export options. CSV content and order tested in Python. Browser file saving and exports of backend results remain unverified. |

## Verification

- The local Streamlit health check returned ok. Running `python -m pytest -q tests --tb=short` in the project environment passed all 13 tests.
- An additional check verified all referenced images, the conflict flags and summed contributions for two-source fixtures, and decoded CSV location order for each combination of three scenarios, four thresholds (0, 50, 90 and 100) and four export types.
- The earlier browser check confirmed a flood marker opened Madhurawada evidence. For a review demonstration use Cyclone and set minimum confidence to 90%. Madhurawada has 23% confidence and a report score of 92. Its urgent report stays visible outside the ranking.
- These are interface and fixture checks. They give no estimate of model accuracy.

## Remaining submission work

1. Person 2 supplies backend/service.py, processing modules, data, dependencies, SQLite setup and backend tests. Confirm analyze_scenario and get_evaluation follow the shared contract.
2. Person 1 integrates the service, enables Backend Analysis by default and verifies real inference, SQLite persistence, scenarios, review behavior, scenario comparison and browser CSV downloads. Keep preview clearly separate.
3. Both teammates prepare the README, architecture overview, data credits, reproducible evaluation, setup instructions, repository link, demo script and judge Q&A. The frontend guide already covers local startup.
4. Keep deployment private until approval. After approval test the public URL from a separate session before submission.
