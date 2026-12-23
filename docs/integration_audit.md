> Archived project notes. See the [current guide](../README.md) and [Problem 4 review](../Problem-4-review.html) for the tested Streamlit application.

# Integrated core requirements audit

Team CodeNova · IGNITE Hard 04 · Local build · 22 December 2026

This supersedes the earlier preview-only assessment in core_check.md. The nine functional items on page 6 were checked in Local Analysis. The separate submission guidelines on page 13 still require release work.

| # | Local finding | Evidence |
|---|---|---|
| 1 | Present | 73 simulated location records in six scenarios, including 54 imported cases and 108 supplied tiles. |
| 2 | Present | engine/analysis.py computes image change and TF-IDF report severity, then weights both. Tests vary each input independently. |
| 3 | Present | Folium shows approximate locations. Computed scores drive priorities, colours, rankings and exports. Imported Z01 opened Harbor North Pier in the browser. |
| 4 | Present | Evidence shows before and after images, report sources, scores, confidence, missing inputs and review reasons. Simulations and estimates are identified. |
| 5 | Present | Scenario and area selectors, interactive evidence trials and a cross-scenario comparison. The two geographic sets are distinct. |
| 6 | Present | The README and About page explain the weights. Evidence shows image and text contributions in points. |
| 7 | Present | Ten disagreements across six scenarios. Cyclone Madhurawada remains in the urgent queue even with a high confidence threshold. |
| 8 | Present on synthetic references | Precision, recall and F1 use identical eligible rows per method. 61 paired labelled cases. These are illustrative comparisons only. |
| 9 | Present | 96 CSV order checks across six scenarios, four thresholds and four export options. The browser’s Port cyclone filtered CSV matched all 18 SQLite rows and every exported field in order. |

## Observed F1

| Scenario | Paired / total | Image | Report | Fused | Conflicts |
|---|---:|---:|---:|---:|---:|
| Cyclone | 6 / 7 | .800 | 1.000 | .800 | 1 |
| Flood | 5 / 7 | .800 | 1.000 | .800 | 1 |
| Landslide | 4 / 5 | .800 | 1.000 | .800 | 1 |
| Port cyclone | 17 / 18 | .842 | .941 | 1.000 | 2 |
| Flash flood | 18 / 18 | .818 | .947 | .900 | 3 |
| Cloud cover | 11 / 18 | .667 | 1.000 | 1.000 | 2 |

High or Critical is positive. Imported reference severity of 60 or more is positive. The 15 original paired diagram cases use illustrative binary labels assigned by Codex based on the supplied case descriptions. Positive examples involve isolation, a blocked route, major flooding or extensive damage. These labels are subjective and were created with access to the original preview. They are not blinded or verified. Imported templates repeat, and the synthetic reports use language similar to the training vocabulary. Eight obscured tiles and four records without a complete pair are excluded. Performance varies by scenario. Fusion underperforms text alone in four scenarios, ties in one and improves in one.

## Checks and remaining work

- Python 3.11.3. Installed scikit-learn into the existing environment using uv. pip check reported no dependency errors. The complete pytest run passed 23 tests, including Streamlit AppTest, SQLite repeat runs, changes to input, missing evidence, conflicts, evaluation and exports.
- The local health endpoint returned ok. Browser checks covered the imported map, zone detail and a filtered CSV. Other CSV variants were parsed programmatically. File inputs were tested through the analysis interface. Browser file selection and the optional external backend remain unverified.
- The archive’s original neural models were neither installed nor evaluated. Results describe the converted local pipeline only.
- Before judging, review distribution rights, obtain deployment approval, create the repository and provide a working public URL. Verify both links and persistence from a fresh session. Never publish the runtime database or local environment.
