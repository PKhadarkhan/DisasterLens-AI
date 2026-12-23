# Experimental local profile

In Local Analysis enable **DINOv2 Base + BGE Base** in the sidebar. Switching clears local session comparisons and recomputes the active scenario. SQLite history is retained. The original CLIP and MiniLM profile remains the default. The separate API is unchanged.

- facebook/dinov2-base (f9e44c814b77203eaa57a6bdbbd535f21ede1415) uses a square 224-pixel input and normalized 16 by 16 patch features. Aligned pairs use the 26 largest cosine distances. Unaligned pairs use the class token. The same hand-set scaling as the original profile can saturate. Neither model is a damage segmenter.
- BAAI/bge-base-en-v1.5 (a5beb1e3e68b9ab74eb54cfd186867f64f240e1a) uses normalized CLS embeddings centered on the scripted training centroid and normalized again. Logistic and bootstrap heads are fitted separately for each encoder. The similarity cutoff is uncalibrated. Low similarity can trigger abstention.
- CLIP still provides the optional image-to-passage diagnostic. Failures in DINOv2 or BGE independently fall back to CLIP or MiniLM, then to colour or TF-IDF. An abstention is preserved. Check the methods on each result.
- Run python -m scripts.compare_profiles --matched to compare only shared complete records. For separate load-inclusive timings use fresh processes with no argument and with --advanced. Demo and historical rows are included in runtime but excluded from the six-scenario pooled comparison. Times include local inference and in-memory database writes, excluding interpreter startup and exports.

# Local evidence screening

Run from the project root with the Python environment that has Streamlit.

    python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502

Select Local Analysis. Preview keeps its original fixture scores. The optional external backend and separate app/ API are outside this path. The API now requests only cached models and excludes reference classes from hazard tagging. Restart after changing model caches or environment variables. Model loading and image feature caching are per process. Trial outputs stay separate from saved results. A normal assessment saves evidence including report excerpts in SQLite and exports. Use non-sensitive inputs.

## Reproducing the local run

Python 3.11, Streamlit 1.69, scikit-learn 1.9, torch 2.14.1 and transformers 5.18 were present here. The optional encoders require torch, transformers and complete cached snapshots of openai/clip-vit-base-patch32 and sentence-transformers/all-MiniLM-L6-v2. The engine requests local files only. It reports failures and uses the original colour or lexical baseline per modality. Set DISASTERLENS_BASELINE=1 before starting to exercise those paths. Network data features such as NASA imagery are separate.

    python -m pytest -q tests/test_local.py tests/test_frontend.py tests/test_evidence.py

## What the numbers mean

- Visual change uses frozen CLIP ViT-B/32 last-layer token cosine distance. Aligned inputs use the five largest corresponding patch distances among 49 patches. Unaligned inputs use the projected scene embedding. Resize to 224 square can distort or erase detail. The distance times 500, capped at 100, contributes 65%. The remaining 35% uses changed pixel fraction times 1500 for aligned inputs or RGB histogram total variation times 225 otherwise, each capped at 100. The heatmap is raw pixel change. Alignment is assumed from the source, never verified. Haze screening can reject bright terrain. Changes can reflect season, sensor, framing or recovery.
- MiniLM mean pooling and normalized sentence vectors feed a logistic classifier fitted to 32 scripted English phrases. Passages below 0.28 maximum example cosine similarity abstain. The classifier supplies 70% with the lexical model supplying 30% where available. Otherwise semantic scoring stands alone. Maximum supported passage urgency is selective and can overstate risk. Up to 64 passages of 96 words each are processed with a 256-token encoder limit. Check the original for negation, dates and locations. The closest example illustrates similarity and does not explain every coefficient.
- Late fusion normalizes support factors to sum to one. Visual support starts at 0.85 aligned or 0.48 otherwise and is multiplied by one minus 0.006 times the absolute feature/colour point gap. Colour-only support is 0.42 or 0.25. Text support uses 1.3 times nearest similarity clipped to 0.2–1, capped at 0.45 for mixed urgency and 0.55 for skipped passages. Lexical fallback uses 0.45. Truncated passage lists use 0.25. These choices and all scales are heuristic. No joint model or field calibration is implied.
- Confidence is (100 minus absolute point gap) times the lower support factor. A single input gets full weight and a conventional confidence of 40. Neither gets zero confidence and no score. The displayed sensitivity range spans single-source scores, with no statistical coverage guarantee. Review is flagged for missing evidence, support below 0.6, a gap of at least 35 or text at least 80. The regional pipeline always requires review because report co-location is unverified. Scenario rankings remain separate.
- JSON retains the complete record. CSV and GeoJSON include weights and contributions. Pillow supplies an image-based PDF when fpdf2 cannot produce one. Use JSON for exact text and numeric precision.

## Review of analytical tools

| Stage | Learned part | Other processing |
|---|---|---|
| Local Image Analysis and satellite scoring | CLIP patch embeddings for aligned pairs, projected global vectors otherwise | Colour scores, brightness exclusion, sampled changes, blue pixels and the pixel heatmap are rules. The aligned 7×7 feature grid uses contextual embeddings with no segmentation labels. |
| Local AI Text Analysis | MiniLM features plus logistic regression and a TF-IDF logistic model. The lexical fallback is still trained ML. | Max passage selection, cosine cutoff, token matches and blend weights are hand-set. A weak or absent passage can cause abstention. |
| Local Evidence Fusion | CLIP jointly embeds the selected passage and each image for a cosine diagnostic. The experimental logistic stack is offline only. | Live priority uses support weights and additive points. The 35-point disagreement flag compares distinct proxies. The sliders are a what-if comparison only. |
| Regional pipeline | Same image and text encoders when available | Uses the highest report score across the region. Reports can be demo inputs or unrelated to the fetched image. Always review. No projection comparison for unpaired feeds. |
| Other app/ API | CLIP zero-shot prompt ensemble, MiniLM severity and tag prototypes | Prompt adjustments, keyword overrides, credibility, heatmaps, geographic criticality, conflict caps, intervals and fusion are rules. The LLMService produces templates. The API uses synthetic references and a different benchmark cutoff (50), with a fixed occlusion substitution for vision. |
| Remaining tools | No fitted prediction model | GIBS, EONET, ReliefWeb and ISRO retrieval, manual inputs, geocoding, SQLite, map display, rankings, thresholds, evaluation arithmetic and exports. Preview uses fixtures. |

For historical records the same regional pair occurs four times. Image support is capped at 0.25 and every row requires review. A new uploaded trial pair is treated separately. CLIP text input uses up to 77 tokens including special tokens. The change in passage cosine is diagnostic only. Similarity can reflect nonvisual language, scene type or repeated captions and cannot establish co-location or the presence of victims.

Text sensitivity uses 32 deterministic class-balanced bootstrap logistic refits on the scripted embeddings. P10–P90 applies to the selected passage with the lexical score held fixed. Crossing either 60 or 80 caps support at 0.55. The range omits encoder, passage selection, lexical and domain uncertainty. It has no guaranteed coverage.

## Reproducible offline benchmark

    python -m scripts.audit_evidence

With DISASTERLENS_BASELINE=1 the same command checks the fallback without computing the CLIP-dependent stack. Both modes produced all four export formats for each of eight scenarios. The audit checks JSON round-trip counts, GeoJSON counts, CSV encoding, PDF header and trailer and additive contributions. Tests also exercise the UI, per-field export values, fallback provenance and modality perturbations.

The experimental standardized logistic model (C=0.5) takes image score, report score and CLIP passage cosine shift. Each scenario is scored once by training on the other five, removing identical image pairs and exact normalized duplicate reports from training. Reference targets are illustrative priority at least 60 or the supplied binary flag. The learned threshold is 0.5. Inference never reads reference files. No model is persisted. Development choices used these same small scenarios, related templates and zones recur and complete-case filtering omits hard cases. These are exploratory comparisons with no independent test set.

| Scenario | Train | Test | Positives | Image F1 | Text F1 | Policy F1 | Stack F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cloud cover | 50 | 11 | 2 | .6667 | .6667 | 1.0000 | 1.0000 |
| Cyclone | 54 | 6 | 3 | .5714 | 1.0000 | .8000 | 1.0000 |
| Flash flood | 43 | 18 | 10 | .8571 | .9474 | .9474 | .8889 |
| Flood | 56 | 5 | 2 | .5714 | 1.0000 | .8000 | 1.0000 |
| Landslide | 55 | 4 | 2 | .8000 | 1.0000 | 1.0000 | 1.0000 |
| Port cyclone | 44 | 17 | 8 | .9412 | .8889 | 1.0000 | .9412 |
| Pooled | | 61 | 27 | .7937 | .9259 | .9434 | .9434 |

The tie does not justify replacing live fusion. Of 82 rows, 71 had visual scores, 80 had text scores, 70 had paired comparisons and 18 had conflicts. 81 required review, so review workload is high. The five demo and four historical rows are excluded from the learned comparison. No verified field accuracy is available. Validate with independent events, paired timestamps, registered imagery, region-specific annotations and calibrated decision thresholds before operational use.
