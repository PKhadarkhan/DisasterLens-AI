# Requirement 8 · Independent reference review

**No independent response-priority labels are bundled.** The dashboard has no measured historical accuracy. The review below found relevant observations but could not substantiate an open dataset with the right target, date and spatial support. No values were transcribed from the candidate sources as priorities.

## What the model predicts

The root Streamlit app combines visual change and prepared report urgency to screen locations for response priority. Low is below 35 points, Moderate starts at 35, High at 60 and Critical at 80. The evaluation target is whether an independent assessor rated the same place High or Critical for response. It is not flood presence, a building damage class, a landslide footprint, the severity of a cyclone or a reported count of outages. No numeric threshold on these proxy observations has been validated against the app's priority bands.

The app has no polygons or exact observation times for the local reports. This import contract uses the **after-image calendar date** as a conservative comparison anchor. That is a matching policy, not evidence that the undated reports were observed that day. Each location must refer to the full named administrative unit, as checked by a reviewer. A marker, nearby pixel, shared regional image or name resemblance cannot establish spatial equivalence. If equivalence is uncertain, do not confirm the comparison.

## Source screening

| Case and input provenance | Independently published candidate | Why it is excluded |
|---|---|---|
| Pakistan floods. [NASA Earth Observatory](https://science.nasa.gov/earth/earth-observatory/devastating-floods-in-pakistan-150279/) Landsat imagery, 4 and 28 August 2022. One shared pair, four prepared reports. | [UNOSAT product 3342, map and metadata](https://unosat.org/static/unosat_filesystem/3342/UNOSAT_A3_Natural_Portrait_FL20220808PAK_Sindh_Balochistan_Pakistan_27Aug2022.pdf) uses Sentinel-1 observations on 27 August in Sindh and Balochistan. | Surface-water extent and estimated exposure refer to the analysed footprint and a different day. Neither is a response-priority rating. |
| Sindh Province and Sukkur District, Pakistan | [Sindh Provincial Disaster Management Authority daily report, 28 August 2022](https://pdma.gos.pk/Documents/Flood/Flood_2022/Situation_Reports/SITREP_28-08-2022.pdf) covers the period through 22:00 on 27 August. See rainfall and river discharge tables. | A high flood at the Sukkur gauge is a hydrological classification, not a district response priority. The issue date cannot substitute for a matching observation. [OCHA's retrospective response report](https://www.unocha.org/publications/report/pakistan/revised-pakistan-2022-floods-response-plan-final-report-issued-15-dec-2023) describes calamity-hit districts, a different designation and time horizon. |
| Cyclone Fani, Bhubaneswar city, India. [NASA Earth Observatory](https://science.nasa.gov/earth/earth-observatory/lights-out-after-cyclone-fani-145017/) nighttime lighting, 30 April and 5 May 2019. | [Odisha State Emergency Operation Center situation report, 4 May 2019, section 2](https://www.srcodisha.nic.in/newspapper/RhitYoTXSITREP-FANI%20Date%2004.05.2019%20%20%2010%20AM.pdf) and [Odisha damage, loss and needs assessment](https://www.ilo.org/publications/report-damage-loss-and-needs-assessment-odisha-india). | Descriptions of severe impacts, sector losses and interruptions are not a 5 May city response-priority label. A severe storm classification is not a priority band. |
| Hokkaido landslides, Abira town, Japan. [NASA Earth Observatory](https://science.nasa.gov/earth/earth-observatory/landslides-in-hokkaido-92832/) imagery east of Abira, 26 July 2017 and 15 September 2018. | [Geospatial Information Authority of Japan, Eastern Iburi earthquake, D1-No.991 GeoJSON](https://www.gsi.go.jp/BOUSAI/H30-hokkaidoiburi-east-earthquake-index) maps slope failure and deposition from 6–11 September aerial photos. | The mapped polygons cover physical features, not a town response priority for 15 September. No conversion from mapped area to urgency is supported. |

The Fani and Hokkaido texts summarize the same NASA source as the imagery. The Pakistan summaries are prepared inputs. None is an independent reference. The linked NRSC maps in the Vijayawada simulation provide context only. No external data license is assumed and no candidate labels or source files are redistributed.

## How to import

1. Open **Local Analysis → Model Evaluation** for a historical scenario. Download its blank CSV. Keep only locations with independently assigned, dated response-priority labels. The template contains no predictions or answers.
2. Use a UTF-8 CSV with the template headers. Quote fields containing commas. Use at most 1 MiB, 1,000 records and 1,000 characters per field. Structural errors reject the file. Other errors are itemized by CSV line.
3. Fill the source fields below from the original publication. Do not relabel a proxy, derive labels from predictions, fill unknowns with Low, or choose cases because the model got them right. Use a prespecified sampling frame. If the source lacks an equivalent published definition, leave the file unconfirmed.
4. Review every eligible record against its original, including actual boundaries, independence, applicable date and class definitions. The application checks structure and consistency only. URLs are never fetched. A checkbox records a user declaration for that file and run. It does not authenticate the source. Metrics remain unavailable without that declaration and at least one eligible record.
5. Download the audit JSON before leaving. It contains submitted fields, exclusions, file SHA-256, run timestamp, predictions for evaluated locations, outcomes and counts. Use non-sensitive data only. Removing or replacing a file clears its displayed comparison. A new run requires review again. Imports do not modify model inputs, rankings, SQLite runs, ordinary exports or demo results.

| Column | Meaning |
|---|---|
| scenario_id | Exact event key from the template. A simulation is ineligible. |
| location, spatial_unit | Exact named unit in the table below. Leading and trailing whitespace is trimmed. No fuzzy or nearest-neighbour join. |
| as_of_date | Effective assessment day, YYYY-MM-DD. Publication date is a separate field. |
| target | Keep response_priority. Only direct equivalent priority classifications are supported. |
| priority | Exact source class Low, Moderate, High or Critical. No scores, forecasts, ad hoc conversions or imputation. |
| publisher, dataset | Issuing authority or independent assessor and publication or dataset title. |
| release_date | Publication version date in YYYY-MM-DD, from the observation date through the current UTC day. |
| source_url | Public HTTPS publication or catalogue address without authentication information. |
| record_id | Unique record locator within the source, such as a table, page and row together. |
| definition | Document the class definitions, their equivalence and where to check them in the source. Minimum 20 characters. |

| Scenario | Eligible location | Unit | Required day |
|---|---|---|---|
| pakistan_floods | Sindh Province | province | 2022-08-28 |
| pakistan_floods | Sukkur District | district | 2022-08-28 |
| india_fani | Bhubaneswar, India | city | 2019-05-05 |
| japan_hokkaido | Abira, Japan | town | 2018-09-15 |

Balochistan Region and Jacobabad Area have no defined spatial unit in the input. They are always excluded. Do not infer province, district or city boundaries for them. Duplicate locations and reused record identifiers within a source and scenario exclude all copies. Unknown, wrong-event, missing, undated, invalid or incompatible records are excluded. A matched location also needs three finite scores from the same run in [0,100]. Rejected CSV rows and excluded scenario locations are counted separately.

## Reading results

Image, report and fusion use the same records and a fixed cutoff of 60. The two individual scores are baselines with different meanings. High and Critical are positives. Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2TP / (2TP + FP + FN). A zero denominator is undefined and exported as null. Current filters never alter the cohort.

The app separates units and source versions, including the nested Sindh and Sukkur observations. Currently every eligible cohort has **at most one observation**. Read TP, FP, FN or TN as an individual outcome. Precision or recall of 0 or 1 on a single observation cannot estimate general performance. There is no defensible historical rank agreement. More compatible, non-overlapping labelled units would be needed for a meaningful benchmark. Source availability, incomplete coverage and report selection can bias results.

## Demo boundary

The root dashboard reads illustrative values from samples/local_references.json, samples/references.json and engine/isro.py. The archive compares synthetic numeric scores using pairwise ordering without ties. The separate legacy API uses scripted 18-zone scenarios and its own 50-point benchmark. Its is_verified_gt field is false. Neither pipeline has an independently verified real-world accuracy estimate. The bundled evaluation.json and scripts.evaluate_dashboard cover the demo benchmark only.
