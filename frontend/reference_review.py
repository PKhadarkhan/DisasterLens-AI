"""Historical references stay local to the evaluation view, separate from inference."""
import json
from pathlib import Path

import streamlit as st

from engine.nasa_cases import CASES
from engine.references import LIMITATIONS, UNITS, compare, template
from frontend.records import METHODS


def historical_review(rows, sid):
    st.subheader("External reference comparison")
    event, _, _, _, before, after, *_ = CASES[sid]
    st.caption(f"{event} · Imagery {before} to {after} · Required priority assessment date {after}")
    st.write("No independent labels are bundled for this event. Only use response priorities assigned "
             "independently of the model, imagery and prepared reports. Do not translate flood extent, "
             "power outages or landslide area into priority labels.")
    eligible = [f"{name} ({unit})" for name, unit in UNITS[sid].items() if unit]
    st.write("Eligible named units · " + " · ".join(eligible))
    ambiguous = [name for name, unit in UNITS[sid].items() if not unit]
    if ambiguous:
        st.caption("Excluded because the area is undefined · " + " · ".join(ambiguous))
    with st.expander("Source requirements and matching rules"):
        st.write("Use the blank UTF-8 CSV below. Keep the event ID, name, unit, date and target unchanged. "
                 "Use the full named area. The marker is only an approximate anchor. Leave out unlabelled locations.")
        st.write("Enter the source’s direct response priority as Low, Moderate, High or Critical. "
                 "Provide publisher, dataset title, release date (YYYY-MM-DD), HTTPS source URL, unique record ID "
                 "or page locator, and the definition of the classes with a citation (20+ characters). "
                 "Do not invent a crosswalk. Both copies of a duplicate are excluded.")
        st.write("The file is processed in this session only. The application does not retrieve the URL or "
                 "authenticate its publisher. Review the original before confirming. The comparison uses "
                 "the complete run, regardless of filters, and does not modify predictions or saved exports.")
    st.download_button("Download blank reference CSV", template(sid), f"{sid}_references.csv",
                       mime="text/csv", key=f"template_{sid}", on_click="ignore")
    st.download_button("Source review and data dictionary",
                       (Path(__file__).resolve().parents[1]/"docs"/"external-references.md").read_bytes(),
                       "external-references.md", mime="text/markdown", on_click="ignore")
    upload = st.file_uploader("Import reference CSV", type=["csv"], key=f"reference_csv_{sid}",
                              max_upload_size=1)
    if upload is None:
        st.warning(f"Evaluation Unavailable · 0 of {len(rows)} locations evaluated. No external file supplied.")
        return
    data = upload.getvalue()
    try:
        report = compare(rows, sid, data)
    except ValueError as exc:
        st.error(f"Evaluation Unavailable · {exc}")
        return
    st.subheader("Matching and exclusions")
    st.write(f"{report['eligible']} of {report['locations']} locations eligible · "
             f"{report['excluded_locations']} excluded · {report['rejected_rows']} of "
             f"{report['imported']} CSV rows rejected")
    st.dataframe([{"Location":r["location"], "Unit":r["spatial_unit"], "Priority":r.get("reference"),
                   "Status":" · ".join(r["exclusions"]) or "Eligible"} for r in report["coverage"]],
                 hide_index=True, width="stretch", placeholder="—",
                 alt="Eligibility and reasons for exclusion for every location in this scenario.")
    st.dataframe([{"Line":r["line"], "Result":" · ".join(r["errors"]) or "Eligible", **r["record"]}
                  for r in report["row_audit"]], hide_index=True, width="stretch",
                 alt="Original CSV fields, publication details and validation errors by line.")
    if not report["eligible"]:
        st.warning("Evaluation Unavailable · No compatible complete records.")
    else:
        with st.expander("Review eligible source records", expanded=True):
            for item in report["row_audit"]:
                if not item["errors"]:
                    r = item["record"]
                    st.text(f"{r['location']} · {r['priority']}\n{r['publisher']} · {r['dataset']} "
                            f"({r['release_date']})\n{r['source_url']}\nRecord {r['record_id']} · {r['definition']}")
        key = f"review_{sid}_{report['assessment_timestamp']}_{report['sha256']}"
        if st.checkbox("I checked the cited originals. Each eligible label was assigned independently "
                       "and matches this event, area, date and response-priority definition.", key=key):
            report = compare(rows, sid, data, reviewed=True)
        else:
            st.info("Metrics unavailable until source review is confirmed. Unsupported rows remain excluded.")
    if report["available"]:
        st.subheader("User-supplied comparison")
        st.warning("Reviewer attestation only. DisasterLens cannot verify the sources. Each current spatial "
                   "unit has at most one match. A single outcome does not estimate model performance.")
        st.caption("High or Critical is positive. Each model uses ≥60 points. TP and TN are correct "
                   "classifications, FP are false alarms and FN are misses. A dash means a zero denominator.")
        for cohort in report["cohorts"]:
            st.text(f"{cohort['spatial_unit'].title()} · {', '.join(cohort['locations'])} · "
                    f"{cohort['n']} compared · {cohort['positives']} reference positives")
            frame = [{"Method":METHODS[k], **{name.upper() if len(name)==2 else name.title():value
                      for name,value in m.items()}} for k,m in cohort["methods"].items()]
            st.dataframe(frame, hide_index=True, width="stretch", placeholder="—",
                         alt="Precision, recall, F1 and confusion counts on the same reviewed records.")
        st.dataframe([{"Location":r["location"], "Reference":r["reference"], "Fused result":r["fused_result"],
                       **{METHODS[k]:v for k,v in r["scores"].items()}} for r in report["coverage"] if "scores" in r],
                     hide_index=True, width="stretch", alt="Scores for each method and the external priority.")
        st.caption(" ".join(LIMITATIONS))
    st.download_button("Download reference audit JSON", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                       f"{sid}_reference_audit.json", mime="application/json", on_click="ignore",
                       key=f"reference_audit_{sid}")

