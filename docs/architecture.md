> Archived project notes. See the [current guide](../README.md) and [Problem 4 review](../Problem-4-review.html) for the tested Streamlit application.

# DisasterLens AI — System Architecture

*IGNITE 2026 — 25-Hour Hackathon (Hard Track, Problem Statement 4) | Team CodeNove (P. Khadar Khan & N. Satheesh Reddy) | Raghu Artificial Intelligence Club (RAIC)*
*Repository: https://github.com/PKhadarkhan/DisasterLens-AI*

## End-to-End Pipeline

```mermaid
flowchart LR
    subgraph Data["Bounded 18-Zone Study Area (3 Scenarios)"]
        T["Pre/Post Aerial PNG Tiles<br/>data/tiles/"]
        R["Incident Text Reports<br/>credibility & verification"]
        G["Geospatial Attributes<br/>pop density, hospital dist, infra"]
    end

    subgraph Models["Local Pretrained AI (CPU, Zero Paid Keys)"]
        V["CLIPDamageAnalyzer<br/>openai/clip-vit-base-patch32<br/>S_img, C_img, cloud_prob, heatmap PNG"]
        N["IncidentTextAnalyzer<br/>all-MiniLM-L6-v2<br/>S_txt, C_txt, tags, ranked quotes"]
        K["compute_geo_criticality<br/>K_geo (0-100)"]
    end

    subgraph Core["Fusion, Evaluation & Rationale"]
        F["multimodal_fusion.py<br/>80% adaptive + 20% K_geo<br/>4 conflict guardrails"]
        L["llm_service.py<br/>Deterministic tactical rationale"]
        E["benchmark.py<br/>Precision, Recall, F1, ρ, NDCG@10"]
    end

    subgraph Serve["API, Storage & Tactical UI"]
        DB["SQLite (data/disasterlens.db)<br/>zone_actions table"]
        API["FastAPI<br/>/api/scenarios, /zones, /action,<br/>/evaluation, /sandbox/analyze, /export"]
        UI["Streamlit Dashboard<br/>Map · Needs Recon · Evidence<br/>Evaluation · Live Sandbox"]
    end

    T --> V
    R --> N
    G --> K
    V --> F
    N --> F
    K --> F
    F --> L
    L --> API
    F --> E
    E --> API
    DB <--> API
    API <--> UI
```

## Module Responsibilities

| Module | Responsibility |
|---|---|
| `app/vision/clip_analyzer.py` | Singleton `CLIP-ViT-B/32` zero-shot damage scorer & pre-vs-post patch-difference heatmap generator |
| `app/classification/classifier.py` | Singleton `all-MiniLM-L6-v2` semantic incident scorer weighted by source credibility & verification |
| `app/fusion/multimodal_fusion.py` | Adaptive 80/20 confidence-weighted additive fusion, uncertainty band, and 4 conflict rules |
| `app/reasoning/llm_service.py` | Zero-key deterministic tactical rationale generator |
| `app/data/scenarios_builder.py` | 18-zone GeoJSON coastal dataset across 3 scenarios + tile loader/generator |
| `app/evaluation/benchmark.py` | Live Multimodal vs. Vision-Only vs. Text-Only synthetic evaluation |
| `app/pipeline/multimodal_engine.py` | Cached scenario orchestrator & live judge sandbox engine |
| `app/repository/database.py` | SQLite initialization (`zone_actions` table) |
| `app/repository/zone_actions.py` | Responder action persistence (`Verified`, `Escalated to Recon`, `Confirmed`) |
| `app/api/main.py` | FastAPI lifespan startup, CORS, static tile/heatmap mounts, router registration |
| `app/api/routers/multimodal.py` | All 6 Problem Statement 4 REST endpoints |
| `app/dashboard/` | Dark tactical Streamlit UI, Folium map, and Plotly visualizers |

## Persistence & Static Assets

- **SQLite (`data/disasterlens.db`):** Stores responder/judge decisions in `zone_actions (id, scenario_id, zone_id, action, notes, actor, created_at)`.
- **Tiles (`data/tiles/`):** Served at `/static/tiles/...`; supports drop-in real xBD/RescueNet PNGs directly.
- **Heatmaps (`data/heatmaps/`):** Generated dynamically per scenario/zone and per sandbox upload, served at `/static/heatmaps/...`.
