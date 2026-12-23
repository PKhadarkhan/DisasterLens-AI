from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

from app.core.config import settings

_logger = logging.getLogger(__name__)
_singleton_lock = threading.Lock()
_singleton_instance: IncidentTextAnalyzer | None = None

URGENCY_TAG_PROTOTYPES: dict[str, str] = {
    "Trapped Civilians": (
        "People are trapped under collapsed building debris, rubble, or rooftops crying for urgent rescue and evacuation."
    ),
    "Bridge Collapsed": (
        "Bridge collapsed, highway washed away, road cut off, embankment breached, completely blocking access and rescue vehicles."
    ),
    "Medical SOS": (
        "Emergency medical SOS, injured casualties, hospital flooded, critical patients without oxygen, ambulance urgently needed."
    ),
    "Flooding": (
        "Severe flooding, chest-deep floodwater submerging houses and streets, storm surge inundation, waterlogged neighborhood."
    ),
    "Power Outage": (
        "Widespread power outage, downed electrical lines, blackout, transformer explosion, communications and mobile tower down."
    ),
}

SEVERITY_LEVEL_PROTOTYPES: dict[str, tuple[float, str]] = {
    "catastrophic": (
        95.0,
        "Catastrophic disaster emergency: building collapsed, people trapped under rubble, drowning floodwaters, mass casualties, SOS rescue immediately.",
    ),
    "severe": (
        78.0,
        "Severe damage: major urban flooding, submerged streets, bridge destroyed, injured residents needing urgent evacuation and medical aid.",
    ),
    "moderate": (
        50.0,
        "Moderate disruption: fallen trees, damaged roofs, localized waterlogging, power outage, blocked lanes requiring municipal crews.",
    ),
    "low": (
        22.0,
        "Minor impact: light rain, puddles on road, minor debris cleared, brief flickering electricity, residents safe.",
    ),
    "benign": (
        5.0,
        "All clear, buildings intact, dry roads, normal weather, no damage, no injuries, routine update confirming safety.",
    ),
}

_TAG_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Trapped Civilians": ("trapped", "rubble", "rooftop", "buried", "stranded", "stuck inside", "rescue"),
    "Bridge Collapsed": ("bridge", "overpass", "collapsed", "washed away", "road cut", "impassable", "breach"),
    "Medical SOS": ("sos", "hospital", "ambulance", "injured", "casualt", "oxygen", "medical", "bleeding", "trauma", "icu"),
    "Flooding": ("flood", "submerged", "waterlog", "surge", "waist-deep", "chest-deep", "inundat", "river overflow"),
    "Power Outage": ("power", "blackout", "electric", "transformer", "tower down", "no signal", "outage", "grid"),
}

_ALL_CLEAR_CUES: tuple[str, ...] = (
    "all clear",
    "undamaged",
    "no damage",
    "no flooding",
    "no injuries",
    "zero damage",
    "zero structural",
    "clear dry roads",
    "unaffected",
    "no crisis calls",
    "relief command center",
    "safe and dry",
    "dry and intact",
    "clear and intact",
    "dry and safe",
    "zero infrastructure",
    "no trapped",
)


class IncidentTextAnalyzer:
    """Semantic disaster incident scorer powered by sentence-transformers/all-MiniLM-L6-v2.

    Produces S_txt (0-100), credibility-weighted confidence C_txt (0-1),
    urgency tags, and ranked evidence quotes with zero local fine-tuned weights
    or external LLM keys required.
    """

    def __init__(self, preload: bool = True) -> None:
        self._model_name = settings.MINILM_MODEL_NAME
        self._encoder: Any = None
        self._encoder_lock = threading.Lock()
        self._tag_names: list[str] = list(URGENCY_TAG_PROTOTYPES.keys())
        self._tag_embs: np.ndarray | None = None
        self._sev_names: list[str] = list(SEVERITY_LEVEL_PROTOTYPES.keys())
        self._sev_scores: np.ndarray = np.array(
            [SEVERITY_LEVEL_PROTOTYPES[k][0] for k in self._sev_names], dtype=np.float32
        )
        self._sev_embs: np.ndarray | None = None

        if preload:
            self._ensure_encoder()

    @property
    def backend_name(self) -> str:
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        return self._encoder is not None

    def _ensure_encoder(self) -> Any:
        if self._encoder is not None:
            return self._encoder
        with self._encoder_lock:
            if self._encoder is not None:
                return self._encoder
            from sentence_transformers import SentenceTransformer

            _logger.info("Loading SentenceTransformer model: %s", self._model_name)
            encoder = SentenceTransformer(self._model_name, device="cpu", local_files_only=True)

            tag_texts = [URGENCY_TAG_PROTOTYPES[k] for k in self._tag_names]
            sev_texts = [SEVERITY_LEVEL_PROTOTYPES[k][1] for k in self._sev_names]

            self._tag_embs = encoder.encode(
                tag_texts, convert_to_numpy=True, normalize_embeddings=True
            )
            self._sev_embs = encoder.encode(
                sev_texts, convert_to_numpy=True, normalize_embeddings=True
            )
            self._encoder = encoder
            _logger.info("SentenceTransformer %s ready on CPU", self._model_name)
            return self._encoder

    @staticmethod
    def _softmax(x: np.ndarray, temp: float = 0.075) -> np.ndarray:
        z = (x - np.max(x)) / max(temp, 1e-6)
        e = np.exp(z)
        return e / np.sum(e)

    def analyze_reports(self, reports: list[dict[str, Any]]) -> dict[str, Any]:
        """Score a zone's incident reports using MiniLM-L6-v2 and source credibility."""
        valid_reports = [r for r in (reports or []) if str(r.get("text", "")).strip()]
        if not valid_reports:
            return {
                "S_txt": 0.0,
                "C_txt": 0.0,
                "urgency_tags": [],
                "extracted_tags": [],
                "tag_scores": {k: 0.0 for k in self._tag_names},
                "evidence_quotes": [],
                "top_evidence_quotes": [],
                "report_count": 0,
                "verified_count": 0,
                "max_credibility": 0.0,
                "mean_credibility": 0.0,
                "is_single_low_cred": False,
                "model": self._model_name,
            }

        encoder = self._ensure_encoder()
        texts = [str(r["text"]).strip() for r in valid_reports]
        embs = encoder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

        sev_sims_all = embs @ self._sev_embs.T  # type: ignore[union-attr]
        tag_sims_all = embs @ self._tag_embs.T  # type: ignore[union-attr]

        scored_quotes: list[dict[str, Any]] = []
        weights: list[float] = []
        severities: list[float] = []
        credibilities: list[float] = []
        verified_count = 0
        tag_max_score: dict[str, float] = {k: 0.0 for k in self._tag_names}
        active_tag_set: set[str] = set()

        for i, report in enumerate(valid_reports):
            text = texts[i]
            lowered = text.lower()
            credibility = float(np.clip(float(report.get("credibility", 0.5)), 0.05, 1.0))
            verified = bool(report.get("verified", False))
            if verified:
                verified_count += 1
            source_type = str(report.get("source_type", "citizen_report"))
            timestamp = str(report.get("timestamp", ""))

            sev_sims = sev_sims_all[i]
            sev_probs = self._softmax(sev_sims, temp=0.075)
            base_sev = float(np.dot(sev_probs, self._sev_scores))

            max_crisis_sim = float(np.max(sev_sims[:2]))
            benign_sim = float(sev_sims[4])
            contrast = max_crisis_sim - benign_sim
            all_clear_cue = any(cue in lowered for cue in _ALL_CLEAR_CUES)

            if contrast > 0.12 and not all_clear_cue:
                base_sev = min(100.0, base_sev + contrast * 32.0)
            elif contrast < -0.05 or all_clear_cue:
                base_sev = max(
                    4.0,
                    min(base_sev, 22.0) - max(0.0, benign_sim - max_crisis_sim) * 30.0,
                )

            quote_tags: list[str] = []
            for j, tag_name in enumerate(self._tag_names):
                sim = float(tag_sims_all[i, j])
                kw_hit = any(kw in lowered for kw in _TAG_KEYWORDS[tag_name])
                t_score = float(np.clip((sim + 0.10) / 0.80 + (0.14 if kw_hit else 0.0), 0.0, 1.0))
                if t_score > tag_max_score[tag_name]:
                    tag_max_score[tag_name] = t_score
                if not all_clear_cue and (sim >= 0.45 or (kw_hit and sim >= 0.28)):
                    quote_tags.append(tag_name)
                    active_tag_set.add(tag_name)

            w = credibility * (1.25 if verified else 0.90)
            if "Trapped Civilians" in quote_tags or "Medical SOS" in quote_tags:
                base_sev = min(100.0, base_sev + 6.0)
            if "Bridge Collapsed" in quote_tags:
                base_sev = min(100.0, base_sev + 4.0)
            if "Flooding" in quote_tags and base_sev > 35.0:
                base_sev = min(100.0, base_sev + 3.0)

            base_sev = float(np.clip(base_sev, 0.0, 100.0))
            severities.append(base_sev)
            weights.append(w)
            credibilities.append(credibility)

            if verified and credibility >= 0.85:
                cred_tier = "Official Responder"
            elif verified or credibility >= 0.55:
                cred_tier = "Verified Local"
            else:
                cred_tier = "Unverified Social"

            ai_similarity = round(float(np.clip(max(float(np.max(sev_sims[:2])), float(np.max(tag_sims_all[i]))), 0.0, 1.0)), 4)

            scored_quotes.append(
                {
                    "text": text,
                    "source_type": source_type,
                    "credibility_tier": cred_tier,
                    "credibility": round(credibility, 3),
                    "verified": verified,
                    "timestamp": timestamp,
                    "quote_severity": round(base_sev, 2),
                    "similarity_score": ai_similarity,
                    "urgency_tags": quote_tags,
                    "weight": round(w, 3),
                }
            )

        w_arr = np.array(weights, dtype=np.float64)
        s_arr = np.array(severities, dtype=np.float64)
        c_arr = np.array(credibilities, dtype=np.float64)

        weighted_mean = float(np.sum(w_arr * s_arr) / np.sum(w_arr))
        top_signal = sorted(
            scored_quotes,
            key=lambda q: q["quote_severity"] * q["credibility"],
            reverse=True,
        )[0]["quote_severity"]
        s_txt = float(np.clip(0.65 * weighted_mean + 0.35 * top_signal, 0.0, 100.0))

        mean_cred = float(np.mean(c_arr))
        max_cred = float(np.max(c_arr))
        volume_factor = float(np.clip(len(valid_reports) / 3.5, 0.35, 1.0))
        verified_bonus = 0.08 if verified_count >= 1 else 0.0
        multi_verified_bonus = 0.05 if verified_count >= 2 else 0.0
        spread = float(np.std(s_arr)) if len(s_arr) > 1 else 0.0
        agreement_factor = float(np.clip(1.0 - spread / 120.0, 0.65, 1.0))

        c_txt = (0.58 * mean_cred + 0.22 * max_cred + 0.20 * volume_factor) * agreement_factor
        c_txt = c_txt + verified_bonus + multi_verified_bonus

        is_single_low_cred = (
            len(valid_reports) == 1 and max_cred < 0.45 and verified_count == 0
        ) or (
            verified_count == 0 and mean_cred < 0.38 and len(valid_reports) <= 2
        )
        if is_single_low_cred:
            c_txt = min(c_txt, 0.42)

        c_txt = float(np.clip(c_txt, 0.12, 0.96))

        evidence_quotes = sorted(
            scored_quotes,
            key=lambda q: (q["verified"], q["quote_severity"] * q["credibility"]),
            reverse=True,
        )
        ordered_tags = sorted(
            active_tag_set,
            key=lambda t: tag_max_score.get(t, 0.0),
            reverse=True,
        )

        return {
            "S_txt": round(s_txt, 2),
            "C_txt": round(c_txt, 3),
            "urgency_tags": ordered_tags,
            "extracted_tags": ordered_tags,
            "tag_scores": {k: round(v, 3) for k, v in tag_max_score.items()},
            "evidence_quotes": evidence_quotes[:5],
            "top_evidence_quotes": evidence_quotes[:5],
            "report_count": len(valid_reports),
            "verified_count": verified_count,
            "max_credibility": round(max_cred, 3),
            "mean_credibility": round(mean_cred, 3),
            "is_single_low_cred": is_single_low_cred,
            "model": self._model_name,
        }


# Preserve convenient alias
CrisisClassifier = IncidentTextAnalyzer


def get_classifier() -> IncidentTextAnalyzer:
    global _singleton_instance
    if _singleton_instance is None:
        with _singleton_lock:
            if _singleton_instance is None:
                _singleton_instance = IncidentTextAnalyzer(preload=True)
    return _singleton_instance
