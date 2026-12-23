import React, { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  CloudOff,
  Flame,
  Image as ImageIcon,
  Info,
  MapPin,
  MessageSquareText,
  ShieldAlert,
  Siren,
  Sparkles,
  X,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { tileUrl } from '../api';
import { conflictBadgeMeta, severityColor } from './MapView';

const CRED_STYLE = {
  official_responder: {
    label: 'Official',
    cls: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300',
  },
  verified_local: {
    label: 'Verified Local',
    cls: 'border-sky-500/40 bg-sky-500/15 text-sky-300',
  },
  unverified_social: {
    label: 'Unverified Social',
    cls: 'border-purple-500/40 bg-purple-500/15 text-purple-300',
  },
};

export default function ZoneInspector({ zone, onClose, onAction, busy, onOpenSandbox }) {
  const [tileMode, setTileMode] = useState('post');

  if (!zone) return null;

  const { vision, nlp, fusion, ground_truth: gt, geo_meta: geo } = zone;
  const tierColor = severityColor(fusion.s_fused);
  const cMeta = conflictBadgeMeta(fusion.conflict_flag);

  const contributionData = [
    {
      name: 'Score',
      Vision: fusion.img_contribution,
      Text: fusion.txt_contribution,
      Geo: fusion.geo_contribution,
    },
  ];

  const activeTileSrc =
    tileMode === 'pre'
      ? tileUrl(vision.pre_tile_url)
      : tileMode === 'heatmap'
      ? tileUrl(vision.heatmap_url)
      : tileUrl(vision.post_tile_url);

  const clipClasses = Object.entries(vision.class_probabilities || {}).sort(
    (a, b) => b[1] - a[1]
  );

  // Diverging comparison positions on 0-100 scale
  const sImgPct = Math.min(100, Math.max(0, vision.s_img));
  const sTxtPct = Math.min(100, Math.max(0, nlp.s_txt));
  const barLeft = Math.min(sImgPct, sTxtPct);
  const barWidth = Math.abs(sImgPct - sTxtPct);

  return (
    <aside className="absolute bottom-3 right-3 top-3 z-40 flex w-[calc(100%-24px)] max-w-[440px] flex-col overflow-hidden rounded-2xl border border-slate-700/80 bg-[#0b1220]/96 shadow-[0_24px_60px_rgba(0,0,0,0.75)] backdrop-blur-xl">
      {/* Header */}
      <div className="flex items-start justify-between gap-2 border-b border-slate-800/90 px-4 py-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] font-bold text-cyan-300">
              RANK #{zone.rank}
            </span>
            <span className="font-mono text-[11px] font-bold text-slate-400">
              {zone.zone_id}
            </span>
            <span
              className="rounded px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase"
              style={{
                backgroundColor: `${tierColor}22`,
                color: tierColor,
                border: `1px solid ${tierColor}55`,
              }}
            >
              {fusion.priority_tier}
            </span>
            {gt.is_reference_zone && (
              <span className="rounded border border-dashed border-emerald-400/80 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[9px] font-bold text-emerald-300">
                Demo #{gt.gt_priority_rank}
              </span>
            )}
            {zone.has_custom_override && (
              <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 font-mono text-[9px] font-bold text-cyan-300">
                LIVE INPUT
              </span>
            )}
          </div>
          <h2 className="mt-1 truncate text-base font-bold text-slate-50">{zone.name}</h2>
          <p className="flex items-center gap-1 text-[11px] text-slate-400">
            <MapPin className="h-3 w-3 text-slate-500" />
            {zone.district} · Pop {Math.round(geo.population_density).toLocaleString()}/km² · Hosp{' '}
            {geo.distance_to_hospital_km} km
          </p>
        </div>
        <button
          onClick={onClose}
          className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Scrollable body */}
      <div className="flex-1 space-y-4 overflow-y-auto px-4 py-3.5">
        {/* Top Metrics: Score, Uncertainty, Confidence Gauge, GT Compare */}
        <div className="grid grid-cols-3 gap-2">
          <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-2.5">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Fused Score
            </div>
            <div
              className="mt-0.5 font-mono text-2xl font-extrabold tabular-nums"
              style={{ color: tierColor }}
            >
              {fusion.s_fused.toFixed(1)}
            </div>
            <div className="font-mono text-[10px] text-slate-400">
              Range [{fusion.uncertainty_low.toFixed(0)}–{fusion.uncertainty_high.toFixed(0)}]
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-2.5">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Confidence
            </div>
            <div className="mt-0.5 font-mono text-2xl font-extrabold tabular-nums text-cyan-300">
              {Math.round(fusion.confidence * 100)}%
            </div>
            <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-gradient-to-r from-amber-400 via-cyan-400 to-emerald-400 transition-all"
                style={{ width: `${Math.round(fusion.confidence * 100)}%` }}
              />
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-2.5">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Uncertainty
            </div>
            <div className="mt-0.5 font-mono text-xl font-extrabold tabular-nums text-slate-100">
              ±{fusion.uncertainty_half_width.toFixed(1)}
            </div>
            <div className="font-mono text-[10px] text-slate-400">
              Demo: <strong className="text-emerald-300">{gt.gt_severity.toFixed(0)}</strong>
            </div>
          </div>
        </div>

        {/* AI Fusion & Conflict Explanation Box */}
        <div
          className={`rounded-xl border p-3 ${
            cMeta
              ? 'border-orange-500/45 bg-orange-500/10'
              : 'border-cyan-500/30 bg-cyan-500/5'
          }`}
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider">
              {fusion.conflict_flag === 'VISUAL_OCCLUDED' ? (
                <CloudOff className="h-3.5 w-3.5 text-sky-400" />
              ) : cMeta ? (
                <ShieldAlert className="h-3.5 w-3.5 text-orange-400" />
              ) : (
                <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
              )}
              <span className={cMeta ? 'text-orange-300' : 'text-cyan-300'}>
                {cMeta ? `Conflict Engine · ${fusion.conflict_flag}` : 'AI Fusion Rationale'}
              </span>
            </div>
            <span className="font-mono text-[10px] font-bold text-slate-300">
              Δ={fusion.delta.toFixed(1)}
            </span>
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-200">{fusion.ai_rationale}</p>
          {fusion.rumor_guard_applied && (
            <div className="mt-2 flex items-center gap-1.5 rounded-lg border border-purple-500/40 bg-purple-500/15 px-2.5 py-1 text-[10px] font-semibold text-purple-200">
              <Info className="h-3.5 w-3.5 shrink-0" />
              Raw text severity {fusion.raw_s_txt.toFixed(1)} preserved for audit; effective weight capped by Rumor Guard.
            </div>
          )}
        </div>

        {/* Interactive Pre/Post/Heatmap Tile Viewer + CLIP Bars */}
        <section className="rounded-xl border border-slate-800 bg-slate-950/75 p-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-200">
              <ImageIcon className="h-3.5 w-3.5 text-sky-400" />
              Vision AI · CLIP-ViT-B/32
            </div>
            <div className="flex rounded-lg border border-slate-800 bg-slate-900 p-0.5 text-[10px] font-semibold">
              {[
                { id: 'pre', label: 'Pre' },
                { id: 'post', label: 'Post' },
                { id: 'heatmap', label: 'Heatmap' },
              ].map((m) => (
                <button
                  key={m.id}
                  onClick={() => setTileMode(m.id)}
                  className={`rounded-md px-2 py-0.5 transition ${
                    tileMode === m.id
                      ? 'bg-sky-500/25 text-sky-300'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          <div className="relative mt-2.5 overflow-hidden rounded-lg border border-slate-800 bg-black">
            {activeTileSrc ? (
              <img
                src={activeTileSrc}
                alt={`${zone.name} ${tileMode} tile`}
                className="h-52 w-full object-cover"
              />
            ) : (
              <div className="flex h-44 items-center justify-center text-xs text-slate-500">
                No aerial tile available
              </div>
            )}
            <div className="absolute left-2 top-2 rounded bg-black/75 px-2 py-0.5 font-mono text-[10px] font-bold text-slate-100 backdrop-blur-sm">
              {tileMode === 'pre'
                ? 'PRE-DISASTER BASELINE'
                : tileMode === 'heatmap'
                ? `AI CHANGE HEATMAP · IDX ${(vision.change_index * 100).toFixed(0)}%`
                : `POST-DISASTER · ${vision.damage_class.toUpperCase()}`}
            </div>
            <div className="absolute bottom-2 right-2 flex gap-1.5 font-mono text-[10px]">
              <span className="rounded bg-black/80 px-1.5 py-0.5 text-sky-300">
                S_img {vision.s_img.toFixed(1)}
              </span>
              <span className="rounded bg-black/80 px-1.5 py-0.5 text-cyan-300">
                C_img {(vision.c_img * 100).toFixed(0)}%
              </span>
              {vision.cloud_occlusion_prob > 0.25 && (
                <span className="rounded bg-amber-900/85 px-1.5 py-0.5 text-amber-200">
                  Cloud {(vision.cloud_occlusion_prob * 100).toFixed(0)}%
                </span>
              )}
            </div>
          </div>

          {/* CLIP zero-shot class probability bars */}
          <div className="mt-2.5 space-y-1.5">
            {clipClasses.map(([label, prob]) => {
              const pct = Math.round(prob * 100);
              const barCls =
                label === 'Structural Collapse'
                  ? 'bg-red-500'
                  : label === 'Flooded'
                  ? 'bg-sky-500'
                  : label === 'Minor Damage'
                  ? 'bg-amber-400'
                  : label === 'Cloud Occluded'
                  ? 'bg-slate-300'
                  : 'bg-emerald-500';
              return (
                <div key={label} className="grid grid-cols-[120px_1fr_34px] items-center gap-2 text-[10px]">
                  <span className="truncate font-medium text-slate-300">{label}</span>
                  <div className="h-2 overflow-hidden rounded-full bg-slate-800/90">
                    <div
                      className={`h-full rounded-full transition-all ${barCls}`}
                      style={{ width: `${Math.max(pct, 1)}%` }}
                    />
                  </div>
                  <span className="text-right font-mono tabular-nums text-slate-400">{pct}%</span>
                </div>
              );
            })}
          </div>
        </section>

        {/* Modality Contribution Chart + Diverging S_img vs S_txt */}
        <section className="rounded-xl border border-slate-800 bg-slate-950/75 p-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-200">
              <Flame className="h-3.5 w-3.5 text-amber-400" />
              Additive Modality Contributions
            </div>
            <span className="font-mono text-[10px] text-slate-400">
              Σ = <strong className="text-slate-100">{fusion.s_fused.toFixed(1)}</strong>
            </span>
          </div>

          <div className="mt-2 h-14 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={contributionData}
                layout="vertical"
                margin={{ top: 4, right: 6, left: 6, bottom: 4 }}
              >
                <XAxis type="number" domain={[0, 100]} hide />
                <YAxis type="category" dataKey="name" hide />
                <Tooltip
                  cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: 8,
                    fontSize: 11,
                  }}
                />
                <Bar dataKey="Vision" stackId="a" fill="#38bdf8" radius={[6, 0, 0, 6]} />
                <Bar dataKey="Text" stackId="a" fill="#f59e0b" />
                <Bar dataKey="Geo" stackId="a" fill="#10b981" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="grid grid-cols-3 gap-1.5 text-center font-mono text-[10px]">
            <div className="rounded-lg bg-sky-500/10 py-1 text-sky-300">
              Vision +{fusion.img_contribution.toFixed(1)} ({Math.round(fusion.w_img * 100)}%)
            </div>
            <div className="rounded-lg bg-amber-500/10 py-1 text-amber-300">
              NLP +{fusion.txt_contribution.toFixed(1)} ({Math.round(fusion.w_txt * 100)}%)
            </div>
            <div className="rounded-lg bg-emerald-500/10 py-1 text-emerald-300">
              Geo +{fusion.geo_contribution.toFixed(1)} ({Math.round(fusion.w_geo * 100)}%)
            </div>
          </div>

          {/* Diverging S_img vs S_txt disagreement indicator */}
          <div className="mt-3 border-t border-slate-800/80 pt-2.5">
            <div className="flex items-center justify-between text-[10px]">
              <span className="font-semibold text-slate-300">
                Cross-Modal Disagreement (S_img vs S_txt)
              </span>
              <span
                className={`font-mono font-bold ${
                  fusion.delta > 35 ? 'text-orange-400' : 'text-emerald-400'
                }`}
              >
                Δ = {fusion.delta.toFixed(1)}
              </span>
            </div>
            <div className="relative mt-2 h-3 rounded-full bg-slate-800">
              <div
                className="absolute top-0 h-3 rounded-full transition-all"
                style={{
                  left: `${barLeft}%`,
                  width: `${Math.max(barWidth, 1.5)}%`,
                  background:
                    fusion.delta > 35
                      ? 'linear-gradient(90deg, #38bdf8, #f97316, #f59e0b)'
                      : 'linear-gradient(90deg, #38bdf8, #f59e0b)',
                  opacity: 0.75,
                }}
              />
              <div
                title={`S_img: ${vision.s_img.toFixed(1)}`}
                className="absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-slate-950 bg-sky-400 shadow"
                style={{ left: `${sImgPct}%` }}
              />
              <div
                title={`S_txt: ${nlp.s_txt.toFixed(1)}`}
                className="absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-slate-950 bg-amber-400 shadow"
                style={{ left: `${sTxtPct}%` }}
              />
            </div>
            <div className="mt-1 flex justify-between font-mono text-[9px] text-slate-400">
              <span>● S_img {vision.s_img.toFixed(1)}</span>
              <span>● S_txt {nlp.s_txt.toFixed(1)}</span>
            </div>
          </div>
        </section>

        {/* Incident Text Evidence Feed */}
        <section className="rounded-xl border border-slate-800 bg-slate-950/75 p-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-200">
              <MessageSquareText className="h-3.5 w-3.5 text-amber-400" />
              Incident Evidence ({nlp.report_count})
            </div>
            <span className="font-mono text-[10px] text-slate-400">
              C_txt <strong className="text-amber-300">{Math.round(nlp.c_txt * 100)}%</strong>
            </span>
          </div>

          {nlp.extracted_tags?.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-1">
              {nlp.extracted_tags.map((tag) => (
                <span
                  key={tag}
                  className="rounded-md border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 text-[10px] font-semibold text-amber-200"
                >
                  {tag}
                </span>
              ))}
            </div>
          )}

          <div className="mt-2.5 space-y-2">
            {nlp.top_evidence_quotes?.length > 0 ? (
              nlp.top_evidence_quotes.map((q) => {
                const cs = CRED_STYLE[q.credibility] || CRED_STYLE.unverified_social;
                return (
                  <div
                    key={q.report_id}
                    className={`rounded-lg border p-2.5 ${
                      q.is_custom
                        ? 'border-cyan-500/50 bg-cyan-500/10'
                        : 'border-slate-800 bg-slate-900/70'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1">
                      <div className="flex items-center gap-1.5">
                        <span className={`rounded border px-1.5 py-0.5 text-[9px] font-bold ${cs.cls}`}>
                          {cs.label}
                        </span>
                        <span className="text-[10px] font-medium text-slate-400">{q.source}</span>
                        {q.is_custom && (
                          <span className="rounded bg-cyan-500/25 px-1 py-0.5 font-mono text-[8px] font-bold text-cyan-200">
                            LIVE
                          </span>
                        )}
                      </div>
                      <span className="font-mono text-[10px] font-bold text-amber-300">
                        {q.severity_score.toFixed(0)} · sim {q.similarity_score.toFixed(2)}
                      </span>
                    </div>
                    <p className="mt-1.5 text-[11px] leading-snug text-slate-200">“{q.quote}”</p>
                    <div className="mt-1 flex items-center justify-between text-[9px] text-slate-500">
                      <span>Anchor: {q.matched_anchor}</span>
                      <span>{q.timestamp}</span>
                    </div>
                  </div>
                );
              })
            ) : (
              <p className="text-xs italic text-slate-500">No text reports logged for this zone.</p>
            )}
          </div>
        </section>

        {/* Synthetic reference comparison */}
        <div className="rounded-xl border border-dashed border-emerald-500/35 bg-emerald-500/5 p-2.5 text-[11px] text-slate-300">
          <div className="font-mono text-[10px] font-bold uppercase text-emerald-300">
            Synthetic Demo Benchmark · Rank #{gt.gt_priority_rank} ({gt.gt_damage_class}, sev {gt.gt_severity})
          </div>
          <p className="mt-1 text-slate-400">Reference classes and ranks are scripted demo values.</p>
        </div>
      </div>

      {/* Footer Responder Actions */}
      <div className="border-t border-slate-800/90 bg-slate-950/95 px-3.5 py-2.5">
        <div className="flex items-center justify-between gap-1.5">
          <button
            disabled={busy}
            onClick={() => onAction(zone.zone_id, 'Confirm Priority')}
            className="flex flex-1 items-center justify-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 py-1.5 text-[11px] font-semibold text-cyan-200 transition hover:bg-cyan-500/25 disabled:opacity-50"
          >
            <CheckCircle2 className="h-3.5 w-3.5" />
            Confirm
          </button>
          <button
            disabled={busy}
            onClick={() => onAction(zone.zone_id, 'Mark Verified')}
            className="flex flex-1 items-center justify-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 py-1.5 text-[11px] font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-50"
          >
            <CheckCircle2 className="h-3.5 w-3.5" />
            Verify
          </button>
          <button
            disabled={busy}
            onClick={() => onAction(zone.zone_id, 'Escalate to Field Recon')}
            className="flex flex-1 items-center justify-center gap-1 rounded-lg border border-orange-500/40 bg-orange-500/15 py-1.5 text-[11px] font-semibold text-orange-200 transition hover:bg-orange-500/25 disabled:opacity-50"
          >
            <Siren className="h-3.5 w-3.5" />
            Escalate
          </button>
        </div>
        <button
          onClick={() => onOpenSandbox(zone.zone_id)}
          className="mt-1.5 flex w-full items-center justify-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 py-1.5 text-[11px] font-semibold text-slate-200 transition hover:border-cyan-500/60 hover:text-cyan-300"
        >
          <AlertTriangle className="h-3.5 w-3.5 text-cyan-400" />
          Test Live Image / Report in Sandbox
        </button>
      </div>
    </aside>
  );
}
