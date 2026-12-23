import React from 'react';
import {
  Award,
  BarChart3,
  CheckCircle2,
  Database,
  Info,
  ShieldAlert,
  TrendingUp,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

export default function EvaluationView({ evaluation, loading, onInspectZone }) {
  if (loading && !evaluation) {
    return (
      <div className="flex h-full items-center justify-center text-sm text-slate-400">
        Calculating demo metrics with synthetic labels…
      </div>
    );
  }
  if (!evaluation) {
    return (
      <div className="flex h-full items-center justify-center text-sm text-slate-400">
        No evaluation data available.
      </div>
    );
  }

  const mm = evaluation.metrics[0];
  const vis = evaluation.metrics[1];
  const txt = evaluation.metrics[2];

  const chartData = [
    {
      metric: 'Precision',
      Multimodal: mm.precision,
      'Vision-Only': vis.precision,
      'Text-Only': txt.precision,
    },
    {
      metric: 'Recall',
      Multimodal: mm.recall,
      'Vision-Only': vis.recall,
      'Text-Only': txt.recall,
    },
    {
      metric: 'F1-Score',
      Multimodal: mm.f1,
      'Vision-Only': vis.f1,
      'Text-Only': txt.f1,
    },
    {
      metric: 'Spearman ρ',
      Multimodal: Math.max(0, mm.spearman_rho),
      'Vision-Only': Math.max(0, vis.spearman_rho),
      'Text-Only': Math.max(0, txt.spearman_rho),
    },
    {
      metric: 'NDCG@10',
      Multimodal: mm.ndcg_at_10,
      'Vision-Only': vis.ndcg_at_10,
      'Text-Only': txt.ndcg_at_10,
    },
  ];

  const f1DeltaVis = ((mm.f1 - vis.f1) * 100).toFixed(1);
  const f1DeltaTxt = ((mm.f1 - txt.f1) * 100).toFixed(1);

  return (
    <div className="h-full overflow-y-auto bg-[#060a12] p-4 lg:p-6">
      <div className="mx-auto max-w-7xl space-y-5">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 font-mono text-[11px] font-bold uppercase tracking-wider text-cyan-400">
              <BarChart3 className="h-4 w-4" />
              Synthetic demo evaluation &amp; single-modality comparison
            </div>
            <h2 className="mt-1 text-2xl font-bold text-slate-50">{evaluation.scenario_name}</h2>
            <p className="text-xs text-slate-400">
              High-priority threshold: <strong className="font-mono text-slate-200">{evaluation.threshold_high_priority}</strong> ·
              Every score below is computed live from real CLIP-ViT-B/32 &amp; MiniLM-L6-v2 outputs.
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {evaluation.models_used.map((m) => (
              <span
                key={m}
                className="rounded-lg border border-slate-800 bg-slate-900/90 px-2.5 py-1 font-mono text-[10px] text-slate-300"
              >
                {m}
              </span>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <div className="rounded-2xl border border-cyan-500/35 bg-gradient-to-br from-cyan-500/12 to-slate-950 p-4">
            <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
              Multimodal F1
              <Award className="h-4 w-4" />
            </div>
            <div className="mt-1 font-mono text-3xl font-extrabold tabular-nums text-slate-50">
              {mm.f1.toFixed(3)}
            </div>
            <div className="mt-1 font-mono text-[10px] text-emerald-300">
              {Number(f1DeltaVis) >= 0 ? `+${f1DeltaVis}` : f1DeltaVis} pts vs Vision ·{' '}
              {Number(f1DeltaTxt) >= 0 ? `+${f1DeltaTxt}` : f1DeltaTxt} pts vs Text
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-950/90 p-4">
            <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Spearman&apos;s ρ
              <TrendingUp className="h-4 w-4 text-sky-400" />
            </div>
            <div className="mt-1 font-mono text-3xl font-extrabold tabular-nums text-sky-300">
              {mm.spearman_rho.toFixed(3)}
            </div>
            <div className="mt-1 font-mono text-[10px] text-slate-400">
              Vision {vis.spearman_rho.toFixed(2)} · Text {txt.spearman_rho.toFixed(2)}
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-950/90 p-4">
            <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              NDCG@10
              <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            </div>
            <div className="mt-1 font-mono text-3xl font-extrabold tabular-nums text-emerald-300">
              {mm.ndcg_at_10.toFixed(3)}
            </div>
            <div className="mt-1 font-mono text-[10px] text-slate-400">
              Vision {vis.ndcg_at_10.toFixed(2)} · Text {txt.ndcg_at_10.toFixed(2)}
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-950/90 p-4">
            <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Severity MAE
              <Info className="h-4 w-4 text-amber-400" />
            </div>
            <div className="mt-1 font-mono text-3xl font-extrabold tabular-nums text-amber-300">
              {mm.mean_abs_error.toFixed(1)}
            </div>
            <div className="mt-1 font-mono text-[10px] text-slate-400">
              Vision {vis.mean_abs_error.toFixed(1)} · Text {txt.mean_abs_error.toFixed(1)}
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          <div className="rounded-2xl border border-slate-800 bg-[#0b1220]/90 p-4 lg:col-span-2">
            <h3 className="text-sm font-bold text-slate-100">
              Multimodal Fusion vs Single-Modality Baselines
            </h3>
            <p className="text-[11px] text-slate-400">
              Compared across 18 simulated zones using scripted priority labels
            </p>
            <div className="mt-4 h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 10, right: 16, left: 0, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="metric" stroke="#94a3b8" fontSize={12} />
                  <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: 10,
                      fontSize: 12,
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="Multimodal" fill="#22d3ee" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="Vision-Only" fill="#64748b" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="Text-Only" fill="#f59e0b" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="flex flex-col rounded-2xl border border-slate-800 bg-[#0b1220]/90 p-4">
            <h3 className="flex items-center gap-1.5 text-sm font-bold text-emerald-300">
              <Award className="h-4 w-4" />
              Where Multimodal AI Beats Baselines
            </h3>
            <div className="mt-3 flex-1 space-y-2">
              {evaluation.key_wins.map((w, idx) => (
                <div
                  key={idx}
                  className="rounded-xl border border-emerald-500/25 bg-emerald-500/5 p-2.5 text-[11px] leading-relaxed text-slate-200"
                >
                  {w}
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="overflow-hidden rounded-2xl border border-slate-800 bg-[#0b1220]/90">
          <div className="border-b border-slate-800 px-4 py-3">
            <h3 className="text-sm font-bold text-slate-100">Zone-Level Ablation Audit Table</h3>
            <p className="text-[11px] text-slate-400">Click any zone row to jump to its inspector on the Live Map</p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-950/90 font-mono text-[10px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="px-3 py-2.5">Demo Rank</th>
                  <th className="px-3 py-2.5">Zone</th>
                  <th className="px-3 py-2.5">Demo Sev</th>
                  <th className="px-3 py-2.5">Multimodal</th>
                  <th className="px-3 py-2.5">Vision-Only</th>
                  <th className="px-3 py-2.5">Text-Only</th>
                  <th className="px-3 py-2.5">Conflict Flag</th>
                  <th className="px-3 py-2.5">Audit Note</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {evaluation.zone_rows.map((r) => (
                  <tr
                    key={r.zone_id}
                    onClick={() => onInspectZone(r.zone_id)}
                    className="cursor-pointer transition hover:bg-slate-800/45"
                  >
                    <td className="px-3 py-2 font-mono font-bold text-emerald-300">
                      #{r.gt_rank}
                    </td>
                    <td className="px-3 py-2">
                      <span className="font-mono font-bold text-cyan-300">{r.zone_id}</span>{' '}
                      <span className="text-slate-200">{r.name}</span>
                    </td>
                    <td className="px-3 py-2 font-mono tabular-nums text-slate-200">
                      {r.gt_severity.toFixed(0)}
                      {r.gt_high_priority && (
                        <span className="ml-1.5 rounded bg-red-500/20 px-1 py-0.5 text-[9px] font-bold text-red-300">
                          HIGH
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2 font-mono tabular-nums">
                      <span className="font-bold text-cyan-300">{r.multimodal_score.toFixed(1)}</span>{' '}
                      <span className="text-[10px] text-slate-400">(#{r.multimodal_rank})</span>
                    </td>
                    <td className="px-3 py-2 font-mono tabular-nums">
                      <span className="text-slate-300">{r.vision_score.toFixed(1)}</span>{' '}
                      <span className="text-[10px] text-slate-500">(#{r.vision_rank})</span>
                    </td>
                    <td className="px-3 py-2 font-mono tabular-nums">
                      <span className="text-amber-300">{r.text_score.toFixed(1)}</span>{' '}
                      <span className="text-[10px] text-slate-500">(#{r.text_rank})</span>
                    </td>
                    <td className="px-3 py-2">
                      {r.conflict_flag !== 'NONE' ? (
                        <span className="rounded border border-orange-500/40 bg-orange-500/15 px-1.5 py-0.5 font-mono text-[9px] font-bold text-orange-300">
                          {r.conflict_flag}
                        </span>
                      ) : (
                        <span className="font-mono text-[10px] text-slate-500">—</span>
                      )}
                    </td>
                    <td className="px-3 py-2 text-[11px] text-slate-300">
                      {r.multimodal_advantage}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="rounded-2xl border border-slate-800 bg-[#0b1220]/90 p-4">
            <h3 className="flex items-center gap-2 text-sm font-bold text-amber-300">
              <ShieldAlert className="h-4 w-4" />
              Model Assumptions &amp; Limitations
            </h3>
            <ul className="mt-3 space-y-2 text-xs leading-relaxed text-slate-300">
              {evaluation.limitations.map((lim, i) => (
                <li key={i} className="flex gap-2">
                  <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-400" />
                  <span>{lim}</span>
                </li>
              ))}
            </ul>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-[#0b1220]/90 p-4">
            <h3 className="flex items-center gap-2 text-sm font-bold text-cyan-300">
              <Database className="h-4 w-4" />
              Data Sources &amp; Live Models
            </h3>
            <ul className="mt-3 space-y-2 text-xs leading-relaxed text-slate-300">
              {evaluation.data_sources.map((src, i) => (
                <li key={i} className="flex gap-2">
                  <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-400" />
                  <span>{src}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}
