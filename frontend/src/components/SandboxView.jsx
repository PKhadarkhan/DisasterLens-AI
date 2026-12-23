import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  FlaskConical,
  Loader2,
  MapPin,
  RotateCcw,
  Sparkles,
  Upload,
} from 'lucide-react';
import { postSandboxAnalyze, postSandboxReset, tileUrl } from '../api';

const PRESETS = [
  {
    label: 'Severe Collapse SOS',
    report:
      'Bridge washed out near this ward, 15 people stranded on rooftops under rising floodwater requiring immediate life-threatening SOS rescue.',
    source: 'District Rescue Control',
    credibility: 'official_responder',
  },
  {
    label: 'Unverified Social Rumor',
    report:
      'OMG heard someone say the entire neighborhood totally collapsed and dozens are trapped under rubble send helicopters now!!',
    source: 'Anonymous Social Post',
    credibility: 'unverified_social',
  },
  {
    label: 'Sub-Canopy Flood Alert',
    report:
      'Confirmed waist-deep flooding inside ground-floor apartments and underpass completely blocked beneath dense tree canopy; residents waiting for boats.',
    source: 'Verified Field Team',
    credibility: 'verified_local',
  },
];

export default function SandboxView({
  scenarioId,
  scenarioName,
  zones,
  initialZoneId,
  onScenarioUpdated,
  onJumpToZone,
}) {
  const [zoneId, setZoneId] = useState(initialZoneId || zones[0]?.zone_id || 'Z11');
  const [reportText, setReportText] = useState('');
  const [source, setSource] = useState('Judge Live Field Input');
  const [credibility, setCredibility] = useState('official_responder');
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [running, setRunning] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const fileInputRef = useRef(null);

  useEffect(() => {
    if (initialZoneId) setZoneId(initialZoneId);
  }, [initialZoneId]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const selectedZone = zones.find((z) => z.zone_id === zoneId) || zones[0];

  const handleFileChange = (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
  };

  const handleRun = async (e) => {
    e.preventDefault();
    setError('');
    if (!file && !reportText.trim()) {
      setError('Upload an aerial/disaster image, enter an incident report, or both.');
      return;
    }
    setRunning(true);
    try {
      const fd = new FormData();
      fd.append('scenario_id', scenarioId);
      fd.append('zone_id', zoneId);
      fd.append('credibility', credibility);
      fd.append('source', source || 'Judge Live Input');
      if (reportText.trim()) fd.append('report_text', reportText.trim());
      if (file) fd.append('image', file);

      const res = await postSandboxAnalyze(fd);
      setResult(res);
      await onScenarioUpdated();
    } catch (err) {
      setError(err.message || 'Live inference failed');
    } finally {
      setRunning(false);
    }
  };

  const handleReset = async () => {
    setResetting(true);
    setError('');
    try {
      await postSandboxReset(scenarioId);
      setResult(null);
      setFile(null);
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        setPreviewUrl(null);
      }
      setReportText('');
      await onScenarioUpdated(true);
    } catch (err) {
      setError(err.message || 'Reset failed');
    } finally {
      setResetting(false);
    }
  };

  return (
    <div className="h-full overflow-y-auto bg-[#060a12] p-4 lg:p-6">
      <div className="mx-auto max-w-6xl space-y-5">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 font-mono text-[11px] font-bold uppercase tracking-wider text-cyan-400">
              <FlaskConical className="h-4 w-4" />
              Live AI Judge Sandbox · Zero Mocking
            </div>
            <h2 className="mt-1 text-2xl font-bold text-slate-50">
              Inject Live Imagery &amp; Emergency Reports
            </h2>
            <p className="text-xs text-slate-400">
              Scenario: <strong className="text-slate-200">{scenarioName}</strong> · Runs real{' '}
              <code className="text-cyan-300">openai/clip-vit-base-patch32</code> +{' '}
              <code className="text-amber-300">all-MiniLM-L6-v2</code> + Fusion live on CPU and updates map rankings.
            </p>
          </div>
          <button
            onClick={handleReset}
            disabled={resetting}
            className="flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:border-amber-500/60 hover:text-amber-300 disabled:opacity-50"
          >
            <RotateCcw className={`h-3.5 w-3.5 ${resetting ? 'animate-spin' : ''}`} />
            Reset Scenario Overrides
          </button>
        </div>

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <form
            onSubmit={handleRun}
            className="space-y-4 rounded-2xl border border-slate-800 bg-[#0b1220]/95 p-5 shadow-2xl"
          >
            <div>
              <label className="mb-1.5 block text-[11px] font-bold uppercase tracking-wider text-slate-300">
                1. Target Geospatial Zone
              </label>
              <select
                value={zoneId}
                onChange={(e) => setZoneId(e.target.value)}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-sm font-medium text-slate-100 outline-none focus:border-cyan-500"
              >
                {zones.map((z) => (
                  <option key={z.zone_id} value={z.zone_id}>
                    {z.zone_id} — {z.name} (Rank #{z.rank}, Score {z.fusion.s_fused.toFixed(1)}, {z.vision.damage_class})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="mb-1.5 block text-[11px] font-bold uppercase tracking-wider text-slate-300">
                2. Upload Aerial / Disaster Photo (Optional)
              </label>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                onChange={handleFileChange}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="flex w-full items-center gap-4 rounded-xl border border-dashed border-slate-700 bg-slate-950/70 p-3 text-left transition hover:border-cyan-500/70 hover:bg-slate-900/70"
              >
                {previewUrl ? (
                  <img
                    src={previewUrl}
                    alt="Upload preview"
                    className="h-20 w-24 rounded-lg border border-slate-700 object-cover"
                  />
                ) : (
                  <div className="flex h-20 w-24 shrink-0 items-center justify-center rounded-lg border border-slate-800 bg-slate-900">
                    <Upload className="h-6 w-6 text-cyan-400" />
                  </div>
                )}
                <div className="min-w-0">
                  <div className="truncate text-xs font-semibold text-slate-100">
                    {file ? file.name : 'Click to upload any PNG/JPG disaster image'}
                  </div>
                  <p className="mt-0.5 text-[11px] text-slate-400">
                    CLIP runs live zero-shot inference &amp; generates a fresh pre/post change heatmap.
                  </p>
                </div>
              </button>
            </div>

            <div>
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                <label className="text-[11px] font-bold uppercase tracking-wider text-slate-300">
                  3. Custom Incident Report Text (Optional)
                </label>
                <div className="flex flex-wrap gap-1">
                  {PRESETS.map((p) => (
                    <button
                      type="button"
                      key={p.label}
                      onClick={() => {
                        setReportText(p.report);
                        setSource(p.source);
                        setCredibility(p.credibility);
                      }}
                      className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] font-semibold text-slate-300 transition hover:border-cyan-500/60 hover:text-cyan-300"
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              </div>
              <textarea
                rows={4}
                value={reportText}
                onChange={(e) => setReportText(e.target.value)}
                placeholder="e.g., Bridge washed out near Ward 4, 15 people stranded on rooftops..."
                className="w-full rounded-xl border border-slate-700 bg-slate-950 p-3 text-xs leading-relaxed text-slate-100 placeholder-slate-500 outline-none focus:border-cyan-500"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-[10px] font-bold uppercase tracking-wider text-slate-400">
                  Source Label
                </label>
                <input
                  type="text"
                  value={source}
                  onChange={(e) => setSource(e.target.value)}
                  className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 outline-none focus:border-cyan-500"
                />
              </div>
              <div>
                <label className="mb-1 block text-[10px] font-bold uppercase tracking-wider text-slate-400">
                  Source Credibility Weight
                </label>
                <select
                  value={credibility}
                  onChange={(e) => setCredibility(e.target.value)}
                  className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 outline-none focus:border-cyan-500"
                >
                  <option value="official_responder">Official Responder (1.00)</option>
                  <option value="verified_local">Verified Local (0.78)</option>
                  <option value="unverified_social">Unverified Social (0.38)</option>
                </select>
              </div>
            </div>

            {error && (
              <div className="rounded-xl border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-300">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={running}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-sky-500 py-3 text-sm font-bold text-slate-950 shadow-[0_0_25px_rgba(6,182,212,0.35)] transition hover:from-cyan-400 hover:to-sky-400 disabled:opacity-60"
            >
              {running ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Running CLIP + MiniLM + Fusion on CPU…
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" />
                  Run Live AI Inference
                </>
              )}
            </button>
          </form>

          <div className="flex flex-col gap-4">
            {result ? (
              <div className="space-y-4 rounded-2xl border border-cyan-500/45 bg-[#0b1220]/95 p-5 shadow-[0_0_40px_rgba(6,182,212,0.12)]">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="font-mono text-[10px] font-bold uppercase tracking-wider text-emerald-400">
                      Live Inference Completed · {result.inference_ms.toFixed(0)} ms
                    </div>
                    <h3 className="text-lg font-bold text-slate-50">
                      {result.zone_id} — {result.zone_name}
                    </h3>
                  </div>
                  <button
                    onClick={() => onJumpToZone(result.zone_id)}
                    className="flex items-center gap-1 rounded-lg border border-cyan-500/50 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25"
                  >
                    <MapPin className="h-3.5 w-3.5" />
                    View on Map
                  </button>
                </div>

                <div className="grid grid-cols-3 gap-2.5">
                  <div className="rounded-xl border border-slate-800 bg-slate-950/90 p-3 text-center">
                    <div className="text-[10px] font-semibold uppercase text-slate-400">Fused Score</div>
                    <div className="mt-1 flex items-center justify-center gap-1.5 font-mono text-sm">
                      <span className="text-slate-400">{result.before.s_fused}</span>
                      <ArrowRight className="h-3 w-3 text-slate-600" />
                      <span className="font-bold text-cyan-300">{result.after.s_fused}</span>
                    </div>
                    <div
                      className={`mt-1 font-mono text-xs font-bold ${
                        result.delta_score > 0
                          ? 'text-red-400'
                          : result.delta_score < 0
                          ? 'text-emerald-400'
                          : 'text-slate-400'
                      }`}
                    >
                      {result.delta_score > 0 ? '+' : ''}
                      {result.delta_score.toFixed(1)} pts
                    </div>
                  </div>

                  <div className="rounded-xl border border-slate-800 bg-slate-950/90 p-3 text-center">
                    <div className="text-[10px] font-semibold uppercase text-slate-400">Priority Rank</div>
                    <div className="mt-1 flex items-center justify-center gap-1.5 font-mono text-sm">
                      <span className="text-slate-400">#{result.before.rank}</span>
                      <ArrowRight className="h-3 w-3 text-slate-600" />
                      <span className="font-bold text-amber-300">#{result.after.rank}</span>
                    </div>
                    <div className="mt-1 font-mono text-xs font-bold text-amber-300">
                      {result.delta_rank > 0
                        ? `▲ ${result.delta_rank} spots`
                        : result.delta_rank < 0
                        ? `▼ ${Math.abs(result.delta_rank)} spots`
                        : 'Unchanged'}
                    </div>
                  </div>

                  <div className="rounded-xl border border-slate-800 bg-slate-950/90 p-3 text-center">
                    <div className="text-[10px] font-semibold uppercase text-slate-400">Confidence</div>
                    <div className="mt-1 flex items-center justify-center gap-1.5 font-mono text-sm">
                      <span className="text-slate-400">{Math.round(result.before.confidence * 100)}%</span>
                      <ArrowRight className="h-3 w-3 text-slate-600" />
                      <span className="font-bold text-emerald-300">
                        {Math.round(result.after.confidence * 100)}%
                      </span>
                    </div>
                    <div className="mt-1 font-mono text-[10px] font-bold text-orange-300">
                      {result.new_conflict_flag}
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <div className="overflow-hidden rounded-xl border border-slate-800 bg-black">
                    <img
                      src={tileUrl(result.zone.vision.post_tile_url)}
                      alt="Updated post tile"
                      className="h-40 w-full object-cover"
                    />
                    <div className="bg-slate-950 px-2 py-1 font-mono text-[10px] text-sky-300">
                      CLIP: {result.after.damage_class} ({result.after.s_img})
                    </div>
                  </div>
                  <div className="overflow-hidden rounded-xl border border-slate-800 bg-black">
                    <img
                      src={tileUrl(result.zone.vision.heatmap_url)}
                      alt="Updated change heatmap"
                      className="h-40 w-full object-cover"
                    />
                    <div className="bg-slate-950 px-2 py-1 font-mono text-[10px] text-amber-300">
                      Change Heatmap ({Math.round(result.zone.vision.change_index * 100)}%)
                    </div>
                  </div>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/90 p-3">
                  <div className="font-mono text-[10px] font-bold uppercase text-cyan-300">
                    Updated AI Fusion &amp; Conflict Rationale
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-slate-200">
                    {result.zone.fusion.ai_rationale}
                  </p>
                </div>
              </div>
            ) : (
              selectedZone && (
                <div className="space-y-4 rounded-2xl border border-slate-800 bg-[#0b1220]/90 p-5">
                  <div>
                    <div className="font-mono text-[10px] font-bold uppercase tracking-wider text-slate-400">
                      Selected Baseline Zone
                    </div>
                    <h3 className="text-lg font-bold text-slate-100">
                      {selectedZone.zone_id} — {selectedZone.name}
                    </h3>
                  </div>

                  <div className="grid grid-cols-3 gap-2 font-mono text-xs">
                    <div className="rounded-xl border border-slate-800 bg-slate-950 p-2.5">
                      <div className="text-[10px] text-slate-400">Rank</div>
                      <div className="text-lg font-bold text-slate-50">#{selectedZone.rank}</div>
                    </div>
                    <div className="rounded-xl border border-slate-800 bg-slate-950 p-2.5">
                      <div className="text-[10px] text-slate-400">Fused</div>
                      <div className="text-lg font-bold text-cyan-300">
                        {selectedZone.fusion.s_fused.toFixed(1)}
                      </div>
                    </div>
                    <div className="rounded-xl border border-slate-800 bg-slate-950 p-2.5">
                      <div className="text-[10px] text-slate-400">Conf</div>
                      <div className="text-lg font-bold text-emerald-300">
                        {Math.round(selectedZone.fusion.confidence * 100)}%
                      </div>
                    </div>
                  </div>

                  <div className="overflow-hidden rounded-xl border border-slate-800 bg-black">
                    <img
                      src={tileUrl(selectedZone.vision.post_tile_url)}
                      alt={selectedZone.name}
                      className="h-48 w-full object-cover"
                    />
                  </div>

                  <p className="text-xs leading-relaxed text-slate-400">
                    <strong className="text-slate-200">Pro tip for judges:</strong> Pick an intact high-ground zone like{' '}
                    <span className="font-mono text-cyan-300">Z11</span> or <span className="font-mono text-cyan-300">Z18</span> and click{' '}
                    <span className="text-slate-200">&ldquo;Unverified Social Rumor&rdquo;</span> to watch the Rumor Guard trigger live, or upload any real flood/collapse photo from your laptop!
                  </p>
                </div>
              )
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
