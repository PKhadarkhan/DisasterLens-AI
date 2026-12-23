import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  fetchEvaluation,
  fetchScenarios,
  fetchZones,
  postZoneAction,
} from './api';
import CommandBar from './components/CommandBar';
import EvaluationView from './components/EvaluationView';
import FloatingControls from './components/FloatingControls';
import MapView from './components/MapView';
import ReconQueue from './components/ReconQueue';
import SandboxView from './components/SandboxView';
import ZoneInspector from './components/ZoneInspector';

export default function App() {
  const [scenarios, setScenarios] = useState([]);
  const [activeScenario, setActiveScenario] = useState('cyclone_landfall');
  const [activeTab, setActiveTab] = useState('map');
  const [zonesPayload, setZonesPayload] = useState(null);
  const [evaluation, setEvaluation] = useState(null);
  const [loadingZones, setLoadingZones] = useState(true);
  const [loadingEval, setLoadingEval] = useState(false);
  const [error, setError] = useState('');

  const [selectedZoneId, setSelectedZoneId] = useState(null);
  const [sandboxZoneId, setSandboxZoneId] = useState('Z11');
  const [reconCollapsed, setReconCollapsed] = useState(false);
  const [minConfidence, setMinConfidence] = useState(0);
  const [layers, setLayers] = useState({ ai: true, gt: true, conflicts: true });
  const [busyZoneId, setBusyZoneId] = useState(null);
  const [toast, setToast] = useState(null);
  const [focusTrigger, setFocusTrigger] = useState(null);

  const showToast = useCallback((msg, tone = 'info') => {
    setToast({ msg, tone });
    window.clearTimeout(window.__dlToastTimer);
    window.__dlToastTimer = window.setTimeout(() => setToast(null), 3200);
  }, []);

  const loadZones = useCallback(
    async (scenarioId, refresh = false) => {
      setLoadingZones(true);
      setError('');
      try {
        const data = await fetchZones(scenarioId, refresh);
        setZonesPayload(data);
        return data;
      } catch (err) {
        setError(err.message || 'Failed to connect to DisasterLens AI backend');
        return null;
      } finally {
        setLoadingZones(false);
      }
    },
    []
  );

  const loadEval = useCallback(async (scenarioId) => {
    setLoadingEval(true);
    try {
      const data = await fetchEvaluation(scenarioId);
      setEvaluation(data);
    } catch (err) {
      showToast(`Eval error: ${err.message}`, 'error');
    } finally {
      setLoadingEval(false);
    }
  }, [showToast]);

  useEffect(() => {
    (async () => {
      try {
        const list = await fetchScenarios();
        setScenarios(list);
      } catch (err) {
        setError(err.message || 'Backend unreachable on startup');
      }
      await loadZones('cyclone_landfall', false);
    })();
  }, [loadZones]);

  useEffect(() => {
    if (activeTab === 'eval') {
      loadEval(activeScenario);
    }
  }, [activeTab, activeScenario, loadEval]);

  const handleSelectScenario = async (scenarioId) => {
    setActiveScenario(scenarioId);
    setSelectedZoneId(null);
    setFocusTrigger(null);
    setEvaluation(null);
    await loadZones(scenarioId, false);
    if (activeTab === 'eval') await loadEval(scenarioId);
  };

  const handleAction = async (zoneId, action) => {
    setBusyZoneId(zoneId);
    try {
      const res = await postZoneAction(zoneId, activeScenario, action);
      setZonesPayload((prev) => {
        if (!prev) return prev;
        const nextZones = prev.zones.map((z) =>
          z.zone_id === zoneId
            ? {
                ...z,
                responder_status: res.status,
                last_action_at: res.updated_at,
              }
            : z
        );
        return { ...prev, zones: nextZones };
      });
      showToast(`${zoneId}: ${action} saved to SQLite`, 'success');
    } catch (err) {
      showToast(`Action failed: ${err.message}`, 'error');
    } finally {
      setBusyZoneId(null);
    }
  };

  const handleInspect = (zoneId) => {
    setSelectedZoneId(zoneId);
    setFocusTrigger({ zoneId, ts: Date.now() });
    if (activeTab !== 'map') setActiveTab('map');
  };

  const handleOpenSandbox = (zoneId) => {
    setSandboxZoneId(zoneId);
    setActiveTab('sandbox');
  };

  const handleToggleLayer = (key) => {
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const zones = useMemo(() => zonesPayload?.zones || [], [zonesPayload]);
  const selectedZone = useMemo(
    () => zones.find((z) => z.zone_id === selectedZoneId) || null,
    [zones, selectedZoneId]
  );
  const visibleCount = useMemo(
    () => zones.filter((z) => z.fusion.confidence >= minConfidence).length,
    [zones, minConfidence]
  );

  const activeScenarioObj = scenarios.find((s) => s.id === activeScenario);

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#060a12] text-slate-100">
      <CommandBar
        scenarios={scenarios}
        activeScenario={activeScenario}
        onSelectScenario={handleSelectScenario}
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        summary={zonesPayload?.summary}
        modelsStatus={zonesPayload?.models_status}
        minConfidence={minConfidence}
        loading={loadingZones}
        onRefresh={() => loadZones(activeScenario, true)}
        inferenceMs={zonesPayload?.inference_ms}
      />

      {error && (
        <div className="flex items-center justify-between border-b border-red-500/40 bg-red-950/70 px-4 py-2 text-xs text-red-200">
          <span>
            <strong>Backend Connection Warning:</strong> {error} (Ensure FastAPI is running on{' '}
            <code className="text-red-100">http://127.0.0.1:8000</code>)
          </span>
          <button
            onClick={() => loadZones(activeScenario, false)}
            className="rounded border border-red-400/50 px-2 py-0.5 text-[11px] font-semibold hover:bg-red-500/20"
          >
            Retry
          </button>
        </div>
      )}

      <main className="relative flex-1 overflow-hidden">
        {activeTab === 'map' && (
          <>
            <MapView
              zones={zones}
              scenarioCenter={zonesPayload?.scenario?.center || activeScenarioObj?.center}
              scenarioZoom={zonesPayload?.scenario?.zoom || activeScenarioObj?.zoom}
              selectedZoneId={selectedZoneId}
              onSelectZone={(zid) => setSelectedZoneId(zid)}
              minConfidence={minConfidence}
              layers={layers}
              focusTrigger={focusTrigger}
            />

            <ReconQueue
              zones={zones}
              collapsed={reconCollapsed}
              onToggle={() => setReconCollapsed((c) => !c)}
              selectedZoneId={selectedZoneId}
              onInspect={handleInspect}
              onAction={handleAction}
              busyZoneId={busyZoneId}
            />

            <FloatingControls
              minConfidence={minConfidence}
              onChangeConfidence={setMinConfidence}
              layers={layers}
              onToggleLayer={handleToggleLayer}
              visibleCount={visibleCount}
              totalCount={zones.length}
            />

            {selectedZone && (
              <ZoneInspector
                zone={selectedZone}
                onClose={() => setSelectedZoneId(null)}
                onAction={handleAction}
                busy={busyZoneId === selectedZone.zone_id}
                onOpenSandbox={handleOpenSandbox}
              />
            )}

            {loadingZones && !zonesPayload && (
              <div className="pointer-events-none absolute inset-0 z-50 flex items-center justify-center bg-[#060a12]/70 backdrop-blur-sm">
                <div className="rounded-2xl border border-cyan-500/40 bg-[#0b1220] px-6 py-4 text-center shadow-2xl">
                  <div className="mx-auto h-6 w-6 animate-spin rounded-full border-2 border-cyan-400 border-t-transparent" />
                  <p className="mt-2 font-mono text-xs font-semibold text-cyan-200">
                    Running Live CLIP-ViT-B/32 + MiniLM-L6 Inference…
                  </p>
                </div>
              </div>
            )}
          </>
        )}

        {activeTab === 'eval' && (
          <EvaluationView
            evaluation={evaluation}
            loading={loadingEval}
            onInspectZone={handleInspect}
          />
        )}

        {activeTab === 'sandbox' && (
          <SandboxView
            scenarioId={activeScenario}
            scenarioName={activeScenarioObj?.name || activeScenario}
            zones={zones}
            initialZoneId={sandboxZoneId}
            onScenarioUpdated={async (force = false) => {
              await loadZones(activeScenario, force);
              if (evaluation) await loadEval(activeScenario);
            }}
            onJumpToZone={handleInspect}
          />
        )}

        {toast && (
          <div
            className={`fixed bottom-4 right-4 z-50 rounded-xl border px-3.5 py-2 text-xs font-semibold shadow-2xl backdrop-blur-md ${
              toast.tone === 'error'
                ? 'border-red-500/50 bg-red-950/90 text-red-200'
                : 'border-emerald-500/50 bg-emerald-950/90 text-emerald-200'
            }`}
          >
            {toast.msg}
          </div>
        )}
      </main>
    </div>
  );
}
