import React, { useEffect, useMemo, useState } from 'react';
import {
  CheckCircle2,
  Download,
  FileCode2,
  FileWarning,
  Menu,
  ShieldCheck,
  SlidersHorizontal,
  Upload,
  X,
} from 'lucide-react';
import appPyRaw from '../app.py?raw';
import genPyRaw from '../generate_sample_csv.py?raw';
import readmeRaw from '../README.md?raw';
import reqTxtRaw from '../requirements.txt?raw';
import {
  buildEvidenceCases,
  computeMilestoneRetention,
  runEarlyExitModels,
} from './engine/analyticsEngine';
import {
  generateSyntheticDataset,
  parseCsvText,
  parseIsoDateMs,
  REQUIRED_COLUMNS,
  toCsvString,
  validateAndPrepareRecords,
} from './engine/syntheticAndValidation';
import {
  downloadTextFile,
  ExecutiveDashboardTab,
  RetentionTab,
  RiskPredictorTab,
  RootCauseTab,
  ScorecardTab,
  SlaComplianceTab,
} from './components/TabsAnalytics';
import {
  ActionTrackerTab,
  EvidenceVerificationTab,
  ManagerCheckinTab,
  ResearchReportTab,
  ResponsibleAiTab,
} from './components/TabsGovernance';
import type {
  ActionTrackerItem,
  AuditTrailEntry,
  EmployeeRecord,
  ScorecardWeights,
  SnapshotKey,
  VerificationDecision,
} from './types/hr';

const TAB_LIST = [
  'Executive Dashboard',
  'Employee Onboarding Scorecard',
  'Retention Analytics',
  'Early-Exit Risk Predictor',
  'Root Cause Analysis',
  'SLA Compliance',
  'Manager Check-In Guide',
  'Evidence Verification Chain',
  'AI Verification & Responsible AI',
  'HR Action Tracker',
  'Capstone Research Report',
] as const;

type TabName = (typeof TAB_LIST)[number];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabName>('Executive Dashboard');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [showDeliverables, setShowDeliverables] = useState(false);
  const [showContextNote, setShowContextNote] = useState(false);

  // Mode A vs Mode B state
  const [dataMode, setDataMode] = useState<'synthetic' | 'upload'>('synthetic');
  const [referenceDate, setReferenceDate] = useState<string>('2026-12-13');
  const [seed, setSeed] = useState<number>(42);
  const [minGroupSize, setMinGroupSize] = useState<number>(5);
  const [replacementCostInr, setReplacementCostInr] = useState<number>(185000);

  const [uploadedRows, setUploadedRows] = useState<Record<string, unknown>[]>([]);
  const [uploadedHeaders, setUploadedHeaders] = useState<string[] | null>(null);
  const [uploadedFilename, setUploadedFilename] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  // Global dashboard filters
  const [selectedDepts, setSelectedDepts] = useState<string[]>([]);
  const [selectedCohorts, setSelectedCohorts] = useState<string[]>([]);
  const [selectedStatuses, setSelectedStatuses] = useState<string[]>([]);
  const [dateFrom, setDateFrom] = useState<string>('');
  const [dateTo, setDateTo] = useState<string>('');

  // Scorecard weights
  const [weights, setWeights] = useState<ScorecardWeights>({
    preBoarding: 15,
    itSetup: 15,
    buddy: 10,
    day15: 10,
    day30: 15,
    day60: 10,
    day90: 10,
    feedbackGoal: 15,
  });

  // ML Snapshot selection
  const [mlSnapshot, setMlSnapshot] = useState<SnapshotKey>('day30');

  // Verification & Action Tracker persistent session state
  const [verifications, setVerifications] = useState<Record<string, VerificationDecision>>({});
  const [auditTrail, setAuditTrail] = useState<AuditTrailEntry[]>([]);
  const [actions, setActions] = useState<ActionTrackerItem[]>([]);
  const [showQualityPanel, setShowQualityPanel] = useState<boolean>(false);

  const syntheticRows = useMemo(
    () => generateSyntheticDataset(150, seed, referenceDate),
    [seed, referenceDate]
  );

  const activeRawRows: Record<string, unknown>[] =
    dataMode === 'synthetic'
      ? (syntheticRows as unknown as Record<string, unknown>[])
      : uploadedRows;

  const activeHeaders =
    dataMode === 'synthetic' ? (REQUIRED_COLUMNS as string[]) : uploadedHeaders;

  const { prepared, qualityReport } = useMemo(
    () => validateAndPrepareRecords(activeRawRows, activeHeaders, referenceDate, weights),
    [activeRawRows, activeHeaders, referenceDate, weights]
  );

  // Reset filter bounds when dataset changes
  const allDepts = useMemo(
    () => Array.from(new Set(prepared.map((r) => r.Department).filter(Boolean))).sort(),
    [prepared]
  );
  const allCohorts = useMemo(
    () =>
      Array.from(new Set(prepared.map((r) => r.hireCohort).filter((c) => c && c !== 'Unknown'))).sort(),
    [prepared]
  );
  const allStatuses = useMemo(
    () =>
      Array.from(
        new Set(prepared.map((r) => r.Current_Employment_Status).filter(Boolean))
      ).sort(),
    [prepared]
  );

  useEffect(() => {
    setSelectedDepts(allDepts);
    setSelectedCohorts(allCohorts);
    setSelectedStatuses(allStatuses);
    const dates = prepared.map((p) => p.Hire_Date).filter(Boolean).sort();
    setDateFrom(dates[0] ?? '');
    setDateTo(dates[dates.length - 1] ?? '');
  }, [allDepts, allCohorts, allStatuses, prepared]);

  const filteredRows = useMemo(() => {
    const fromMs = dateFrom ? parseIsoDateMs(dateFrom) : null;
    const toMs = dateTo ? parseIsoDateMs(dateTo) : null;
    return prepared.filter((r) => {
      if (selectedDepts.length > 0 && !selectedDepts.includes(r.Department)) return false;
      if (selectedCohorts.length > 0 && !selectedCohorts.includes(r.hireCohort)) return false;
      if (selectedStatuses.length > 0 && !selectedStatuses.includes(r.Current_Employment_Status))
        return false;
      if (fromMs !== null && r.hireDateMs !== null && r.hireDateMs < fromMs) return false;
      if (toMs !== null && r.hireDateMs !== null && r.hireDateMs > toMs) return false;
      return true;
    });
  }, [prepared, selectedDepts, selectedCohorts, selectedStatuses, dateFrom, dateTo]);

  const ret30 = useMemo(() => computeMilestoneRetention(filteredRows, 30), [filteredRows]);
  const ret60 = useMemo(() => computeMilestoneRetention(filteredRows, 60), [filteredRows]);
  const ret90 = useMemo(() => computeMilestoneRetention(filteredRows, 90), [filteredRows]);
  const evidenceCases = useMemo(() => buildEvidenceCases(filteredRows), [filteredRows]);
  const mlDay30 = useMemo(() => runEarlyExitModels(filteredRows, 'day30', seed), [filteredRows, seed]);
  const mlSelected = useMemo(
    () => runEarlyExitModels(filteredRows, mlSnapshot, seed),
    [filteredRows, mlSnapshot, seed]
  );

  // Populate action tracker initially from evidence cases
  useEffect(() => {
    if (actions.length === 0 && evidenceCases.length > 0) {
      const refMs = parseIsoDateMs(referenceDate) ?? Date.UTC(2026, 2, 31);
      const dayMs = 86400000;
      setActions(
        evidenceCases.map((c, idx) => {
          const d = new Date(refMs + (30 + idx * 7) * dayMs);
          return {
            actionId: `ACT-${String(idx + 1).padStart(2, '0')}`,
            evidenceId: c.id,
            identifiedIssue: c.title,
            supportingEvidence: `Affected: ${c.affectedN}/${c.cohortN} (${c.affectedPct}%)`,
            recommendedIntervention: c.recommendedAction,
            priority: c.priority,
            responsibleOwner: c.owner,
            suggestedDeadline: d.toISOString().slice(0, 10),
            actionStatus: 'Proposed',
            expectedOutcome: c.expectedOutcome,
            postInterventionMeasurement: c.postMeasure,
          };
        })
      );
    }
  }, [actions.length, evidenceCases, referenceDate]);

  const loadCsvContent = (text: string, filename: string) => {
    try {
      const parsed = parseCsvText(text);
      if (parsed.headers.length === 0) {
        setUploadError('Uploaded CSV appears empty or missing header row.');
        setUploadedRows([]);
        setUploadedHeaders([]);
        return;
      }
      setUploadedFilename(filename);
      setUploadedHeaders(parsed.headers);
      setUploadedRows(parsed.rows);
      // Auto-adjust observation reference date if uploaded dates exceed current referenceDate
      let maxMs = parseIsoDateMs(referenceDate) ?? Date.UTC(2026, 11, 13);
      for (const r of parsed.rows) {
        const hm = parseIsoDateMs(r.Hire_Date);
        const em = parseIsoDateMs(r.Exit_Date);
        if (hm !== null && hm > maxMs) maxMs = hm;
        if (em !== null && em > maxMs) maxMs = em;
      }
      setReferenceDate(new Date(maxMs).toISOString().slice(0, 10));
      setShowQualityPanel(true);
    } catch (err) {
      setUploadError(`Failed to parse CSV: ${String(err)}`);
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadError(null);
    const reader = new FileReader();
    reader.onload = () => loadCsvContent(String(reader.result ?? ''), file.name);
    reader.readAsText(file);
  };

  const handleLoadAttachedTestCsv = async () => {
    setUploadError(null);
    try {
      const res = await fetch('/assets/aistudio/HR11_onboarding_test_dataset_2db17d79.csv');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const text = await res.text();
      setDataMode('upload');
      loadCsvContent(text, 'HR11_onboarding_test_dataset_2db17d79.csv');
    } catch (err) {
      setUploadError(`Could not load attached test CSV: ${String(err)}`);
    }
  };

  const handleSaveVerification = (id: string, dec: VerificationDecision) => {
    setVerifications((prev) => ({ ...prev, [id]: dec }));
    setAuditTrail((prev) => [
      {
        timestamp: dec.updatedAt ?? new Date().toISOString().slice(0, 19).replace('T', ' '),
        findingId: id,
        decision: dec.status,
        reviewer: dec.reviewer,
        evidenceRef: dec.evidenceRef,
        notes: dec.comment,
      },
      ...prev,
    ]);
  };

  const toggleMulti = (
    list: string[],
    setter: React.Dispatch<React.SetStateAction<string[]>>,
    val: string
  ) => {
    setter(list.includes(val) ? list.filter((x) => x !== val) : [...list, val]);
  };

  const downloadSampleCsv = () => {
    const csv = toCsvString(
      REQUIRED_COLUMNS as string[],
      syntheticRows as unknown as Record<string, unknown>[]
    );
    downloadTextFile(`hr11_sample_synthetic_seed_${seed}.csv`, csv);
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* TOP BAR CONTRACT: 3 Zones (Wordmark — Nav Links — 1 Primary Action) */}
      <header className="sticky top-0 z-30 bg-white border-b border-slate-200 px-4 lg:px-6 h-14 flex items-center justify-between gap-8">
        <div className="flex items-center gap-3 shrink-0">
          <button
            onClick={() => setSidebarOpen((p) => !p)}
            className="lg:hidden p-1.5 rounded border border-slate-200 text-slate-700"
            aria-label="Toggle controls"
          >
            <Menu className="w-4 h-4" />
          </button>
          <span className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0">
            Onboard360
          </span>
        </div>

        <nav className="hidden xl:flex items-center gap-6 text-sm font-medium text-slate-600">
          <button
            onClick={() => setActiveTab('Executive Dashboard')}
            className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Overview
          </button>
          <button
            onClick={() => setActiveTab('Retention Analytics')}
            className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Retention
          </button>
          <button
            onClick={() => setActiveTab('Early-Exit Risk Predictor')}
            className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Risk Model
          </button>
          <button
            onClick={() => setActiveTab('Evidence Verification Chain')}
            className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Verification
          </button>
          <button
            onClick={() => setActiveTab('Capstone Research Report')}
            className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Report
          </button>
        </nav>

        <div className="shrink-0">
          <button
            onClick={() => setShowDeliverables(true)}
            className="px-4 py-2 text-xs font-medium text-white bg-[#0f4c81] rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Streamlit Code &amp; Files
          </button>
        </div>
      </header>

      <div className="flex-1 flex relative">
        {/* SIDEBAR CONTROLS (272px) */}
        <aside
          className={`${
            sidebarOpen ? 'fixed inset-y-0 left-0 z-40 block' : 'hidden'
          } lg:block w-[272px] shrink-0 bg-white border-r border-slate-200 p-4 overflow-y-auto space-y-5`}
        >
          <div className="flex items-center justify-between lg:hidden">
            <span className="text-sm font-semibold text-slate-900">Data &amp; Filters</span>
            <button onClick={() => setSidebarOpen(false)} className="p-1 text-slate-500">
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="space-y-2.5">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-800">
              <SlidersHorizontal className="w-3.5 h-3.5 text-[#0f4c81]" />
              Data Input Mode
            </div>
            <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md">
              <button
                onClick={() => setDataMode('synthetic')}
                className={`py-1.5 text-xs font-medium rounded transition-colors cursor-pointer ${
                  dataMode === 'synthetic'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Mode A: Synthetic
              </button>
              <button
                onClick={() => setDataMode('upload')}
                className={`py-1.5 text-xs font-medium rounded transition-colors cursor-pointer ${
                  dataMode === 'upload'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Mode B: CSV
              </button>
            </div>

            {dataMode === 'synthetic' ? (
              <div className="space-y-2.5 text-xs">
                <p className="text-[11px] text-slate-500 leading-snug">
                  Generates 150 Indian corporate hires (HR, IT, Finance, Sales, Marketing, Operations). Synthetic patterns only.
                </p>
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-[11px] text-slate-600 mb-0.5">Random Seed</label>
                    <input
                      type="number"
                      min={1}
                      max={9999}
                      value={seed}
                      onChange={(e) => setSeed(Math.max(1, Number(e.target.value) || 42))}
                      className="w-full border border-slate-300 rounded px-2 py-1 font-mono-num"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-600 mb-0.5">Ref Date</label>
                    <input
                      type="date"
                      value={referenceDate}
                      onChange={(e) => setReferenceDate(e.target.value)}
                      className="w-full border border-slate-300 rounded px-1.5 py-1 font-mono-num"
                    />
                  </div>
                </div>
                <button
                  onClick={downloadSampleCsv}
                  className="w-full py-1.5 px-3 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download Sample CSV (150)
                </button>
              </div>
            ) : (
              <div className="space-y-2.5 text-xs">
                <label className="block border border-dashed border-slate-300 rounded-md p-3 text-center hover:bg-slate-50 cursor-pointer">
                  <Upload className="w-4 h-4 mx-auto text-slate-500 mb-1" />
                  <span className="text-slate-700 font-medium">
                    {uploadedFilename ? uploadedFilename : 'Choose CSV File'}
                  </span>
                  <input type="file" accept=".csv" onChange={handleFileUpload} className="hidden" />
                </label>
                {uploadError && <p className="text-[11px] text-red-700">{uploadError}</p>}
                <button
                  onClick={handleLoadAttachedTestCsv}
                  className="w-full py-1.5 px-3 text-xs font-medium text-white bg-[#0f4c81] hover:bg-slate-800 rounded cursor-pointer"
                >
                  Load Attached Test CSV (150 rows)
                </button>
                <button
                  onClick={downloadSampleCsv}
                  className="w-full py-1.5 px-3 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded cursor-pointer"
                >
                  Download CSV Template
                </button>
              </div>
            )}
          </div>

          <div className="border-t border-slate-200 pt-4 space-y-2.5 text-xs">
            <div className="font-semibold text-slate-800">Governance &amp; Cost Parameters</div>
            <div>
              <label className="block text-[11px] text-slate-600 mb-0.5">
                Min Reporting Group Size (Confidentiality)
              </label>
              <input
                type="number"
                min={3}
                max={25}
                value={minGroupSize}
                onChange={(e) => setMinGroupSize(Math.max(3, Number(e.target.value) || 5))}
                className="w-full border border-slate-300 rounded px-2 py-1 font-mono-num"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-600 mb-0.5">
                Synthetic Est. Exit Cost (INR)
              </label>
              <input
                type="number"
                min={25000}
                step={5000}
                value={replacementCostInr}
                onChange={(e) => setReplacementCostInr(Math.max(25000, Number(e.target.value) || 185000))}
                className="w-full border border-slate-300 rounded px-2 py-1 font-mono-num"
              />
            </div>
          </div>

          {prepared.length > 0 && (
            <div className="border-t border-slate-200 pt-4 space-y-3 text-xs">
              <div className="font-semibold text-slate-800">Cohort Filters</div>
              <div>
                <div className="text-[11px] text-slate-500 mb-1">Departments</div>
                <div className="space-y-1">
                  {allDepts.map((d) => (
                    <label key={d} className="flex items-center gap-2 cursor-pointer text-slate-700">
                      <input
                        type="checkbox"
                        checked={selectedDepts.includes(d)}
                        onChange={() => toggleMulti(selectedDepts, setSelectedDepts, d)}
                        className="accent-[#0f4c81]"
                      />
                      {d}
                    </label>
                  ))}
                </div>
              </div>

              <div>
                <div className="text-[11px] text-slate-500 mb-1">Employment Status</div>
                <div className="space-y-1">
                  {allStatuses.map((s) => (
                    <label key={s} className="flex items-center gap-2 cursor-pointer text-slate-700">
                      <input
                        type="checkbox"
                        checked={selectedStatuses.includes(s)}
                        onChange={() => toggleMulti(selectedStatuses, setSelectedStatuses, s)}
                        className="accent-[#0f4c81]"
                      />
                      {s}
                    </label>
                  ))}
                </div>
              </div>

              <div>
                <div className="text-[11px] text-slate-500 mb-1">Hiring Cohorts</div>
                <div className="max-h-28 overflow-y-auto space-y-1">
                  {allCohorts.map((c) => (
                    <label key={c} className="flex items-center gap-2 cursor-pointer font-mono-num text-slate-700">
                      <input
                        type="checkbox"
                        checked={selectedCohorts.includes(c)}
                        onChange={() => toggleMulti(selectedCohorts, setSelectedCohorts, c)}
                        className="accent-[#0f4c81]"
                      />
                      {c}
                    </label>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                <div>
                  <label className="block text-[11px] text-slate-500">From</label>
                  <input
                    type="date"
                    value={dateFrom}
                    onChange={(e) => setDateFrom(e.target.value)}
                    className="w-full border border-slate-300 rounded px-1 py-0.5 text-[11px] font-mono-num"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-slate-500">To</label>
                  <input
                    type="date"
                    value={dateTo}
                    onChange={(e) => setDateTo(e.target.value)}
                    className="w-full border border-slate-300 rounded px-1 py-0.5 text-[11px] font-mono-num"
                  />
                </div>
              </div>
            </div>
          )}
        </aside>

        {/* MAIN CONTENT VIEWPORT */}
        <main className="flex-1 min-w-0 p-4 lg:p-6 space-y-5">
          {/* Capstone Title & Benchmark Disclaimer Bar */}
          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h1 className="text-lg font-bold text-slate-900">
                  Onboard360
                </h1>
                <p className="text-xs text-slate-500 mt-0.5">
                  Presented by Diya Patole &amp; Vedika Tembe
                </p>
              </div>

              <div className="flex items-center gap-2">
                <button
                  onClick={() => setShowContextNote((p) => !p)}
                  className="px-3 py-1.5 text-xs font-medium text-slate-700 border border-slate-200 rounded hover:bg-slate-50 cursor-pointer"
                >
                  {showContextNote ? 'Hide Benchmark Note' : 'Benchmark & Data Disclaimer'}
                </button>
                <button
                  onClick={() => setShowQualityPanel((p) => !p)}
                  className="px-3 py-1.5 text-xs font-medium text-slate-700 border border-slate-200 rounded hover:bg-slate-50 flex items-center gap-1.5 cursor-pointer"
                >
                  {qualityReport.issues.length > 0 ? (
                    <FileWarning className="w-3.5 h-3.5 text-amber-600" />
                  ) : (
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                  )}
                  Data Quality Report
                </button>
              </div>
            </div>

            {showContextNote && (
              <div className="mt-3 pt-3 border-t border-slate-100 text-xs text-slate-700 space-y-1">
                <p>
                  <strong>Contextual Industry Benchmark (External Assumption):</strong> HR literature commonly cites up to 20% early employee turnover linked to pre-boarding, IT readiness, buddy, goal clarity, and manager check-in gaps. That 20% figure is contextual motivation only — never a verified finding of your dataset.
                </p>
                <p>
                  <strong>Decision Intelligence Chain:</strong> Data Collection → Validation → Analytics → Transparent Observation → Statistical Evidence → Human Manager Review → Verified HR Findings → Actionable Interventions.
                </p>
              </div>
            )}
          </div>

          {/* Non-Destructive Data Quality Panel */}
          {(showQualityPanel || qualityReport.issues.length > 0 || !qualityReport.validSchema) &&
            activeRawRows.length > 0 && (
              <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="text-sm font-semibold text-slate-900">
                    Data Quality &amp; Validation Report ({qualityReport.cleanRows}/{qualityReport.totalRows} Clean Rows)
                  </div>
                  {qualityReport.validSchema && (
                    <button
                      onClick={() => {
                        const valid = prepared.filter((p) => p.dataQualityStatus === 'Valid');
                        downloadTextFile(
                          'hr11_cleaned_dataset.csv',
                          toCsvString(
                            REQUIRED_COLUMNS as string[],
                            valid as unknown as Record<string, unknown>[]
                          )
                        );
                      }}
                      className="px-3 py-1.5 text-xs font-medium text-white bg-[#0f4c81] rounded hover:bg-slate-800 cursor-pointer"
                    >
                      Download Cleaned Dataset CSV
                    </button>
                  )}
                </div>

                {!qualityReport.validSchema ? (
                  <div className="bg-red-50 border border-red-200 rounded p-3 text-xs text-red-900">
                    <strong>Missing Required Columns:</strong> {qualityReport.missingColumns.join(', ')}
                  </div>
                ) : qualityReport.issues.length === 0 ? (
                  <div className="bg-emerald-50 border border-emerald-200 rounded p-2.5 text-xs text-emerald-900">
                    All required columns, dates, binary flags, score bounds, and exit statuses passed validation.
                  </div>
                ) : (
                  <div className="space-y-3">
                    <div className="bg-amber-50 border border-amber-200 rounded p-2.5 text-xs text-amber-950">
                      Invalid rows are <strong>never silently discarded</strong>. Review the flagged rows and resolution guidance below.
                    </div>
                    <table className="w-full text-xs">
                      <thead>
                        <tr className="border-b border-slate-200 text-slate-500">
                          <th className="py-1.5 text-left">Issue Category</th>
                          <th className="py-1.5 text-right">Rows</th>
                          <th className="py-1.5 text-left pl-4">How to Resolve</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {qualityReport.issues.map((iss) => (
                          <tr key={iss.category}>
                            <td className="py-1.5 font-medium text-red-800">{iss.category}</td>
                            <td className="py-1.5 text-right font-mono-num">{iss.count}</td>
                            <td className="py-1.5 pl-4 text-slate-700">{iss.resolution}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    {qualityReport.affectedRows.length > 0 && (
                      <div className="max-h-48 overflow-y-auto border border-slate-200 rounded">
                        <table className="w-full text-[11px]">
                          <thead className="bg-slate-50 border-b border-slate-200">
                            <tr>
                              <th className="p-2 text-left">Row #</th>
                              <th className="p-2 text-left">Hire ID</th>
                              <th className="p-2 text-left">Value / Context</th>
                              <th className="p-2 text-left">Issue Detail</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {qualityReport.affectedRows.map((ar, idx) => (
                              <tr key={idx}>
                                <td className="p-2 font-mono-num">{ar.rowNum}</td>
                                <td className="p-2 font-mono-num">{ar.hireId}</td>
                                <td className="p-2 text-slate-600">{ar.context}</td>
                                <td className="p-2 text-red-700">{ar.issueDetail}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

          {/* Empty State if Mode B awaiting file or filters empty */}
          {dataMode === 'upload' && uploadedRows.length === 0 ? (
            <div className="bg-white border border-slate-200 rounded-lg p-10 text-center space-y-3">
              <ShieldCheck className="w-8 h-8 text-[#0f4c81] mx-auto" />
              <h2 className="text-base font-semibold text-slate-900">Upload Your Onboarding Dataset</h2>
              <p className="text-xs text-slate-600 max-w-md mx-auto">
                Select a CSV file in the left sidebar to run schema validation, non-destructive quality checks, retention survival analysis, and human-verified HR analytics.
              </p>
              <button
                onClick={() => setDataMode('synthetic')}
                className="px-4 py-2 text-xs font-medium text-white bg-[#0f4c81] rounded hover:bg-slate-800 cursor-pointer"
              >
                Switch to Mode A (150 Synthetic Indian Corporate Records)
              </button>
            </div>
          ) : !qualityReport.validSchema ? null : filteredRows.length === 0 ? (
            <div className="bg-white border border-slate-200 rounded-lg p-8 text-center text-xs text-slate-600">
              No records match your current sidebar filters. Widen your Department, Cohort, or Date Range filter.
            </div>
          ) : (
            <>
              {/* 11-TAB NAVIGATION STRIP */}
              <div className="bg-white border border-slate-200 rounded-lg p-1.5 overflow-x-auto">
                <div className="flex items-center gap-1 min-w-max">
                  {TAB_LIST.map((tab) => (
                    <button
                      key={tab}
                      onClick={() => setActiveTab(tab)}
                      className={`px-3 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        activeTab === tab
                          ? 'bg-[#0f4c81] text-white'
                          : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100'
                      }`}
                    >
                      {tab}
                    </button>
                  ))}
                </div>
              </div>

              {/* ACTIVE TAB CONTENT */}
              {activeTab === 'Executive Dashboard' && (
                <ExecutiveDashboardTab
                  rows={filteredRows}
                  ret90={ret90}
                  mlDay30={mlDay30}
                  minGroupSize={minGroupSize}
                  replacementCostInr={replacementCostInr}
                  isSynthetic={dataMode === 'synthetic'}
                />
              )}

              {activeTab === 'Employee Onboarding Scorecard' && (
                <ScorecardTab rows={filteredRows} weights={weights} setWeights={setWeights} />
              )}

              {activeTab === 'Retention Analytics' && (
                <RetentionTab
                  rows={filteredRows}
                  ret30={ret30}
                  ret60={ret60}
                  ret90={ret90}
                  minGroupSize={minGroupSize}
                  computeMilestone={computeMilestoneRetention}
                />
              )}

              {activeTab === 'Early-Exit Risk Predictor' && (
                <RiskPredictorTab
                  snapshot={mlSnapshot}
                  setSnapshot={setMlSnapshot}
                  mlResult={mlSelected}
                />
              )}

              {activeTab === 'Root Cause Analysis' && (
                <RootCauseTab rows={filteredRows} cases={evidenceCases} />
              )}

              {activeTab === 'SLA Compliance' && <SlaComplianceTab rows={filteredRows} />}

              {activeTab === 'Manager Check-In Guide' && (
                <ManagerCheckinTab rows={filteredRows} />
              )}

              {activeTab === 'Evidence Verification Chain' && (
                <EvidenceVerificationTab
                  cases={evidenceCases}
                  verifications={verifications}
                  onSaveDecision={handleSaveVerification}
                  auditTrail={auditTrail}
                />
              )}

              {activeTab === 'AI Verification & Responsible AI' && (
                <ResponsibleAiTab
                  rows={filteredRows}
                  cases={evidenceCases}
                  verifications={verifications}
                  minGroupSize={minGroupSize}
                />
              )}

              {activeTab === 'HR Action Tracker' && (
                <ActionTrackerTab actions={actions} setActions={setActions} />
              )}

              {activeTab === 'Capstone Research Report' && (
                <ResearchReportTab
                  rows={filteredRows}
                  allPrepared={prepared}
                  qualityReport={qualityReport}
                  ret90={ret90}
                  verifications={verifications}
                  minGroupSize={minGroupSize}
                  isSynthetic={dataMode === 'synthetic'}
                  seed={seed}
                  uploadedFilename={uploadedFilename}
                />
              )}
            </>
          )}
        </main>
      </div>

      {/* DELIVERABLES MODAL: DOWNLOAD EXACT PYTHON STREAMLIT FILES */}
      {showDeliverables && (
        <div className="fixed inset-0 z-50 bg-slate-900/50 flex items-center justify-center p-4">
          <div className="bg-white border border-slate-200 rounded-lg max-w-2xl w-full p-5 space-y-4 max-h-[88vh] overflow-y-auto">
            <div className="flex items-center justify-between border-b border-slate-200 pb-3">
              <div className="flex items-center gap-2">
                <FileCode2 className="w-4 h-4 text-[#0f4c81]" />
                <h2 className="text-sm font-semibold text-slate-900">
                  Python Streamlit Capstone Deliverables
                </h2>
              </div>
              <button
                onClick={() => setShowDeliverables(false)}
                className="p-1 text-slate-500 hover:text-slate-900 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <p className="text-xs text-slate-600">
              Download the complete single-file Python Streamlit application, dependencies, standalone CSV generator, and deployment instructions directly.
            </p>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {[
                { name: 'app.py', desc: 'Complete single-file Streamlit app (11 tabs)', content: appPyRaw, mime: 'text/x-python' },
                { name: 'requirements.txt', desc: 'streamlit, pandas, numpy, scikit-learn, plotly', content: reqTxtRaw, mime: 'text/plain' },
                { name: 'generate_sample_csv.py', desc: 'Standalone 150-row synthetic CSV generator', content: genPyRaw, mime: 'text/x-python' },
                { name: 'README.md', desc: 'Local run, Streamlit Cloud & GitHub structure', content: readmeRaw, mime: 'text/markdown' },
              ].map((file) => (
                <div key={file.name} className="border border-slate-200 rounded p-3 flex items-center justify-between gap-3">
                  <div>
                    <div className="text-xs font-mono-num font-semibold text-slate-900">{file.name}</div>
                    <div className="text-[11px] text-slate-500">{file.desc}</div>
                  </div>
                  <button
                    onClick={() => downloadTextFile(file.name, file.content, file.mime)}
                    className="px-3 py-1.5 text-xs font-medium text-white bg-[#0f4c81] rounded hover:bg-slate-800 shrink-0 cursor-pointer"
                  >
                    Download
                  </button>
                </div>
              ))}
            </div>

            <div className="bg-slate-50 border border-slate-200 rounded p-3 text-xs text-slate-700 space-y-1.5">
              <div className="font-semibold text-slate-900">Run Locally in 3 Commands</div>
              <pre className="font-mono-num text-[11px] bg-white border border-slate-200 rounded p-2 overflow-x-auto">
{`pip install -r requirements.txt
python generate_sample_csv.py --rows 150 --seed 42
streamlit run app.py`}
              </pre>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
