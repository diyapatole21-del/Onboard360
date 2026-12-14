import React, { useState } from 'react';
import { generatePdfBlob } from '../engine/analyticsEngine';
import { REQUIRED_COLUMNS, toCsvString } from '../engine/syntheticAndValidation';
import type {
  ActionStatus,
  ActionTrackerItem,
  AuditTrailEntry,
  EvidenceCase,
  MilestoneRetention,
  MLComparisonResult,
  PreparedEmployee,
  QualityReport,
  VerificationDecision,
  VerificationStatus,
} from '../types/hr';
import { downloadTextFile } from './TabsAnalytics';

// ==============================================================================
// TAB 7: MANAGER CHECK-IN GUIDE
// ==============================================================================
const STANDARD_PROMPTS: Record<string, string[]> = {
  'Day-15: Initial Experience': [
    'Is the employee comfortable with the team?',
    'Are IT tools and access working?',
    'Does the employee understand their responsibilities?',
    'Has the buddy provided adequate support?',
    'Are there any immediate challenges?',
  ],
  'Day-30: Integration and Feedback': [
    'Is the employee clear about performance expectations?',
    'Is the onboarding training sufficient?',
    'Has the employee received constructive feedback?',
    'Are any process or IT issues unresolved?',
    'What improvements would make the experience better?',
  ],
  'Day-60: Performance and Development': [
    'Is the employee progressing towards expected goals?',
    'Are there skill or training gaps?',
    'Is manager support sufficient?',
    'What challenges remain?',
  ],
  'Day-90: Retention and Long-Term Integration': [
    'Does the employee feel integrated into the organisation?',
    'Are role expectations being met?',
    'Is there a clear development plan?',
    'What improvements should HR consider?',
  ],
};

export const ManagerCheckinTab: React.FC<{ rows: PreparedEmployee[] }> = ({ rows }) => {
  const [selectedId, setSelectedId] = useState<string>(rows[0]?.Hire_ID ?? '');
  const [stage, setStage] = useState<string>('Day-15: Initial Experience');
  const emp = rows.find((r) => r.Hire_ID === selectedId) ?? rows[0];

  const tailored: string[] = [];
  if (emp) {
    if (emp.IT_Setup_Day1 === 0) {
      tailored.push('IT Readiness Gap: Confirm whether all delayed Day-1 hardware, VPN, and system access tickets are now 100% resolved.');
    }
    if (emp.Pre_Boarding_Done === 0) {
      tailored.push('Pre-Boarding Gap: Verify whether any statutory documentation, payroll, or compliance modules remain pending.');
    }
    if (emp.Buddy_Assigned === 0) {
      tailored.push('Buddy Gap: Assign a peer buddy this week and schedule an introductory coffee/virtual sync.');
    }
    if (emp.Goal_Clarity_Score !== null && emp.Goal_Clarity_Score < 3.5) {
      tailored.push('Goal Clarity Gap (<3.5): Co-create concrete 30-60-90 day deliverables and clarify success metrics.');
    }
    if (emp.Training_Completion_Percentage !== null && emp.Training_Completion_Percentage < 75) {
      tailored.push('Training Gap (<75%): Block protected calendar hours this week to complete mandatory domain/compliance modules.');
    }
    if (emp.Day30_Checkin_Score !== null && emp.Day30_Checkin_Score < 3.3) {
      tailored.push('Early Experience Friction (<3.3): Conduct a supportive listening check-in to surface blockers before Day-60.');
    }
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
      <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-4">
        <div>
          <label className="block text-xs font-medium text-slate-600 mb-1">
            Select Employee (Hire_ID)
          </label>
          <select
            value={emp?.Hire_ID ?? ''}
            onChange={(e) => setSelectedId(e.target.value)}
            className="w-full text-xs border border-slate-300 rounded-md px-3 py-2 bg-white text-slate-900 font-mono-num"
          >
            {rows.map((r) => (
              <option key={r.Hire_ID} value={r.Hire_ID}>
                {r.Hire_ID} · {r.Department}
              </option>
            ))}
          </select>
        </div>

        {emp && (
          <dl className="text-xs space-y-2 border-t border-slate-100 pt-3">
            <div className="flex justify-between">
              <dt className="text-slate-500">Department</dt>
              <dd className="font-medium text-slate-900">{emp.Department}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-500">Job Level</dt>
              <dd className="text-slate-800">{emp.Job_Level}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-500">Tenure Window</dt>
              <dd className="font-mono-num text-slate-900">{emp.tenureWindowDays} days</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-500">Pre-Boarding</dt>
              <dd className={emp.Pre_Boarding_Done === 1 ? 'text-emerald-700' : 'text-red-700 font-medium'}>
                {emp.Pre_Boarding_Done === 1 ? 'Done' : 'Pending'}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-500">Day-1 IT Setup</dt>
              <dd className={emp.IT_Setup_Day1 === 1 ? 'text-emerald-700' : 'text-red-700 font-medium'}>
                {emp.IT_Setup_Day1 === 1 ? 'Ready' : 'Delayed'}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-500">Buddy Assigned</dt>
              <dd className={emp.Buddy_Assigned === 1 ? 'text-emerald-700' : 'text-red-700 font-medium'}>
                {emp.Buddy_Assigned === 1 ? 'Yes' : 'No'}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-500">Goal Clarity</dt>
              <dd className="font-mono-num">{emp.Goal_Clarity_Score?.toFixed(2) ?? 'N/A'} / 5.0</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-500">Day-30 Score</dt>
              <dd className="font-mono-num">{emp.Day30_Checkin_Score?.toFixed(2) ?? 'N/A'} / 5.0</dd>
            </div>
          </dl>
        )}
      </div>

      <div className="lg:col-span-2 bg-white border border-slate-200 rounded-lg p-4 space-y-5">
        <div className="flex flex-wrap gap-1.5 bg-slate-100 p-1 rounded-lg">
          {Object.keys(STANDARD_PROMPTS).map((s) => (
            <button
              key={s}
              onClick={() => setStage(s)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                stage === s
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {s.split(':')[0]}
            </button>
          ))}
        </div>

        <div>
          <h4 className="text-sm font-semibold text-slate-900 mb-2">Standard Check-In Guide — {stage}</h4>
          <ol className="list-decimal pl-5 space-y-1.5 text-xs text-slate-700">
            {STANDARD_PROMPTS[stage].map((q) => (
              <li key={q}>{q}</li>
            ))}
          </ol>
        </div>

        <div className="border-t border-slate-100 pt-4">
          <h4 className="text-sm font-semibold text-slate-900 mb-2">
            Tailored Follow-Up Prompts Based on Observed Onboarding Gaps
          </h4>
          {tailored.length > 0 ? (
            <div className="space-y-2">
              {tailored.map((t) => (
                <div key={t} className="bg-amber-50 border border-amber-200 rounded p-2.5 text-xs text-amber-950">
                  {t}
                </div>
              ))}
            </div>
          ) : (
            <div className="bg-emerald-50 border border-emerald-200 rounded p-2.5 text-xs text-emerald-900">
              No critical onboarding gaps flagged for this hire. Focus on stretch learning and career integration.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

// ==============================================================================
// TAB 8: 6-STEP EVIDENCE VERIFICATION & DECISION INTELLIGENCE CHAIN
// ==============================================================================
export const EvidenceVerificationTab: React.FC<{
  cases: EvidenceCase[];
  verifications: Record<string, VerificationDecision>;
  onSaveDecision: (id: string, dec: VerificationDecision) => void;
  auditTrail: AuditTrailEntry[];
}> = ({ cases, verifications, onSaveDecision, auditTrail }) => {
  const [selectedId, setSelectedId] = useState<string>(cases[0]?.id ?? 'EVID-01');
  const activeCase = cases.find((c) => c.id === selectedId) ?? cases[0];
  const currentDec: VerificationDecision = verifications[activeCase.id] ?? {
    status: 'Pending Verification',
    comment: '',
    evidenceRef: '',
    reviewer: 'HR Manager',
    updatedAt: null,
  };

  const [status, setStatus] = useState<VerificationStatus>(currentDec.status);
  const [reviewer, setReviewer] = useState<string>(currentDec.reviewer);
  const [evidenceRef, setEvidenceRef] = useState<string>(currentDec.evidenceRef);
  const [comment, setComment] = useState<string>(currentDec.comment);

  const selectCase = (id: string) => {
    setSelectedId(id);
    const dec = verifications[id] ?? {
      status: 'Pending Verification' as VerificationStatus,
      comment: '',
      evidenceRef: '',
      reviewer: 'HR Manager',
      updatedAt: null,
    };
    setStatus(dec.status);
    setReviewer(dec.reviewer);
    setEvidenceRef(dec.evidenceRef);
    setComment(dec.comment);
  };

  const conclusionMap: Record<VerificationStatus, { label: string; style: string; note: string }> = {
    Verified: {
      label: 'Verified Finding',
      style: 'bg-emerald-50 border-emerald-200 text-emerald-900',
      note: 'Human verification recorded. Approved for HR Action Tracker rollout.',
    },
    'Pending Verification': {
      label: 'Preliminary Finding',
      style: 'bg-amber-50 border-amber-200 text-amber-950',
      note: 'Awaiting human manager review. Findings are never marked verified automatically.',
    },
    'Requires Further Investigation': {
      label: 'Inconclusive Finding',
      style: 'bg-amber-50 border-amber-200 text-amber-950',
      note: 'Additional operational data needed before deploying HR interventions.',
    },
    Rejected: {
      label: 'Rejected Finding',
      style: 'bg-red-50 border-red-200 text-red-900',
      note: 'Hypothesis rejected by manager review. Do not act on this pattern.',
    },
  };

  const conclusion = conclusionMap[currentDec.status];

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex-1 min-w-[260px]">
          <label className="block text-xs font-medium text-slate-600 mb-1">
            Select Analytical Observation to Verify (6-Step Chain)
          </label>
          <select
            value={activeCase.id}
            onChange={(e) => selectCase(e.target.value)}
            className="w-full text-xs border border-slate-300 rounded-md px-3 py-2 bg-white text-slate-900"
          >
            {cases.map((c) => (
              <option key={c.id} value={c.id}>
                {c.id} — {c.title} ({(verifications[c.id]?.status ?? 'Pending Verification')})
              </option>
            ))}
          </select>
        </div>
        {auditTrail.length > 0 && (
          <button
            onClick={() => {
              const headers = ['Timestamp', 'Finding_ID', 'Decision', 'Reviewer', 'Evidence_Ref', 'Notes'];
              const data = auditTrail.map((a) => ({
                Timestamp: a.timestamp,
                Finding_ID: a.findingId,
                Decision: a.decision,
                Reviewer: a.reviewer,
                Evidence_Ref: a.evidenceRef,
                Notes: a.notes,
              }));
              downloadTextFile('hr11_verified_findings_audit.csv', toCsvString(headers, data));
            }}
            className="px-3 py-1.5 text-xs font-medium text-white bg-[#0f4c81] rounded-md hover:bg-slate-800 transition-colors cursor-pointer"
          >
            Export Verification Audit CSV
          </button>
        )}
      </div>

      {/* Steps 1 to 6 */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="space-y-4">
          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="text-xs font-semibold text-[#0f4c81] mb-1">Step 1: AI-Generated Observation (Rule-Based)</div>
            <p className="text-sm text-slate-800">{activeCase.aiObservation}</p>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="text-xs font-semibold text-[#0f4c81] mb-2">Step 2: Data Evidence</div>
            <div className="grid grid-cols-3 gap-3 text-center">
              <div className="bg-slate-50 border border-slate-200 rounded p-2">
                <div className="text-[11px] text-slate-500">Analysed</div>
                <div className="text-lg font-semibold font-mono-num">{activeCase.cohortN}</div>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded p-2">
                <div className="text-[11px] text-slate-500">Affected</div>
                <div className="text-lg font-semibold font-mono-num">{activeCase.affectedN}</div>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded p-2">
                <div className="text-[11px] text-slate-500">Cohort %</div>
                <div className="text-lg font-semibold font-mono-num">{activeCase.affectedPct}%</div>
              </div>
            </div>
            <p className="text-xs text-slate-500 mt-2">
              Columns: {activeCase.columnsUsed.join(', ')}
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="text-xs font-semibold text-[#0f4c81] mb-1">Step 3: Statistical Verification</div>
            <div className="text-xs text-slate-500 mb-2">{activeCase.testType}</div>
            {!activeCase.stat.valid ? (
              <div className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded p-2">
                Assumptions not met: {activeCase.stat.reason}
              </div>
            ) : activeCase.stat.kind === 'mean_diff' ? (
              <div className="text-xs text-slate-800 space-y-1 font-mono-num">
                <div>
                  {activeCase.groupALabel} (n={activeCase.stat.n1}): mean {activeCase.stat.mean1.toFixed(3)} ·{' '}
                  {activeCase.groupBLabel} (n={activeCase.stat.n2}): mean {activeCase.stat.mean2.toFixed(3)}
                </div>
                <div>
                  Diff = {activeCase.stat.diff >= 0 ? '+' : ''}
                  {activeCase.stat.diff.toFixed(3)} · 95% CI [{activeCase.stat.ciLow.toFixed(3)}, {activeCase.stat.ciHigh.toFixed(3)}]
                </div>
                <div>
                  Cohen&apos;s d = {activeCase.stat.cohensD.toFixed(3)} · p-value = {activeCase.stat.pValue.toFixed(4)}
                </div>
              </div>
            ) : activeCase.stat.kind === 'prop_diff' ? (
              <div className="text-xs text-slate-800 space-y-1 font-mono-num">
                <div>
                  {activeCase.groupALabel} (n={activeCase.stat.n1}): {activeCase.stat.rate1.toFixed(1)}% ·{' '}
                  {activeCase.groupBLabel} (n={activeCase.stat.n2}): {activeCase.stat.rate2.toFixed(1)}%
                </div>
                <div>
                  Diff = {activeCase.stat.diffPp >= 0 ? '+' : ''}
                  {activeCase.stat.diffPp.toFixed(1)} pp · 95% CI [{activeCase.stat.ciLow.toFixed(1)}, {activeCase.stat.ciHigh.toFixed(1)}] pp · p={activeCase.stat.pValue.toFixed(4)}
                </div>
              </div>
            ) : (
              <div className="text-xs text-slate-800 font-mono-num">
                Pearson r = {activeCase.stat.r.toFixed(3)} (n={activeCase.stat.n}) · p-value = {activeCase.stat.pValue.toFixed(4)}
              </div>
            )}
            <p className="text-[11px] text-slate-500 mt-2">
              Statistical significance does not automatically indicate practical HR impact; evaluate alongside effect size and cohort context.
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="text-xs font-semibold text-[#0f4c81] mb-1">Step 4: Alternative Explanations</div>
            <ul className="list-disc pl-5 text-xs text-slate-700 space-y-1">
              {activeCase.alternatives.map((a) => (
                <li key={a}>{a}</li>
              ))}
            </ul>
            <p className="text-xs text-slate-500 mt-2">
              Additional evidence needed: {activeCase.additionalInfo}
            </p>
          </div>
        </div>

        <div className="space-y-4">
          <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
            <div className="text-xs font-semibold text-[#0f4c81]">Step 5: Human Manager Verification</div>
            <div>
              <label className="block text-xs text-slate-600 mb-1">Verification Decision</label>
              <select
                value={status}
                onChange={(e) => setStatus(e.target.value as VerificationStatus)}
                className="w-full text-xs border border-slate-300 rounded px-2.5 py-2 bg-white"
              >
                <option value="Pending Verification">Pending Verification</option>
                <option value="Verified">Verified</option>
                <option value="Rejected">Rejected</option>
                <option value="Requires Further Investigation">Requires Further Investigation</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-600 mb-1">Reviewer Role / Initials (No PII)</label>
              <input
                type="text"
                value={reviewer}
                onChange={(e) => setReviewer(e.target.value)}
                className="w-full text-xs border border-slate-300 rounded px-2.5 py-1.5"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-600 mb-1">Supporting Evidence Reference</label>
              <input
                type="text"
                placeholder="e.g., IT Service Desk SLA Log Q1"
                value={evidenceRef}
                onChange={(e) => setEvidenceRef(e.target.value)}
                className="w-full text-xs border border-slate-300 rounded px-2.5 py-1.5"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-600 mb-1">Manager Comments</label>
              <textarea
                rows={3}
                value={comment}
                onChange={(e) => setComment(e.target.value)}
                className="w-full text-xs border border-slate-300 rounded px-2.5 py-1.5"
                placeholder="Document corroborating context or confounders..."
              />
            </div>
            <button
              onClick={() =>
                onSaveDecision(activeCase.id, {
                  status,
                  reviewer,
                  evidenceRef,
                  comment,
                  updatedAt: new Date().toISOString().replace('T', ' ').slice(0, 19),
                })
              }
              className="w-full py-2 px-4 text-xs font-medium text-white bg-[#0f4c81] rounded-md hover:bg-slate-800 transition-colors cursor-pointer"
            >
              Save Verification Decision &amp; Log Audit Trail
            </button>
          </div>

          <div className={`border rounded-lg p-4 ${conclusion.style}`}>
            <div className="text-xs font-semibold mb-1">Step 6: Final HR Conclusion</div>
            <div className="text-base font-semibold">{conclusion.label}</div>
            <p className="text-xs mt-1">{conclusion.note}</p>
            {currentDec.updatedAt && (
              <p className="text-[11px] font-mono-num mt-2 opacity-80">
                Last reviewed: {currentDec.updatedAt} by {currentDec.reviewer}
              </p>
            )}
          </div>

          {auditTrail.length > 0 && (
            <div className="bg-white border border-slate-200 rounded-lg p-4 overflow-x-auto">
              <h4 className="text-xs font-semibold text-slate-900 mb-2">Verification Audit Trail</h4>
              <table className="w-full text-[11px]">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-1.5 text-left">Timestamp</th>
                    <th className="py-1.5 text-left">ID</th>
                    <th className="py-1.5 text-left">Decision</th>
                    <th className="py-1.5 text-left">Reviewer</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {auditTrail.map((a, i) => (
                    <tr key={i}>
                      <td className="py-1.5 font-mono-num text-slate-600">{a.timestamp}</td>
                      <td className="py-1.5 font-mono-num text-slate-900">{a.findingId}</td>
                      <td className="py-1.5 font-medium">{a.decision}</td>
                      <td className="py-1.5 text-slate-700">{a.reviewer}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

// ==============================================================================
// TAB 9: AI VERIFICATION & RESPONSIBLE AI
// ==============================================================================
export const ResponsibleAiTab: React.FC<{
  rows: PreparedEmployee[];
  cases: EvidenceCase[];
  verifications: Record<string, VerificationDecision>;
  minGroupSize: number;
}> = ({ rows, cases, verifications, minGroupSize }) => {
  const [checks, setChecks] = useState({
    removePii: true,
    aggregateFeedback: true,
    noUnauthorizedDisclosure: true,
    minGroupEnforced: true,
    preventReidentification: true,
    secureCsv: true,
    noAdverseDecisions: true,
    labelSynthetic: true,
  });

  const deptMap = new Map<string, PreparedEmployee[]>();
  rows.forEach((r) => {
    const arr = deptMap.get(r.Department) ?? [];
    arr.push(r);
    deptMap.set(r.Department, arr);
  });

  const deptAgg = Array.from(deptMap.entries())
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([dept, arr]) => {
      const n = arr.length;
      const d30 = arr.filter((r) => r.Day30_Checkin_Score !== null).map((r) => r.Day30_Checkin_Score!);
      const sat = arr.filter((r) => r.Employee_Satisfaction_Score !== null).map((r) => r.Employee_Satisfaction_Score!);
      const suppressed = n < minGroupSize;
      return {
        dept,
        n,
        suppressed,
        avgD30: suppressed ? `SUPPRESSED (n < ${minGroupSize})` : (d30.reduce((a, b) => a + b, 0) / Math.max(1, d30.length)).toFixed(2),
        avgSat: suppressed ? `SUPPRESSED (n < ${minGroupSize})` : (sat.reduce((a, b) => a + b, 0) / Math.max(1, sat.length)).toFixed(2),
        itDelays: arr.filter((r) => r.IT_Setup_Day1 === 0).length,
      };
    });

  return (
    <div className="space-y-6">
      <div className="bg-red-50 border border-red-200 rounded-lg p-3.5 text-xs text-red-950">
        <strong>Mandatory Confidentiality Requirement:</strong> &ldquo;Keep 30-day new-hire feedback confidential when reporting systemic IT or process bottlenecks.&rdquo;
      </div>

      {/* Three-Column Structure: AI Says -> Data Evidence -> Human Manager Verification Checklist */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5">
          <h4 className="text-sm font-semibold text-slate-900">1. AI Says (Transparent Rules)</h4>
          {cases.slice(0, 4).map((c) => (
            <div key={c.id} className="text-xs text-slate-700 border-t border-slate-100 pt-2">
              <strong className="font-mono-num text-slate-900">{c.id}:</strong> {c.aiObservation}
            </div>
          ))}
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5">
          <h4 className="text-sm font-semibold text-slate-900">2. Data Evidence</h4>
          {cases.slice(0, 4).map((c) => (
            <div key={c.id} className="text-xs text-slate-700 border-t border-slate-100 pt-2 font-mono-num">
              <strong className="text-slate-900">{c.id}:</strong> {c.affectedN}/{c.cohortN} ({c.affectedPct}%) affected · Columns: {c.columnsUsed.slice(0, 2).join(', ')}
            </div>
          ))}
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5">
          <h4 className="text-sm font-semibold text-slate-900">3. Human Manager Verification Checklist</h4>
          {cases.slice(0, 4).map((c) => {
            const st = verifications[c.id]?.status ?? 'Pending Verification';
            return (
              <div key={c.id} className="text-xs border-t border-slate-100 pt-2 flex justify-between gap-2">
                <span className="font-mono-num text-slate-900 font-medium">{c.id}</span>
                <span className={st === 'Verified' ? 'text-emerald-700 font-medium' : 'text-amber-700'}>
                  {st}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Minimum Group-Size Suppression Table */}
      <div className="bg-white border border-slate-200 rounded-lg p-4 overflow-x-auto">
        <h4 className="text-sm font-semibold text-slate-900 mb-2">
          Confidentiality Aggregation Enforcer (Minimum Group Size n &ge; {minGroupSize})
        </h4>
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-slate-200 text-slate-500">
              <th className="py-2 text-left font-medium">Department</th>
              <th className="py-2 text-right font-medium">Group Size</th>
              <th className="py-2 text-right font-medium">Avg Day-30 Feedback</th>
              <th className="py-2 text-right font-medium">Avg Satisfaction</th>
              <th className="py-2 text-right font-medium">Delayed IT Count</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {deptAgg.map((d) => (
              <tr key={d.dept}>
                <td className="py-2 font-medium text-slate-800">{d.dept}</td>
                <td className="py-2 text-right font-mono-num">{d.n}</td>
                <td className={`py-2 text-right font-mono-num ${d.suppressed ? 'text-amber-700 font-medium' : ''}`}>
                  {d.avgD30}
                </td>
                <td className={`py-2 text-right font-mono-num ${d.suppressed ? 'text-amber-700 font-medium' : ''}`}>
                  {d.avgSat}
                </td>
                <td className="py-2 text-right font-mono-num">{d.itDelays}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Governance Checklist */}
      <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-2">
        <h4 className="text-sm font-semibold text-slate-900 mb-2">Responsible AI &amp; Employee Confidentiality Checklist</h4>
        {[
          { k: 'removePii' as const, label: 'Remove employee names and personal identifiers from management reports' },
          { k: 'aggregateFeedback' as const, label: 'Aggregate sensitive 30-day feedback before reporting systemic IT or process bottlenecks' },
          { k: 'noUnauthorizedDisclosure' as const, label: 'No disclosure of individual employee feedback without appropriate authorisation' },
          { k: 'minGroupEnforced' as const, label: `Enforce minimum reporting group-size threshold (currently n >= ${minGroupSize})` },
          { k: 'preventReidentification' as const, label: 'Prevent employee re-identification across narrow demographic or job-level slices' },
          { k: 'secureCsv' as const, label: 'In-memory session-only handling of uploaded CSV files' },
          { k: 'noAdverseDecisions' as const, label: 'No automated termination, PIP, or adverse employment decisions from risk scores' },
          { k: 'labelSynthetic' as const, label: 'Clearly distinguish synthetic/external benchmarks from verified organisational evidence' },
        ].map((item) => (
          <label key={item.k} className="flex items-center gap-2.5 text-xs text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={checks[item.k]}
              onChange={(e) => setChecks((p) => ({ ...p, [item.k]: e.target.checked }))}
              className="accent-[#0f4c81]"
            />
            {item.label}
          </label>
        ))}
      </div>
    </div>
  );
};

// ==============================================================================
// TAB 10: HR ACTION TRACKER
// ==============================================================================
export const ActionTrackerTab: React.FC<{
  actions: ActionTrackerItem[];
  setActions: React.Dispatch<React.SetStateAction<ActionTrackerItem[]>>;
}> = ({ actions, setActions }) => {
  const proposedCount = actions.filter((a) => a.actionStatus !== 'Completed').length;
  const completedCount = actions.filter((a) => a.actionStatus === 'Completed').length;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500">Total HR Interventions</div>
          <div className="text-2xl font-semibold font-mono-num text-slate-900 mt-1">{actions.length}</div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500">Proposed / Active Interventions</div>
          <div className="text-2xl font-semibold font-mono-num text-amber-700 mt-1">{proposedCount}</div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500">Completed Interventions</div>
          <div className="text-2xl font-semibold font-mono-num text-emerald-700 mt-1">{completedCount}</div>
        </div>
      </div>

      <div className="bg-white border border-slate-200 rounded-lg p-4 overflow-x-auto">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h4 className="text-sm font-semibold text-slate-900">HR Action Tracker (Proposed vs. Completed)</h4>
          <button
            onClick={() => {
              const headers = [
                'Action_ID',
                'Evidence_ID',
                'Identified_Issue',
                'Supporting_Evidence',
                'Recommended_Intervention',
                'Priority',
                'Responsible_Owner',
                'Suggested_Deadline',
                'Action_Status',
                'Expected_Outcome',
                'Post_Intervention_Measurement',
              ];
              const data = actions.map((a) => ({
                Action_ID: a.actionId,
                Evidence_ID: a.evidenceId,
                Identified_Issue: a.identifiedIssue,
                Supporting_Evidence: a.supportingEvidence,
                Recommended_Intervention: a.recommendedIntervention,
                Priority: a.priority,
                Responsible_Owner: a.responsibleOwner,
                Suggested_Deadline: a.suggestedDeadline,
                Action_Status: a.actionStatus,
                Expected_Outcome: a.expectedOutcome,
                Post_Intervention_Measurement: a.postInterventionMeasurement,
              }));
              downloadTextFile('hr11_action_tracker.csv', toCsvString(headers, data));
            }}
            className="px-3 py-1.5 text-xs font-medium text-white bg-[#0f4c81] rounded-md hover:bg-slate-800 transition-colors cursor-pointer"
          >
            Export Action Tracker CSV
          </button>
        </div>
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-slate-200 text-slate-500">
              <th className="py-2 text-left font-medium">ID</th>
              <th className="py-2 text-left font-medium">Issue &amp; Evidence</th>
              <th className="py-2 text-left font-medium">Recommended Intervention</th>
              <th className="py-2 text-left font-medium">Priority</th>
              <th className="py-2 text-left font-medium">Owner &amp; Deadline</th>
              <th className="py-2 text-left font-medium">Status</th>
              <th className="py-2 text-left font-medium">Post-Intervention Check</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {actions.map((act, idx) => (
              <tr key={act.actionId} className="align-top hover:bg-slate-50">
                <td className="py-2.5 font-mono-num text-slate-900 pr-2">{act.actionId}</td>
                <td className="py-2.5 pr-3">
                  <div className="font-medium text-slate-900">{act.identifiedIssue}</div>
                  <div className="text-[11px] text-slate-500 mt-0.5">{act.supportingEvidence}</div>
                </td>
                <td className="py-2.5 pr-3">
                  <div className="text-slate-800">{act.recommendedIntervention}</div>
                  <div className="text-[11px] text-slate-500 mt-0.5">Outcome: {act.expectedOutcome}</div>
                </td>
                <td className="py-2.5 pr-3">
                  <select
                    value={act.priority}
                    onChange={(e) => {
                      const val = e.target.value as ActionTrackerItem['priority'];
                      setActions((prev) => prev.map((x, i) => (i === idx ? { ...x, priority: val } : x)));
                    }}
                    className="text-xs border border-slate-300 rounded px-2 py-1 bg-white"
                  >
                    <option value="High">High</option>
                    <option value="Medium">Medium</option>
                    <option value="Low">Low</option>
                  </select>
                </td>
                <td className="py-2.5 pr-3">
                  <div className="text-slate-800">{act.responsibleOwner}</div>
                  <div className="font-mono-num text-[11px] text-slate-500">{act.suggestedDeadline}</div>
                </td>
                <td className="py-2.5 pr-3">
                  <select
                    value={act.actionStatus}
                    onChange={(e) => {
                      const val = e.target.value as ActionStatus;
                      setActions((prev) => prev.map((x, i) => (i === idx ? { ...x, actionStatus: val } : x)));
                    }}
                    className={`text-xs border rounded px-2 py-1 font-medium ${
                      act.actionStatus === 'Completed'
                        ? 'bg-emerald-50 border-emerald-300 text-emerald-800'
                        : 'bg-white border-slate-300 text-slate-800'
                    }`}
                  >
                    <option value="Proposed">Proposed</option>
                    <option value="In Progress">In Progress</option>
                    <option value="Completed">Completed</option>
                    <option value="Deferred">Deferred</option>
                  </select>
                </td>
                <td className="py-2.5 text-[11px] text-slate-600">{act.postInterventionMeasurement}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

// ==============================================================================
// TAB 11: CAPSTONE RESEARCH REPORT
// ==============================================================================
export const ResearchReportTab: React.FC<{
  rows: PreparedEmployee[];
  allPrepared: PreparedEmployee[];
  qualityReport: QualityReport;
  ret90: MilestoneRetention;
  verifications: Record<string, VerificationDecision>;
  minGroupSize: number;
  isSynthetic: boolean;
  seed: number;
  uploadedFilename: string | null;
}> = ({
  rows,
  allPrepared,
  qualityReport,
  ret90,
  verifications,
  minGroupSize,
  isSynthetic,
  seed,
  uploadedFilename,
}) => {
  const avgAct = rows.reduce((a, r) => a + r.activityCompletionPct, 0) / Math.max(1, rows.length);
  const avgExp = rows.reduce((a, r) => a + r.experienceScore5, 0) / Math.max(1, rows.length);
  const verifiedCount = Object.values(verifications).filter((v) => v.status === 'Verified').length;
  const ret90Label = ret90.rate !== null ? `${ret90.rate.toFixed(1)}%` : 'Insufficient Maturity';

  const sections = [
    {
      title: '1. Project Overview',
      body: 'HR-11 investigates how structured 30-60-90 day onboarding practices relate to early employee retention in an Indian corporate context using a human-in-the-loop analytics architecture.',
    },
    {
      title: '2. Business Problem',
      body: 'Organisations face early attrition risks linked to incomplete pre-boarding, Day-1 IT delays, lack of buddies, unclear role goals, and inconsistent manager check-ins. Industry literature cites up to 20% early turnover as contextual motivation (treated strictly as an external assumption, not an empirical finding of this dataset).',
    },
    {
      title: '3. Research Objectives',
      body: 'Evaluate onboarding completion vs. employee experience, estimate maturity-adjusted 30-60-90 day retention, train leakage-free early-exit classifiers, verify statistical evidence, and enforce Responsible AI confidentiality.',
    },
    {
      title: '4. Data Source Description',
      body: `${isSynthetic ? `Synthetic Indian Corporate Dataset (150 records, Seed ${seed})` : `Uploaded Organisational CSV (${uploadedFilename ?? 'Custom CSV'})`}; filtered cohort size = ${rows.length}.`,
    },
    {
      title: '5. Data Cleaning Methodology',
      body: `Non-destructive validation checks schema, duplicates, date parsing, binary flags, score bounds (1-5 and 0-100%), and exit consistency. Clean rows: ${qualityReport.cleanRows}/${qualityReport.totalRows}.`,
    },
    {
      title: '6. Analytical Methodology',
      body: 'Weighted 8-dimension scorecard separating checklist completion from subjective experience; right-censored Kaplan-Meier retention; Day-15/30/60 leakage-free ML models; Welch t-tests, z-tests, and Pearson correlations.',
    },
    {
      title: '7. Key Findings',
      body: `Activity completion averages ${avgAct.toFixed(1)}%, Experience averages ${avgExp.toFixed(2)}/5.0, 90-day censored retention is ${ret90Label}, and ${verifiedCount} observation(s) have been explicitly verified by a human manager.`,
    },
    {
      title: '8. Statistical Evidence',
      body: 'All statistical comparisons report sample sizes, confidence intervals, effect sizes, and p-values while explicitly distinguishing statistical significance from practical HR significance and avoiding causal claims.',
    },
    {
      title: '9. HR Recommendations',
      body: 'Prioritise T-5 IT readiness checklists, Day-1 buddy allocation, Day-15 goal clarity alignment, automated manager check-in reminders, and confidential Day-30 listening sessions.',
    },
    {
      title: '10. Responsible AI & Limitations',
      body: `Minimum reporting group size enforced at n>=${minGroupSize}; 30-day feedback remains aggregated and confidential; ML models must never automate adverse employment actions; synthetic findings lack external validity.`,
    },
    {
      title: '11. Conclusion',
      body: 'Combining rigorous censoring, leakage-free ML, statistical checks, and mandatory human manager verification transforms HR dashboards into accountable decision-support systems.',
    },
  ];

  const handleDownloadPdf = () => {
    const blob = generatePdfBlob(
      sections,
      `Onboard360 | Presenters: Diya Patole & Vedika Tembe | Generated: ${new Date().toISOString().slice(0, 16).replace('T', ' ')} | Cohort Size: ${rows.length}`
    );
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'onboard360_hr11_capstone_report.pdf';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4 pb-3 border-b border-slate-200">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Onboard360 · PGDM Capstone Research &amp; Management Report
            </h3>
            <p className="text-xs text-slate-500">
              Presented by Diya Patole &amp; Vedika Tembe · Evidence-grounded summary without fabricated statistics
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              onClick={handleDownloadPdf}
              className="px-3.5 py-2 text-xs font-medium text-white bg-[#0f4c81] rounded-md hover:bg-slate-800 transition-colors cursor-pointer"
            >
              Download Report (PDF)
            </button>
            <button
              onClick={() => {
                downloadTextFile(
                  'hr11_capstone_management_report.csv',
                  toCsvString(
                    ['Section', 'Content'],
                    sections.map((s) => ({ Section: s.title, Content: s.body }))
                  )
                );
              }}
              className="px-3.5 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors cursor-pointer"
            >
              Download Report (CSV)
            </button>
            <button
              onClick={() => {
                const validRows = allPrepared.filter((r) => r.dataQualityStatus === 'Valid');
                downloadTextFile(
                  'hr11_cleaned_dataset.csv',
                  toCsvString(
                    REQUIRED_COLUMNS as string[],
                    validRows as unknown as Record<string, unknown>[]
                  )
                );
              }}
              className="px-3.5 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors cursor-pointer"
            >
              Export Cleaned Dataset
            </button>
          </div>
        </div>

        <div className="space-y-4">
          {sections.map((sec) => (
            <div key={sec.title} className="border-b border-slate-100 pb-3 last:border-b-0">
              <h4 className="text-sm font-semibold text-slate-900">{sec.title}</h4>
              <p className="text-xs text-slate-700 leading-relaxed mt-1">{sec.body}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
