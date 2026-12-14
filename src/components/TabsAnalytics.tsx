import React, { useMemo, useState } from 'react';
import {
  computeCorrelationMatrix,
  computeKaplanMeierCurve,
  SNAPSHOT_OPTIONS,
} from '../engine/analyticsEngine';
import { toCsvString } from '../engine/syntheticAndValidation';
import type {
  EvidenceCase,
  MilestoneRetention,
  MLComparisonResult,
  PreparedEmployee,
  ScorecardWeights,
  SnapshotKey,
} from '../types/hr';
import {
  CorrelationHeatmap,
  DonutRiskChart,
  GroupedBarChart,
  HorizontalBarChart,
  KaplanMeierChart,
  ScatterExperienceChart,
} from './Charts';

export function downloadTextFile(filename: string, content: string, mime = 'text/csv;charset=utf-8') {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

// ==============================================================================
// TAB 1: EXECUTIVE DASHBOARD
// ==============================================================================
export const ExecutiveDashboardTab: React.FC<{
  rows: PreparedEmployee[];
  ret90: MilestoneRetention;
  mlDay30: MLComparisonResult;
  minGroupSize: number;
  replacementCostInr?: number;
  isSynthetic: boolean;
}> = ({ rows, ret90, mlDay30, minGroupSize, isSynthetic }) => {
  const totalHires = rows.length;
  const activeCount = rows.filter((r) => r.Early_Exit_Flag === 0).length;
  const avgCompletion = rows.reduce((a, r) => a + r.activityCompletionPct, 0) / Math.max(1, totalHires);
  const avgScore = rows.reduce((a, r) => a + r.overallOnboardingScore, 0) / Math.max(1, totalHires);

  const highRiskCount = mlDay30.ok
    ? mlDay30.scoredRows.filter((r) => r.riskCategory === 'High Risk').length
    : 0;
  const highRiskPct = mlDay30.ok
    ? (highRiskCount / Math.max(1, mlDay30.scoredRows.length)) * 100
    : null;

  const deptStats = useMemo(() => {
    const map = new Map<string, PreparedEmployee[]>();
    rows.forEach((r) => {
      const arr = map.get(r.Department) ?? [];
      arr.push(r);
      map.set(r.Department, arr);
    });
    return Array.from(map.entries())
      .map(([dept, arr]) => ({
        dept,
        n: arr.length,
        completion: arr.reduce((a, r) => a + r.activityCompletionPct, 0) / arr.length,
        experience: arr.reduce((a, r) => a + r.experienceScorePct, 0) / arr.length,
        exits: arr.filter((r) => r.Early_Exit_Flag === 1).length,
      }))
      .sort((a, b) => a.dept.localeCompare(b.dept));
  }, [rows]);

  const kmAll = useMemo(() => computeKaplanMeierCurve(rows, 90), [rows]);

  const riskDist = useMemo(() => {
    if (!mlDay30.ok) return [];
    const low = mlDay30.scoredRows.filter((r) => r.riskCategory === 'Low Risk').length;
    const med = mlDay30.scoredRows.filter((r) => r.riskCategory === 'Medium Risk').length;
    const high = mlDay30.scoredRows.filter((r) => r.riskCategory === 'High Risk').length;
    return [
      { label: 'Low Risk', count: low, color: '#16a34a' },
      { label: 'Medium Risk', count: med, color: '#d97706' },
      { label: 'High Risk', count: high, color: '#dc2626' },
    ];
  }, [mlDay30]);

  const milestoneData = [
    { label: 'Pre-Board', v1: (rows.filter((r) => r.Pre_Boarding_Done === 1).length / Math.max(1, totalHires)) * 100 },
    { label: 'Day-1 IT', v1: (rows.filter((r) => r.IT_Setup_Day1 === 1).length / Math.max(1, totalHires)) * 100 },
    { label: 'Buddy', v1: (rows.filter((r) => r.Buddy_Assigned === 1).length / Math.max(1, totalHires)) * 100 },
    { label: 'Day-15', v1: (rows.filter((r) => r.Day15_Checkin_Completed === 1).length / Math.max(1, totalHires)) * 100 },
    { label: 'Day-30', v1: (rows.filter((r) => r.Day30_Checkin_Completed === 1).length / Math.max(1, totalHires)) * 100 },
    { label: 'Day-60', v1: (rows.filter((r) => r.Day60_Checkin_Completed === 1).length / Math.max(1, totalHires)) * 100 },
    { label: 'Day-90', v1: (rows.filter((r) => r.Day90_Checkin_Completed === 1).length / Math.max(1, totalHires)) * 100 },
  ];

  const earlyExitsTotal = rows.filter((r) => r.Early_Exit_Flag === 1).length;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h3 className="text-lg font-semibold text-slate-900">Executive Onboarding &amp; Retention Overview</h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Showing {totalHires} records · {isSynthetic ? 'Mode A: Synthetic Indian Corporate Dataset' : 'Mode B: Uploaded Organisational CSV'} · 90-day retention excludes immature hires
          </p>
        </div>
      </div>

      {/* 4 Primary KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Total New Hires</div>
          <div className="text-2xl font-semibold text-slate-900 font-mono-num mt-1">{totalHires}</div>
          <div className="text-xs text-slate-600 mt-1 font-mono-num">
            Active: {activeCount} · Early Exits: {earlyExitsTotal}
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Onboarding Completion Rate</div>
          <div className="text-2xl font-semibold text-slate-900 font-mono-num mt-1">
            {avgCompletion.toFixed(1)}%
          </div>
          <div className="text-xs text-slate-600 mt-1 font-mono-num">
            Weighted Score: {avgScore.toFixed(1)} / 100
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">90-Day Retention Rate</div>
          <div className="text-2xl font-semibold text-slate-900 font-mono-num mt-1">
            {ret90.rate !== null ? `${ret90.rate.toFixed(1)}%` : 'Insufficient Maturity'}
          </div>
          <div className="text-xs text-slate-600 mt-1 font-mono-num">
            Mature n={ret90.eligible} · Censored={ret90.censored}
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">High-Risk Employee %</div>
          <div className="text-2xl font-semibold text-slate-900 font-mono-num mt-1">
            {highRiskPct !== null ? `${highRiskPct.toFixed(1)}%` : 'N/A'}
          </div>
          <div className="text-xs text-slate-600 mt-1">
            {mlDay30.ok ? `${mlDay30.bestModel} · Day-30 Snapshot` : 'Need >=30 rows & >=6 exits'}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <GroupedBarChart
          title="Onboarding Completion vs. Employee Experience by Department"
          data={deptStats
            .filter((d) => d.n >= minGroupSize || deptStats.every((x) => x.n < minGroupSize))
            .map((d) => ({
              label: d.dept,
              v1: d.completion,
              v2: d.experience,
              subLabel: `n=${d.n}`,
            }))}
          name1="Activity Completion"
          name2="Experience Score"
        />
        <HorizontalBarChart
          title="Observed Early-Exit Rate by Department (%)"
          items={deptStats.map((d) => ({
            label: d.dept,
            value: Number(((d.exits / Math.max(1, d.n)) * 100).toFixed(1)),
            note: `${d.exits}/${d.n} exits`,
          }))}
          color="#dc2626"
          valueSuffix="%"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <KaplanMeierChart
          title="90-Day Kaplan-Meier Retention Curve (Right-Censored)"
          series={[{ name: 'All Filtered Hires', color: '#0f4c81', points: kmAll }]}
        />
        <GroupedBarChart
          title="Milestone Activity Completion Across Cohort (%)"
          data={milestoneData}
          name1="Completed"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {mlDay30.ok ? (
          <DonutRiskChart
            title="Early-Exit Risk Category Distribution (Day-30 Snapshot)"
            items={riskDist}
          />
        ) : (
          <div className="bg-white border border-slate-200 rounded-lg p-4 text-xs text-slate-600">
            Risk category chart requires at least 30 records and 6 outcome events per class.
          </div>
        )}
        {mlDay30.ok ? (
          <HorizontalBarChart
            title={`Top Predictive Drivers (${mlDay30.bestModel} · Day-30)`}
            items={mlDay30.importance.slice(0, 8).map((i) => ({
              label: i.feature,
              value: Number(i.importance.toFixed(3)),
            }))}
            color="#0f4c81"
          />
        ) : (
          <div className="bg-white border border-slate-200 rounded-lg p-4 text-xs text-slate-600">
            Feature importance requires sufficient training records.
          </div>
        )}
      </div>

    </div>
  );
};

// ==============================================================================
// TAB 2: EMPLOYEE ONBOARDING SCORECARD
// ==============================================================================
export const ScorecardTab: React.FC<{
  rows: PreparedEmployee[];
  weights: ScorecardWeights;
  setWeights: React.Dispatch<React.SetStateAction<ScorecardWeights>>;
}> = ({ rows, weights, setWeights }) => {
  const n = Math.max(1, rows.length);
  const avgOverall = rows.reduce((a, r) => a + r.overallOnboardingScore, 0) / n;
  const avgAct = rows.reduce((a, r) => a + r.activityCompletionPct, 0) / n;
  const avgExp5 = rows.reduce((a, r) => a + r.experienceScore5, 0) / n;

  const dimensions = [
    { key: 'preBoarding' as const, label: '1. Pre-Boarding Completion', done: rows.filter((r) => r.Pre_Boarding_Done === 1).length },
    { key: 'itSetup' as const, label: '2. Day-1 IT Readiness', done: rows.filter((r) => r.IT_Setup_Day1 === 1).length },
    { key: 'buddy' as const, label: '3. Buddy Assignment', done: rows.filter((r) => r.Buddy_Assigned === 1).length },
    { key: 'day15' as const, label: '4. Day-15 Manager Check-In', done: rows.filter((r) => r.Day15_Checkin_Completed === 1).length },
    { key: 'day30' as const, label: '5. Day-30 Manager Check-In', done: rows.filter((r) => r.Day30_Checkin_Completed === 1).length },
    { key: 'day60' as const, label: '6. Day-60 Manager Check-In', done: rows.filter((r) => r.Day60_Checkin_Completed === 1).length },
    { key: 'day90' as const, label: '7. Day-90 Manager Check-In', done: rows.filter((r) => r.Day90_Checkin_Completed === 1).length },
  ];

  const fbDone = rows.filter(
    (r) => (r.Goal_Clarity_Score ?? 0) >= 3.5 && (r.Employee_Satisfaction_Score ?? 0) >= 3.5
  ).length;
  const fbScorePct =
    ((rows.reduce((a, r) => a + (r.Goal_Clarity_Score ?? 3) + (r.Employee_Satisfaction_Score ?? 3), 0) /
      (2 * n)) *
      20);

  const deptBreakdown = useMemo(() => {
    const map = new Map<string, PreparedEmployee[]>();
    rows.forEach((r) => {
      const arr = map.get(r.Department) ?? [];
      arr.push(r);
      map.set(r.Department, arr);
    });
    return Array.from(map.entries())
      .map(([dept, arr]) => ({
        dept,
        employees: arr.length,
        overall: arr.reduce((a, r) => a + r.overallOnboardingScore, 0) / arr.length,
        activityPct: arr.reduce((a, r) => a + r.activityCompletionPct, 0) / arr.length,
        exp5: arr.reduce((a, r) => a + r.experienceScore5, 0) / arr.length,
        completedTasks: arr.reduce((a, r) => a + r.completedActivities, 0),
        pendingTasks: arr.reduce((a, r) => a + r.pendingActivities, 0),
      }))
      .sort((a, b) => a.dept.localeCompare(b.dept));
  }, [rows]);

  const exportScorecard = () => {
    const headers = [
      'Hire_ID',
      'Department',
      'Job_Level',
      'Hire_Date',
      'Completed_Activities',
      'Pending_Activities',
      'Activity_Completion_Pct',
      'Experience_Score_5',
      'Overall_Onboarding_Score',
      'Onboarding_Status',
    ];
    const data = rows.map((r) => ({
      Hire_ID: r.Hire_ID,
      Department: r.Department,
      Job_Level: r.Job_Level,
      Hire_Date: r.Hire_Date,
      Completed_Activities: r.completedActivities,
      Pending_Activities: r.pendingActivities,
      Activity_Completion_Pct: r.activityCompletionPct.toFixed(1),
      Experience_Score_5: r.experienceScore5.toFixed(2),
      Overall_Onboarding_Score: r.overallOnboardingScore.toFixed(1),
      Onboarding_Status: r.onboardingStatus,
    }));
    downloadTextFile('hr11_onboarding_scorecard.csv', toCsvString(headers, data));
  };

  return (
    <div className="space-y-6">
      <div className="bg-sky-50 border border-sky-200 rounded-lg p-3.5 text-xs text-sky-950">
        <strong>Activity Completion vs. Employee Experience:</strong> Completing administrative checklist items does not automatically mean the new hire had a supportive experience. Both dimensions are computed and displayed independently.
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500">Weighted Overall Onboarding Score</div>
          <div className="text-2xl font-semibold text-slate-900 font-mono-num mt-1">{avgOverall.toFixed(1)} / 100</div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500">Activity Completion Rate (Checklist)</div>
          <div className="text-2xl font-semibold text-slate-900 font-mono-num mt-1">{avgAct.toFixed(1)}%</div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500">Employee Experience Score</div>
          <div className="text-2xl font-semibold text-slate-900 font-mono-num mt-1">
            {avgExp5.toFixed(2)} / 5.0 <span className="text-sm text-slate-500">({(avgExp5 * 20).toFixed(1)}%)</span>
          </div>
        </div>
      </div>

      {/* Configurable Weights & 8-Dimension Table */}
      <div className="bg-white border border-slate-200 rounded-lg p-4">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <h4 className="text-sm font-semibold text-slate-900">8-Dimension Onboarding Scorecard (Configurable Weights)</h4>
          <button
            onClick={exportScorecard}
            className="px-3 py-1.5 text-xs font-medium text-white bg-[#0f4c81] rounded-md hover:bg-slate-800 transition-colors cursor-pointer"
          >
            Export Scorecard CSV
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 text-left font-medium">Dimension</th>
                <th className="py-2 text-left font-medium">Weight</th>
                <th className="py-2 text-right font-medium">Score (%)</th>
                <th className="py-2 text-right font-medium">Completed</th>
                <th className="py-2 text-right font-medium">Pending</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {dimensions.map((d) => (
                <tr key={d.key} className="hover:bg-slate-50">
                  <td className="py-2 text-slate-800 font-medium">{d.label}</td>
                  <td className="py-2">
                    <input
                      type="range"
                      min={0}
                      max={30}
                      value={weights[d.key]}
                      onChange={(e) =>
                        setWeights((prev) => ({ ...prev, [d.key]: Number(e.target.value) }))
                      }
                      className="w-24 align-middle accent-[#0f4c81]"
                    />
                    <span className="ml-2 font-mono-num text-slate-600">{weights[d.key]}</span>
                  </td>
                  <td className="py-2 text-right font-mono-num">{((d.done / n) * 100).toFixed(1)}%</td>
                  <td className="py-2 text-right font-mono-num text-emerald-700">{d.done}</td>
                  <td className="py-2 text-right font-mono-num text-amber-700">{rows.length - d.done}</td>
                </tr>
              ))}
              <tr className="hover:bg-slate-50">
                <td className="py-2 text-slate-800 font-medium">8. Employee Feedback &amp; Goal Clarity</td>
                <td className="py-2">
                  <input
                    type="range"
                    min={0}
                    max={30}
                    value={weights.feedbackGoal}
                    onChange={(e) =>
                      setWeights((prev) => ({ ...prev, feedbackGoal: Number(e.target.value) }))
                    }
                    className="w-24 align-middle accent-[#0f4c81]"
                  />
                  <span className="ml-2 font-mono-num text-slate-600">{weights.feedbackGoal}</span>
                </td>
                <td className="py-2 text-right font-mono-num">{fbScorePct.toFixed(1)}%</td>
                <td className="py-2 text-right font-mono-num text-emerald-700">{fbDone}</td>
                <td className="py-2 text-right font-mono-num text-amber-700">{rows.length - fbDone}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <ScatterExperienceChart
          title="Activity Completion (%) vs. Employee Experience Score (1-5)"
          points={rows.map((r) => ({
            x: r.activityCompletionPct,
            y: r.experienceScore5,
            status: r.onboardingStatus,
            label: `${r.Hire_ID} (${r.Department}): Act ${r.activityCompletionPct.toFixed(0)}%, Exp ${r.experienceScore5.toFixed(2)}`,
          }))}
        />

        <div className="bg-white border border-slate-200 rounded-lg p-4 overflow-x-auto">
          <h4 className="text-sm font-semibold text-slate-900 mb-3">Department-Wise Scorecard</h4>
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 text-left font-medium">Department</th>
                <th className="py-2 text-right font-medium">Hires</th>
                <th className="py-2 text-right font-medium">Overall</th>
                <th className="py-2 text-right font-medium">Activity %</th>
                <th className="py-2 text-right font-medium">Exp / 5</th>
                <th className="py-2 text-right font-medium">Done / Pend</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {deptBreakdown.map((d) => (
                <tr key={d.dept} className="hover:bg-slate-50">
                  <td className="py-2 font-medium text-slate-800">{d.dept}</td>
                  <td className="py-2 text-right font-mono-num">{d.employees}</td>
                  <td className="py-2 text-right font-mono-num">{d.overall.toFixed(1)}</td>
                  <td className="py-2 text-right font-mono-num">{d.activityPct.toFixed(1)}%</td>
                  <td className="py-2 text-right font-mono-num">{d.exp5.toFixed(2)}</td>
                  <td className="py-2 text-right font-mono-num">
                    {d.completedTasks} / {d.pendingTasks}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="bg-white border border-slate-200 rounded-lg p-4 overflow-x-auto">
        <h4 className="text-sm font-semibold text-slate-900 mb-3">Employee-Level Onboarding Status (First 40 Rows Shown; Export for Full)</h4>
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-slate-200 text-slate-500">
              <th className="py-2 text-left font-medium">Hire ID</th>
              <th className="py-2 text-left font-medium">Dept</th>
              <th className="py-2 text-left font-medium">Level</th>
              <th className="py-2 text-right font-medium">Done/Pend</th>
              <th className="py-2 text-right font-medium">Activity %</th>
              <th className="py-2 text-right font-medium">Exp (1-5)</th>
              <th className="py-2 text-right font-medium">Overall</th>
              <th className="py-2 text-left font-medium pl-3">Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {rows.slice(0, 40).map((r) => (
              <tr key={r.Hire_ID} className="hover:bg-slate-50">
                <td className="py-2 font-mono-num text-slate-900">{r.Hire_ID}</td>
                <td className="py-2 text-slate-700">{r.Department}</td>
                <td className="py-2 text-slate-600">{r.Job_Level}</td>
                <td className="py-2 text-right font-mono-num">
                  {r.completedActivities} / {r.pendingActivities}
                </td>
                <td className="py-2 text-right font-mono-num">{r.activityCompletionPct.toFixed(1)}%</td>
                <td className="py-2 text-right font-mono-num">{r.experienceScore5.toFixed(2)}</td>
                <td className="py-2 text-right font-mono-num font-medium">{r.overallOnboardingScore.toFixed(1)}</td>
                <td
                  className={`py-2 pl-3 font-medium ${
                    r.onboardingStatus === 'On Track'
                      ? 'text-emerald-700'
                      : r.onboardingStatus === 'Partial Gaps'
                      ? 'text-amber-700'
                      : 'text-red-700'
                  }`}
                >
                  {r.onboardingStatus}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

// ==============================================================================
// TAB 3: RETENTION ANALYTICS
// ==============================================================================
export const RetentionTab: React.FC<{
  rows: PreparedEmployee[];
  ret30: MilestoneRetention;
  ret60: MilestoneRetention;
  ret90: MilestoneRetention;
  minGroupSize: number;
  computeMilestone: (r: PreparedEmployee[], d: number) => MilestoneRetention;
}> = ({ rows, ret30, ret60, ret90, minGroupSize, computeMilestone }) => {
  const earlyExits = rows.filter((r) => r.Early_Exit_Flag === 1);
  const earlyExitRate = (earlyExits.length / Math.max(1, rows.length)) * 100;

  const kmSeries = useMemo(() => {
    const palette = ['#0d9488', '#d97706', '#dc2626', '#6366f1', '#0284c7', '#475569'];
    const base = [{ name: 'All Hires', color: '#0f4c81', points: computeKaplanMeierCurve(rows, 90) }];
    const depts = Array.from(new Set(rows.map((r) => r.Department))).sort();
    depts.forEach((d, idx) => {
      const sub = rows.filter((r) => r.Department === d);
      if (sub.length >= minGroupSize) {
        base.push({
          name: d,
          color: palette[idx % palette.length],
          points: computeKaplanMeierCurve(sub, 90),
        });
      }
    });
    return base;
  }, [rows, minGroupSize]);

  const cohortRows = useMemo(() => {
    const map = new Map<string, PreparedEmployee[]>();
    rows.forEach((r) => {
      const arr = map.get(r.hireCohort) ?? [];
      arr.push(r);
      map.set(r.hireCohort, arr);
    });
    return Array.from(map.entries())
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([cohort, grp]) => {
        const c90 = computeMilestone(grp, 90);
        return {
          cohort,
          size: grp.length,
          eligible90: c90.eligible,
          censored: c90.censored,
          exits: grp.filter((r) => r.Early_Exit_Flag === 1).length,
          ret90: c90.rate,
        };
      });
  }, [rows, computeMilestone]);

  const exitReasons = useMemo(() => {
    const map = new Map<string, number>();
    earlyExits.forEach((r) => {
      const reason = r.Exit_Reason || 'Unspecified';
      map.set(reason, (map.get(reason) ?? 0) + 1);
    });
    return Array.from(map.entries())
      .map(([label, value]) => ({ label, value }))
      .sort((a, b) => b.value - a.value);
  }, [earlyExits]);

  return (
    <div className="space-y-6">
      <div className="bg-sky-50 border border-sky-200 rounded-lg p-3.5 text-xs text-sky-950">
        <strong>Observation Censoring Applied:</strong> Active employees who have not yet completed 30, 60, or 90 days from their Hire Date to the Observation Reference Date are right-censored and are <strong>never</strong> classified as retained at unreached milestones.
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          { label: '30-Day Retention', m: ret30 },
          { label: '60-Day Retention', m: ret60 },
          { label: '90-Day Retention', m: ret90 },
        ].map(({ label, m }) => (
          <div key={label} className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="text-xs text-slate-500">{label}</div>
            <div className="text-2xl font-semibold text-slate-900 font-mono-num mt-1">
              {m.rate !== null ? `${m.rate.toFixed(1)}%` : 'Insufficient Maturity'}
            </div>
            <div className="text-xs text-slate-600 mt-1 font-mono-num">
              Eligible n={m.eligible} · Censored={m.censored}
            </div>
          </div>
        ))}
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500">Observed Early-Exit Rate</div>
          <div className="text-2xl font-semibold text-slate-900 font-mono-num mt-1">
            {earlyExitRate.toFixed(1)}%
          </div>
          <div className="text-xs text-slate-600 mt-1 font-mono-num">
            Exits={earlyExits.length} of {rows.length}
          </div>
        </div>
      </div>

      <KaplanMeierChart
        title="Kaplan-Meier 90-Day Survival Curve (Overall & Department Comparison)"
        series={kmSeries}
      />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="bg-white border border-slate-200 rounded-lg p-4 overflow-x-auto">
          <h4 className="text-sm font-semibold text-slate-900 mb-3">Monthly Hiring Cohort Comparison &amp; Observation Maturity</h4>
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 text-left font-medium">Cohort</th>
                <th className="py-2 text-right font-medium">Size</th>
                <th className="py-2 text-right font-medium">Mature 90d</th>
                <th className="py-2 text-right font-medium">Censored</th>
                <th className="py-2 text-right font-medium">Exits</th>
                <th className="py-2 text-right font-medium">90d Ret %</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {cohortRows.map((c) => (
                <tr key={c.cohort} className="hover:bg-slate-50">
                  <td className="py-2 font-mono-num text-slate-800">{c.cohort}</td>
                  <td className="py-2 text-right font-mono-num">{c.size}</td>
                  <td className="py-2 text-right font-mono-num">{c.eligible90}</td>
                  <td className="py-2 text-right font-mono-num text-slate-500">{c.censored}</td>
                  <td className="py-2 text-right font-mono-num text-red-700">{c.exits}</td>
                  <td className="py-2 text-right font-mono-num font-medium">
                    {c.ret90 !== null ? `${c.ret90.toFixed(1)}%` : 'Immature'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <HorizontalBarChart
          title="Reported Early-Exit Reasons"
          items={exitReasons}
          color="#b91c1c"
          valueSuffix=" exits"
        />
      </div>
    </div>
  );
};

// ==============================================================================
// TAB 4: EARLY-EXIT RISK PREDICTOR
// ==============================================================================
export const RiskPredictorTab: React.FC<{
  snapshot: SnapshotKey;
  setSnapshot: (s: SnapshotKey) => void;
  mlResult: MLComparisonResult;
}> = ({ snapshot, setSnapshot, mlResult }) => {
  return (
    <div className="space-y-6">
      <div className="bg-amber-50 border border-amber-200 rounded-lg p-3.5 text-xs text-amber-950">
        <strong>Model Governance &amp; Responsible AI Safeguards:</strong> Exit_Date, Exit_Reason, Early_Exit_Flag, and future check-in milestones beyond the selected snapshot are strictly excluded to prevent target leakage. Synthetic model accuracy/F1 demonstrates workflow feasibility and must never be claimed as real-world validity. Risk scores support proactive HR check-ins only and must never automate termination or disciplinary action.
      </div>

      <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <label className="block text-xs font-medium text-slate-600 mb-1">
            Select Leakage-Free Prediction Snapshot
          </label>
          <select
            value={snapshot}
            onChange={(e) => setSnapshot(e.target.value as SnapshotKey)}
            className="text-xs border border-slate-300 rounded-md px-3 py-2 bg-white text-slate-900"
          >
            {SNAPSHOT_OPTIONS.map((opt) => (
              <option key={opt.key} value={opt.key}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
        {mlResult.ok && (
          <div className="text-xs text-slate-600 font-mono-num">
            Eligible n={mlResult.nSamples} · Early Exits={mlResult.nPos} ({mlResult.imbalancePct}%) · Retained={mlResult.nNeg}
          </div>
        )}
      </div>

      {!mlResult.ok ? (
        <div className="bg-amber-50 border border-amber-200 rounded-lg p-4 text-sm text-amber-900">
          {mlResult.reason}
        </div>
      ) : (
        <>
          <div className="bg-white border border-slate-200 rounded-lg p-4 overflow-x-auto">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <h4 className="text-sm font-semibold text-slate-900">
                Classification Model Comparison (Selected via F1, Recall &amp; ROC-AUC — Not Accuracy Alone)
              </h4>
              <span className="text-xs font-medium text-emerald-800">
                Recommended Model: {mlResult.bestModel}
              </span>
            </div>
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 text-left font-medium">Model</th>
                  <th className="py-2 text-right font-medium">Accuracy</th>
                  <th className="py-2 text-right font-medium">Precision</th>
                  <th className="py-2 text-right font-medium">Recall</th>
                  <th className="py-2 text-right font-medium">F1-Score</th>
                  <th className="py-2 text-right font-medium">ROC-AUC</th>
                  <th className="py-2 text-right font-medium">Stratified CV F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {mlResult.metrics.map((m) => (
                  <tr
                    key={m.model}
                    className={m.model === mlResult.bestModel ? 'bg-sky-50/60 font-medium' : ''}
                  >
                    <td className="py-2 text-slate-900">
                      {m.model} {m.model === mlResult.bestModel ? '(Selected)' : ''}
                    </td>
                    <td className="py-2 text-right font-mono-num">{m.accuracy.toFixed(3)}</td>
                    <td className="py-2 text-right font-mono-num">{m.precision.toFixed(3)}</td>
                    <td className="py-2 text-right font-mono-num">{m.recall.toFixed(3)}</td>
                    <td className="py-2 text-right font-mono-num">{m.f1Score.toFixed(3)}</td>
                    <td className="py-2 text-right font-mono-num">
                      {m.rocAuc !== null ? m.rocAuc.toFixed(3) : 'N/A'}
                    </td>
                    <td className="py-2 text-right font-mono-num">{m.cvF1Mean.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {mlResult.metrics.some((m) => m.f1Score >= 0.98 || (m.rocAuc ?? 0) >= 0.98) && (
              <div className="mt-3 bg-amber-50 border border-amber-200 rounded p-2.5 text-xs text-amber-950">
                <strong>Leakage / Perfect-Separation Audit Alert:</strong> Near-perfect classification metrics (&ge; 0.98) detected. Verify whether missed check-in flags (e.g., Day15 or Day30 completion = 0) reflect retrospective post-exit non-logging rather than true prospective predictors.
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <h4 className="text-sm font-semibold text-slate-900 mb-3">
                Test-Set Confusion Matrix ({mlResult.bestModel})
              </h4>
              {(() => {
                const cm = mlResult.confusionMatrices[mlResult.bestModel];
                return (
                  <table className="w-full text-xs border border-slate-200 text-center">
                    <thead>
                      <tr className="bg-slate-50 border-b border-slate-200">
                        <th className="p-2 text-left text-slate-500">Actual \ Predicted</th>
                        <th className="p-2 text-slate-700">Pred Retained (0)</th>
                        <th className="p-2 text-slate-700">Pred Early Exit (1)</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr className="border-b border-slate-200">
                        <td className="p-2 text-left font-medium text-slate-700">Actual Retained (0)</td>
                        <td className="p-3 font-mono-num text-base font-semibold bg-emerald-50 text-emerald-900">
                          {cm[0][0]}
                        </td>
                        <td className="p-3 font-mono-num text-base bg-amber-50 text-amber-900">
                          {cm[0][1]}
                        </td>
                      </tr>
                      <tr>
                        <td className="p-2 text-left font-medium text-slate-700">Actual Early Exit (1)</td>
                        <td className="p-3 font-mono-num text-base bg-amber-50 text-amber-900">
                          {cm[1][0]}
                        </td>
                        <td className="p-3 font-mono-num text-base font-semibold bg-sky-50 text-sky-900">
                          {cm[1][1]}
                        </td>
                      </tr>
                    </tbody>
                  </table>
                );
              })()}
            </div>

            <HorizontalBarChart
              title={`Feature Importance / Coefficient Magnitude (${mlResult.bestModel})`}
              items={mlResult.importance.slice(0, 10).map((f) => ({
                label: f.feature,
                value: Number(f.importance.toFixed(3)),
              }))}
              color="#0f4c81"
            />
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4 overflow-x-auto">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <h4 className="text-sm font-semibold text-slate-900">
                Individual Early-Exit Risk Scores &amp; Contributing Factors
              </h4>
              <button
                onClick={() => {
                  const headers = [
                    'Hire_ID',
                    'Department',
                    'Job_Level',
                    'Risk_Probability',
                    'Risk_Category',
                    'Contributing_Factors',
                    'Early_Exit_Flag',
                  ];
                  const data = mlResult.scoredRows.map((r) => ({
                    Hire_ID: r.hireId,
                    Department: r.department,
                    Job_Level: r.jobLevel,
                    Risk_Probability: r.riskProbability,
                    Risk_Category: r.riskCategory,
                    Contributing_Factors: r.contributingFactors,
                    Early_Exit_Flag: r.earlyExitFlag,
                  }));
                  downloadTextFile('hr11_early_exit_risk_predictions.csv', toCsvString(headers, data));
                }}
                className="px-3 py-1.5 text-xs font-medium text-white bg-[#0f4c81] rounded-md hover:bg-slate-800 transition-colors cursor-pointer"
              >
                Export Risk Predictions CSV
              </button>
            </div>
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 text-left font-medium">Hire ID</th>
                  <th className="py-2 text-left font-medium">Dept</th>
                  <th className="py-2 text-left font-medium">Level</th>
                  <th className="py-2 text-right font-medium">Risk %</th>
                  <th className="py-2 text-left font-medium pl-3">Risk Band</th>
                  <th className="py-2 text-left font-medium">Contributing Factors</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {mlResult.scoredRows.slice(0, 40).map((r) => (
                  <tr key={r.hireId} className="hover:bg-slate-50">
                    <td className="py-2 font-mono-num text-slate-900">{r.hireId}</td>
                    <td className="py-2 text-slate-700">{r.department}</td>
                    <td className="py-2 text-slate-600">{r.jobLevel}</td>
                    <td className="py-2 text-right font-mono-num font-medium">{r.riskProbability.toFixed(1)}%</td>
                    <td
                      className={`py-2 pl-3 font-medium ${
                        r.riskCategory === 'High Risk'
                          ? 'text-red-700'
                          : r.riskCategory === 'Medium Risk'
                          ? 'text-amber-700'
                          : 'text-emerald-700'
                      }`}
                    >
                      {r.riskCategory}
                    </td>
                    <td className="py-2 text-slate-600">{r.contributingFactors}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
};

// ==============================================================================
// TAB 5: ROOT CAUSE ANALYSIS
// ==============================================================================
export const RootCauseTab: React.FC<{
  rows: PreparedEmployee[];
  cases: EvidenceCase[];
}> = ({ rows, cases }) => {
  const corr = useMemo(() => computeCorrelationMatrix(rows), [rows]);
  const [openId, setOpenId] = useState<string>(cases[0]?.id ?? 'EVID-01');

  return (
    <div className="space-y-6">
      <div className="bg-amber-50 border border-amber-200 rounded-lg p-3.5 text-xs text-amber-950">
        <strong>Correlation Is Not Causation:</strong> Observed statistical associations highlight onboarding friction areas for structured HR verification; they do not prove single-factor causation.
      </div>

      <CorrelationHeatmap
        title="Onboarding Indicators & Early-Exit Pearson Correlation Matrix"
        labels={corr.labels}
        matrix={corr.matrix}
      />

      <div className="space-y-3">
        <h4 className="text-sm font-semibold text-slate-900">Structured 7-Point Root Cause Investigations</h4>
        {cases.map((c) => {
          const isOpen = openId === c.id;
          return (
            <div key={c.id} className="bg-white border border-slate-200 rounded-lg">
              <button
                onClick={() => setOpenId(isOpen ? '' : c.id)}
                className="w-full px-4 py-3 text-left flex items-center justify-between gap-4 hover:bg-slate-50 cursor-pointer"
              >
                <span className="text-sm font-medium text-slate-900">
                  {c.id}: {c.title}
                </span>
                <span className="text-xs font-mono-num text-slate-600 shrink-0">
                  Affected: {c.affectedN}/{c.cohortN} ({c.affectedPct}%) · {isOpen ? 'Hide' : 'Inspect'}
                </span>
              </button>
              {isOpen && (
                <div className="px-4 pb-4 pt-2 border-t border-slate-100 text-xs text-slate-700 space-y-2">
                  <p>
                    <strong>1. Observed Pattern:</strong> {c.aiObservation}
                  </p>
                  <p>
                    <strong>2. Supporting Data:</strong>{' '}
                    {!c.stat.valid
                      ? c.stat.reason
                      : c.stat.kind === 'mean_diff'
                      ? `${c.groupALabel} mean = ${c.stat.mean1.toFixed(2)} (n=${c.stat.n1}) vs. ${c.groupBLabel} mean = ${c.stat.mean2.toFixed(2)} (n=${c.stat.n2}), diff = ${c.stat.diff >= 0 ? '+' : ''}${c.stat.diff.toFixed(2)} (95% CI: [${c.stat.ciLow.toFixed(2)}, ${c.stat.ciHigh.toFixed(2)}], p=${c.stat.pValue.toFixed(4)}).`
                      : c.stat.kind === 'prop_diff'
                      ? `${c.groupALabel} = ${c.stat.rate1.toFixed(1)}% (n=${c.stat.n1}) vs. ${c.groupBLabel} = ${c.stat.rate2.toFixed(1)}% (n=${c.stat.n2}), diff = ${c.stat.diffPp >= 0 ? '+' : ''}${c.stat.diffPp.toFixed(1)} pp (p=${c.stat.pValue.toFixed(4)}).`
                      : `Pearson r = ${c.stat.r.toFixed(3)} (n=${c.stat.n}, p=${c.stat.pValue.toFixed(4)}).`}
                  </p>
                  <p>
                    <strong>3. Number of Affected Employees:</strong> {c.affectedN}
                  </p>
                  <p>
                    <strong>4. Percentage of Relevant Cohort:</strong> {c.affectedPct}%
                  </p>
                  <p>
                    <strong>5. Possible HR Explanation:</strong> {c.hrExplanation}
                  </p>
                  <div>
                    <strong>6. Alternative Explanations:</strong>
                    <ul className="list-disc pl-5 mt-1 space-y-0.5">
                      {c.alternatives.map((alt) => (
                        <li key={alt}>{alt}</li>
                      ))}
                    </ul>
                  </div>
                  <p>
                    <strong>7. Additional Information Needed to Confirm:</strong> {c.additionalInfo}
                  </p>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};

// ==============================================================================
// TAB 6: SLA COMPLIANCE
// ==============================================================================
export const SlaComplianceTab: React.FC<{ rows: PreparedEmployee[] }> = ({ rows }) => {
  const [targets, setTargets] = useState({
    preBoarding: 90,
    itSetup: 95,
    buddy: 90,
    day15: 88,
    day30: 85,
    day60: 80,
    day90: 80,
  });

  const slaSpecs = [
    { key: 'preBoarding' as const, label: 'Pre-Boarding Before Joining', minDays: 0, get: (r: PreparedEmployee) => r.Pre_Boarding_Done === 1 },
    { key: 'itSetup' as const, label: 'IT Setup by Day-1', minDays: 1, get: (r: PreparedEmployee) => r.IT_Setup_Day1 === 1 },
    { key: 'buddy' as const, label: 'Buddy Assignment by Day-1', minDays: 1, get: (r: PreparedEmployee) => r.Buddy_Assigned === 1 },
    { key: 'day15' as const, label: 'First Manager Check-In by Day-15', minDays: 15, get: (r: PreparedEmployee) => r.Day15_Checkin_Completed === 1 },
    { key: 'day30' as const, label: 'Day-30 Feedback Completion', minDays: 30, get: (r: PreparedEmployee) => r.Day30_Checkin_Completed === 1 },
    { key: 'day60' as const, label: 'Day-60 Progress Review', minDays: 60, get: (r: PreparedEmployee) => r.Day60_Checkin_Completed === 1 },
    { key: 'day90' as const, label: 'Day-90 Onboarding Evaluation', minDays: 90, get: (r: PreparedEmployee) => r.Day90_Checkin_Completed === 1 },
  ];

  const slaRows = slaSpecs.map((spec) => {
    const elig = rows.filter((r) => r.tenureWindowDays >= spec.minDays);
    const done = elig.filter(spec.get).length;
    const actual = elig.length > 0 ? (done / elig.length) * 100 : 0;
    const target = targets[spec.key];
    const variance = actual - target;
    return {
      milestone: spec.label,
      eligible: elig.length,
      target,
      actual,
      variance,
      pending: elig.length - done,
      status: variance >= 0 ? 'Compliant' : variance <= -10 ? 'Critical Breach' : 'Watch',
    };
  });

  const breaches = rows.filter(
    (r) => r.IT_Setup_Day1 === 0 || r.Pre_Boarding_Done === 0 || r.Buddy_Assigned === 0
  );

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h4 className="text-sm font-semibold text-slate-900">Configurable Onboarding SLA Targets (%)</h4>
          <button
            onClick={() => {
              const headers = ['SLA_Milestone', 'Eligible_Hires', 'SLA_Target_Pct', 'Actual_Completion_Pct', 'Variance_Pct', 'Pending_Count', 'Compliance_Status'];
              const data = slaRows.map((s) => ({
                SLA_Milestone: s.milestone,
                Eligible_Hires: s.eligible,
                SLA_Target_Pct: s.target,
                Actual_Completion_Pct: s.actual.toFixed(1),
                Variance_Pct: s.variance.toFixed(1),
                Pending_Count: s.pending,
                Compliance_Status: s.status,
              }));
              downloadTextFile('hr11_sla_compliance.csv', toCsvString(headers, data));
            }}
            className="px-3 py-1.5 text-xs font-medium text-white bg-[#0f4c81] rounded-md hover:bg-slate-800 transition-colors cursor-pointer"
          >
            Export SLA CSV
          </button>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-3 mb-4">
          {slaSpecs.map((spec) => (
            <div key={spec.key} className="border border-slate-200 rounded p-2">
              <label className="block text-[11px] text-slate-600 truncate" title={spec.label}>
                {spec.label}
              </label>
              <input
                type="number"
                min={50}
                max={100}
                value={targets[spec.key]}
                onChange={(e) =>
                  setTargets((prev) => ({
                    ...prev,
                    [spec.key]: Math.min(100, Math.max(50, Number(e.target.value) || 50)),
                  }))
                }
                className="mt-1 w-full text-xs font-mono-num border border-slate-300 rounded px-2 py-1"
              />
            </div>
          ))}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 text-left font-medium">SLA Milestone</th>
                <th className="py-2 text-right font-medium">Eligible</th>
                <th className="py-2 text-right font-medium">Target %</th>
                <th className="py-2 text-right font-medium">Actual %</th>
                <th className="py-2 text-right font-medium">Variance</th>
                <th className="py-2 text-right font-medium">Pending</th>
                <th className="py-2 text-left font-medium pl-3">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {slaRows.map((s) => (
                <tr key={s.milestone} className="hover:bg-slate-50">
                  <td className="py-2 font-medium text-slate-800">{s.milestone}</td>
                  <td className="py-2 text-right font-mono-num">{s.eligible}</td>
                  <td className="py-2 text-right font-mono-num">{s.target}%</td>
                  <td className="py-2 text-right font-mono-num">{s.actual.toFixed(1)}%</td>
                  <td className="py-2 text-right font-mono-num">
                    {s.variance >= 0 ? '+' : ''}
                    {s.variance.toFixed(1)}%
                  </td>
                  <td className="py-2 text-right font-mono-num">{s.pending}</td>
                  <td
                    className={`py-2 pl-3 font-medium ${
                      s.status === 'Compliant'
                        ? 'text-emerald-700'
                        : s.status === 'Watch'
                        ? 'text-amber-700'
                        : 'text-red-700'
                    }`}
                  >
                    {s.status}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <GroupedBarChart
        title="SLA Actual Completion vs. Target Threshold"
        data={slaRows.map((s) => ({
          label: s.milestone.split(' ').slice(0, 2).join(' '),
          v1: s.actual,
          v2: s.target,
          subLabel: `${s.pending} pend`,
        }))}
        name1="Actual %"
        name2="Target %"
      />

      <div className="bg-white border border-slate-200 rounded-lg p-4 overflow-x-auto">
        <h4 className="text-sm font-semibold text-slate-900 mb-3">
          Critical Day-1 / Pre-Boarding SLA Breaches ({breaches.length} Employees)
        </h4>
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-slate-200 text-slate-500">
              <th className="py-2 text-left font-medium">Hire ID</th>
              <th className="py-2 text-left font-medium">Department</th>
              <th className="py-2 text-left font-medium">Hire Date</th>
              <th className="py-2 text-center font-medium">Pre-Board</th>
              <th className="py-2 text-center font-medium">Day-1 IT</th>
              <th className="py-2 text-center font-medium">Buddy</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {breaches.slice(0, 30).map((b) => (
              <tr key={b.Hire_ID} className="hover:bg-slate-50">
                <td className="py-2 font-mono-num text-slate-900">{b.Hire_ID}</td>
                <td className="py-2 text-slate-700">{b.Department}</td>
                <td className="py-2 font-mono-num text-slate-600">{b.Hire_Date}</td>
                <td className={`py-2 text-center ${b.Pre_Boarding_Done === 1 ? 'text-emerald-700' : 'text-red-700 font-medium'}`}>
                  {b.Pre_Boarding_Done === 1 ? 'Done' : 'Breach'}
                </td>
                <td className={`py-2 text-center ${b.IT_Setup_Day1 === 1 ? 'text-emerald-700' : 'text-red-700 font-medium'}`}>
                  {b.IT_Setup_Day1 === 1 ? 'Ready' : 'Delayed'}
                </td>
                <td className={`py-2 text-center ${b.Buddy_Assigned === 1 ? 'text-emerald-700' : 'text-red-700 font-medium'}`}>
                  {b.Buddy_Assigned === 1 ? 'Assigned' : 'Missing'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
