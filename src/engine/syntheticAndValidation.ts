import type {
  AffectedRowDetail,
  EmployeeRecord,
  PreparedEmployee,
  QualityIssueSummary,
  QualityReport,
  ScorecardWeights,
} from '../types/hr';

export const REQUIRED_COLUMNS: (keyof EmployeeRecord)[] = [
  'Hire_ID',
  'Hire_Date',
  'Department',
  'Job_Level',
  'Employment_Type',
  'Pre_Boarding_Done',
  'IT_Setup_Day1',
  'Buddy_Assigned',
  'Goal_Clarity_Score',
  'Day15_Checkin_Completed',
  'Day30_Checkin_Completed',
  'Day30_Checkin_Score',
  'Day60_Checkin_Completed',
  'Day60_Checkin_Score',
  'Day90_Checkin_Completed',
  'Day90_Checkin_Score',
  'Manager_Engagement_Score',
  'Training_Completion_Percentage',
  'Employee_Satisfaction_Score',
  'Early_Exit_Flag',
  'Exit_Date',
  'Exit_Reason',
  'Current_Employment_Status',
];

const DEPARTMENTS = ['HR', 'IT', 'Finance', 'Sales', 'Marketing', 'Operations'];
const DEPT_WEIGHTS = [0.1, 0.28, 0.14, 0.2, 0.12, 0.16];
const JOB_LEVELS = ['Analyst / Associate', 'Executive', 'Senior Executive', 'Team Lead', 'Manager'];
const LEVEL_WEIGHTS = [0.3, 0.3, 0.22, 0.12, 0.06];
const EMPLOYMENT_TYPES = ['Full-Time', 'Campus Hire', 'Lateral Hire', 'Fixed-Term Contract'];
const EMP_WEIGHTS = [0.46, 0.2, 0.24, 0.1];
const EXIT_REASONS = [
  'Role Expectations Mismatch',
  'Delayed IT & Workspace Readiness',
  'Insufficient Manager Support',
  'Better Compensation Opportunity',
  'Cultural / Team Integration Gap',
  'Personal / Relocation Reasons',
];

function createSeededRng(seed: number) {
  let a = seed >>> 0;
  return () => {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleNormal(rng: () => number, mean: number, sd: number): number {
  const u1 = Math.max(1e-9, rng());
  const u2 = rng();
  const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  return mean + z * sd;
}

function weightedChoice<T>(rng: () => number, items: T[], weights: number[]): T {
  const sum = weights.reduce((acc, w) => acc + w, 0);
  let target = rng() * sum;
  for (let i = 0; i < items.length; i++) {
    target -= weights[i];
    if (target <= 0) return items[i];
  }
  return items[items.length - 1];
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function formatIsoDate(ms: number): string {
  const d = new Date(ms);
  const yyyy = d.getUTCFullYear();
  const mm = String(d.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(d.getUTCDate()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd}`;
}

export function parseIsoDateMs(val: string | undefined | null): number | null {
  if (!val) return null;
  const trimmed = String(val).trim();
  if (!trimmed) return null;
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(trimmed);
  if (match) {
    const y = Number(match[1]);
    const m = Number(match[2]);
    const d = Number(match[3]);
    const ms = Date.UTC(y, m - 1, d);
    const check = new Date(ms);
    if (check.getUTCFullYear() === y && check.getUTCMonth() === m - 1 && check.getUTCDate() === d) {
      return ms;
    }
    return null;
  }
  const parsed = Date.parse(trimmed);
  return Number.isNaN(parsed) ? null : parsed;
}

export function generateSyntheticDataset(
  nRecords = 150,
  seed = 42,
  referenceDateIso = '2026-03-31'
): EmployeeRecord[] {
  const rng = createSeededRng(seed);
  const refMs = parseIsoDateMs(referenceDateIso) ?? Date.UTC(2026, 2, 31);
  const dayMs = 86400000;
  const startMs = refMs - 210 * dayMs;
  const rows: EmployeeRecord[] = [];

  for (let idx = 1; idx <= nRecords; idx++) {
    const hireId = `IND-${2026000 + idx}`;
    const daysOffset = 5 + Math.floor(rng() * 201);
    const hireMs = startMs + daysOffset * dayMs;
    const obsDays = Math.floor((refMs - hireMs) / dayMs);

    const dept = weightedChoice(rng, DEPARTMENTS, DEPT_WEIGHTS);
    const level = weightedChoice(rng, JOB_LEVELS, LEVEL_WEIGHTS);
    const empType = weightedChoice(rng, EMPLOYMENT_TYPES, EMP_WEIGHTS);

    const deptItPenalty = dept === 'Sales' || dept === 'Operations' ? 0.14 : dept === 'IT' ? 0.04 : 0.08;
    const deptMgrBonus = dept === 'HR' || dept === 'Finance' ? 0.25 : dept === 'Sales' ? -0.25 : 0.0;

    const preBoarding = rng() < (0.82 - (empType === 'Fixed-Term Contract' ? 0.08 : 0.0)) ? 1 : 0;
    const itProb = clamp(0.86 - deptItPenalty - (preBoarding === 0 ? 0.08 : 0.0), 0.35, 0.95);
    const itDay1 = rng() < itProb ? 1 : 0;
    const buddyProb = clamp(0.78 - (dept === 'Sales' || dept === 'Operations' ? 0.14 : 0.0), 0.35, 0.92);
    const buddy = rng() < buddyProb ? 1 : 0;

    const mgrEng = clamp(sampleNormal(rng, 3.65 + deptMgrBonus + (preBoarding ? 0.25 : -0.25), 0.78), 1.0, 5.0);
    const goalClarity = clamp(
      sampleNormal(rng, 3.55 + (buddy ? 0.35 : -0.2) + 0.3 * (mgrEng - 3.5), 0.75),
      1.0,
      5.0
    );

    const d15Prob = clamp(0.76 + 0.09 * (mgrEng - 3.5), 0.4, 0.96);
    let d15Done = obsDays >= 15 && rng() < d15Prob ? 1 : 0;

    const d30Prob = clamp(0.72 + 0.1 * (mgrEng - 3.5) + (d15Done ? 0.06 : -0.1), 0.3, 0.95);
    let d30Done = obsDays >= 30 && rng() < d30Prob ? 1 : 0;
    const d30Score = clamp(
      sampleNormal(
        rng,
        3.45 + (itDay1 ? 0.48 : -0.58) + (buddy ? 0.28 : -0.22) + 0.25 * (goalClarity - 3.5),
        0.62
      ),
      1.0,
      5.0
    );

    const d60Prob = clamp(0.68 + 0.1 * (mgrEng - 3.5) + (d30Done ? 0.08 : -0.12), 0.25, 0.94);
    let d60Done = obsDays >= 60 && rng() < d60Prob ? 1 : 0;
    const d60Score = clamp(
      sampleNormal(rng, 0.55 * d30Score + 0.45 * goalClarity + 0.15 * (mgrEng - 3.5), 0.55),
      1.0,
      5.0
    );

    const d90Prob = clamp(0.64 + 0.11 * (mgrEng - 3.5) + (d60Done ? 0.08 : -0.12), 0.2, 0.92);
    let d90Done = obsDays >= 90 && rng() < d90Prob ? 1 : 0;
    const d90Score = clamp(
      sampleNormal(rng, 0.5 * d60Score + 0.5 * mgrEng + (d60Done ? 0.15 : -0.15), 0.52),
      1.0,
      5.0
    );

    const trainingPct = clamp(
      sampleNormal(
        rng,
        76.0 + (preBoarding ? 8.0 : -7.0) + (itDay1 ? 6.0 : -9.0) + 4.0 * (mgrEng - 3.5),
        14.0
      ),
      20.0,
      100.0
    );

    const satScore = clamp(
      sampleNormal(
        rng,
        0.34 * d30Score + 0.3 * goalClarity + 0.36 * mgrEng + (buddy ? 0.22 : -0.22),
        0.48
      ),
      1.0,
      5.0
    );

    const logit =
      -1.45 +
      (preBoarding === 0 ? 0.72 : -0.25) +
      (itDay1 === 0 ? 0.85 : -0.22) +
      (buddy === 0 ? 0.62 : -0.2) +
      -0.65 * (goalClarity - 3.3) +
      -0.7 * (mgrEng - 3.4) +
      -0.52 * (d30Score - 3.4) +
      -0.025 * (trainingPct - 75.0) +
      (dept === 'Sales' ? 0.38 : dept === 'HR' ? -0.25 : 0.0) +
      sampleNormal(rng, 0.0, 0.55);

    const exitProb = 1.0 / (1.0 + Math.exp(-logit));
    const exposureScale = Math.min(1.0, Math.max(0.18, obsDays / 90.0));
    let earlyExit = rng() < exitProb * exposureScale ? 1 : 0;

    let exitDateStr = '';
    let exitReason = '';
    let status = 'Active';

    if (earlyExit === 1 && obsDays >= 8) {
      const maxExitDay = Math.min(89, obsDays - 1);
      const exitOffset = 7 + Math.floor(rng() * Math.max(1, maxExitDay - 6));
      exitDateStr = formatIsoDate(hireMs + exitOffset * dayMs);
      const w = [1.0, 1.0, 1.0, 1.0, 1.0, 0.6];
      if (goalClarity < 3.0) w[0] += 2.2;
      if (itDay1 === 0) w[1] += 2.5;
      if (mgrEng < 3.0) w[2] += 2.3;
      if (buddy === 0) w[4] += 1.8;
      exitReason = weightedChoice(rng, EXIT_REASONS, w);
      status = 'Exited';
      if (exitOffset < 15) d15Done = 0;
      if (exitOffset < 30) d30Done = 0;
      if (exitOffset < 60) d60Done = 0;
      if (exitOffset < 90) d90Done = 0;
    } else {
      earlyExit = 0;
    }

    rows.push({
      Hire_ID: hireId,
      Hire_Date: formatIsoDate(hireMs),
      Department: dept,
      Job_Level: level,
      Employment_Type: empType,
      Pre_Boarding_Done: preBoarding,
      IT_Setup_Day1: itDay1,
      Buddy_Assigned: buddy,
      Goal_Clarity_Score: Number(goalClarity.toFixed(2)),
      Day15_Checkin_Completed: d15Done,
      Day30_Checkin_Completed: d30Done,
      Day30_Checkin_Score: Number(d30Score.toFixed(2)),
      Day60_Checkin_Completed: d60Done,
      Day60_Checkin_Score: Number(d60Score.toFixed(2)),
      Day90_Checkin_Completed: d90Done,
      Day90_Checkin_Score: Number(d90Score.toFixed(2)),
      Manager_Engagement_Score: Number(mgrEng.toFixed(2)),
      Training_Completion_Percentage: Number(trainingPct.toFixed(1)),
      Employee_Satisfaction_Score: Number(satScore.toFixed(2)),
      Early_Exit_Flag: earlyExit,
      Exit_Date: exitDateStr,
      Exit_Reason: exitReason,
      Current_Employment_Status: status,
    });
  }

  return rows;
}

export function parseCsvText(csvText: string): { headers: string[]; rows: Record<string, string>[] } {
  const lines: string[][] = [];
  let row: string[] = [];
  let field = '';
  let inQuotes = false;
  const text = csvText.replace(/^\uFEFF/, '');

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"' && text[i + 1] === '"') {
        field += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        field += ch;
      }
    } else {
      if (ch === '"') {
        inQuotes = true;
      } else if (ch === ',') {
        row.push(field.trim());
        field = '';
      } else if (ch === '\n' || ch === '\r') {
        if (ch === '\r' && text[i + 1] === '\n') i++;
        row.push(field.trim());
        if (row.some((cell) => cell !== '')) {
          lines.push(row);
        }
        row = [];
        field = '';
      } else {
        field += ch;
      }
    }
  }
  row.push(field.trim());
  if (row.some((cell) => cell !== '')) {
    lines.push(row);
  }

  if (lines.length === 0) return { headers: [], rows: [] };
  const headers = lines[0];
  const rows = lines.slice(1).map((vals) => {
    const obj: Record<string, string> = {};
    headers.forEach((h, idx) => {
      obj[h] = vals[idx] ?? '';
    });
    return obj;
  });
  return { headers, rows };
}

function normalizeBinary(val: unknown): number | null {
  if (val === null || val === undefined || val === '') return null;
  if (typeof val === 'number') {
    if (val === 0 || val === 1) return val;
    return null;
  }
  const s = String(val).trim().toLowerCase();
  if (['1', '1.0', 'yes', 'true', 'y', 'done', 'completed'].includes(s)) return 1;
  if (['0', '0.0', 'no', 'false', 'n', 'pending', 'not done'].includes(s)) return 0;
  return null;
}

function parseOptionalNumber(val: unknown): number | null {
  if (val === null || val === undefined || String(val).trim() === '') return null;
  const n = Number(val);
  return Number.isFinite(n) ? n : Number.NaN;
}

export function validateAndPrepareRecords(
  rawRows: Record<string, unknown>[],
  headersPresent: string[] | null,
  referenceDateIso: string,
  weights: ScorecardWeights
): { prepared: PreparedEmployee[]; qualityReport: QualityReport } {
  const actualHeaders =
    headersPresent ?? (rawRows.length > 0 ? Object.keys(rawRows[0]) : []);
  const missingColumns = REQUIRED_COLUMNS.filter((c) => !actualHeaders.includes(c));

  if (missingColumns.length > 0) {
    return {
      prepared: [],
      qualityReport: {
        validSchema: false,
        missingColumns: missingColumns as string[],
        issues: [
          {
            category: 'Missing Required Columns',
            count: missingColumns.length,
            resolution: `Add required columns to CSV: ${missingColumns.join(', ')}`,
          },
        ],
        affectedRows: [],
        totalRows: rawRows.length,
        cleanRows: 0,
      },
    };
  }

  const refMs = parseIsoDateMs(referenceDateIso) ?? Date.UTC(2026, 2, 31);
  const dayMs = 86400000;
  const issueCounts = new Map<string, { count: number; resolution: string }>();
  const affectedRows: AffectedRowDetail[] = [];
  const invalidRowSet = new Set<number>();

  const recordIssue = (
    category: string,
    resolution: string,
    rowNum: number,
    hireId: string,
    context: string,
    issueDetail: string
  ) => {
    const existing = issueCounts.get(category);
    if (existing) {
      existing.count += 1;
    } else {
      issueCounts.set(category, { count: 1, resolution });
    }
    affectedRows.push({ rowNum, hireId: hireId || '(Blank)', context, issueDetail });
    invalidRowSet.add(rowNum);
  };

  // Duplicate Hire_ID detection
  const idFreq = new Map<string, number>();
  rawRows.forEach((r) => {
    const id = String(r.Hire_ID ?? '').trim();
    if (id) idFreq.set(id, (idFreq.get(id) ?? 0) + 1);
  });

  const binaryFields: (keyof EmployeeRecord)[] = [
    'Pre_Boarding_Done',
    'IT_Setup_Day1',
    'Buddy_Assigned',
    'Day15_Checkin_Completed',
    'Day30_Checkin_Completed',
    'Day60_Checkin_Completed',
    'Day90_Checkin_Completed',
    'Early_Exit_Flag',
  ];

  const score1to5Fields: (keyof EmployeeRecord)[] = [
    'Goal_Clarity_Score',
    'Day30_Checkin_Score',
    'Day60_Checkin_Score',
    'Day90_Checkin_Score',
    'Manager_Engagement_Score',
    'Employee_Satisfaction_Score',
  ];

  const preparedBase = rawRows.map((raw, idx) => {
    const rowNum = idx + 1;
    const hireId = String(raw.Hire_ID ?? '').trim();
    const dept = String(raw.Department ?? '').trim();

    if (hireId && (idFreq.get(hireId) ?? 0) > 1) {
      recordIssue(
        'Duplicate Hire_ID',
        'Ensure each employee row has a unique Hire_ID before re-uploading.',
        rowNum,
        hireId,
        dept,
        'Duplicate Hire_ID found'
      );
    }

    (['Hire_ID', 'Hire_Date', 'Department', 'Job_Level', 'Employment_Type', 'Current_Employment_Status'] as const).forEach(
      (col) => {
        const val = String(raw[col] ?? '').trim();
        if (!val) {
          recordIssue(
            `Missing ${col}`,
            `Populate non-empty values for ${col}.`,
            rowNum,
            hireId,
            dept,
            `Missing required value in ${col}`
          );
        }
      }
    );

    const hireDateStr = String(raw.Hire_Date ?? '').trim();
    const hireDateMs = parseIsoDateMs(hireDateStr);
    if (hireDateStr && hireDateMs === null) {
      recordIssue(
        'Invalid Hire_Date',
        'Format Hire_Date as YYYY-MM-DD (e.g. 2026-01-15).',
        rowNum,
        hireId,
        hireDateStr,
        'Unparseable Hire_Date'
      );
    }

    const exitDateStr = String(raw.Exit_Date ?? '').trim();
    const exitDateMs = exitDateStr ? parseIsoDateMs(exitDateStr) : null;
    if (exitDateStr && exitDateMs === null) {
      recordIssue(
        'Invalid Exit_Date',
        'Format Exit_Date as YYYY-MM-DD or leave blank for Active hires.',
        rowNum,
        hireId,
        exitDateStr,
        'Unparseable Exit_Date'
      );
    }

    if (hireDateMs !== null && exitDateMs !== null && exitDateMs < hireDateMs) {
      recordIssue(
        'Exit_Date Precedes Hire_Date',
        'Ensure Exit_Date is on or after Hire_Date.',
        rowNum,
        hireId,
        `${hireDateStr} -> ${exitDateStr}`,
        'Exit_Date earlier than Hire_Date'
      );
    }

    const normalizedBin: Record<string, number | null> = {};
    binaryFields.forEach((bf) => {
      const rawVal = raw[bf];
      const norm = normalizeBinary(rawVal);
      if (rawVal !== undefined && rawVal !== null && String(rawVal).trim() !== '' && norm === null) {
        recordIssue(
          `Invalid Binary Flag (${bf})`,
          `Use 0/1 or Yes/No in ${bf}.`,
          rowNum,
          hireId,
          String(rawVal),
          `Invalid binary value in ${bf}`
        );
      }
      normalizedBin[bf] = norm;
    });

    const parsedScores: Record<string, number | null> = {};
    score1to5Fields.forEach((sf) => {
      const n = parseOptionalNumber(raw[sf]);
      if (n !== null && (Number.isNaN(n) || n < 1.0 || n > 5.0)) {
        recordIssue(
          `Invalid Score (${sf})`,
          `Ensure ${sf} is numeric between 1.0 and 5.0.`,
          rowNum,
          hireId,
          String(raw[sf] ?? ''),
          `${sf} outside 1.0-5.0 or non-numeric`
        );
        parsedScores[sf] = null;
      } else {
        parsedScores[sf] = n;
      }
    });

    const tPct = parseOptionalNumber(raw.Training_Completion_Percentage);
    let trainingValid: number | null = tPct;
    if (tPct !== null && (Number.isNaN(tPct) || tPct < 0 || tPct > 100)) {
      recordIssue(
        'Invalid Training_Completion_Percentage',
        'Ensure Training_Completion_Percentage is numeric between 0 and 100.',
        rowNum,
        hireId,
        String(raw.Training_Completion_Percentage ?? ''),
        'Training_Completion_Percentage outside 0-100'
      );
      trainingValid = null;
    }

    const empStatus = String(raw.Current_Employment_Status ?? '').trim();
    const statusLower = empStatus.toLowerCase();
    const exitFlag = normalizedBin.Early_Exit_Flag ?? 0;
    const inconsistent =
      (exitFlag === 1 && statusLower === 'active') ||
      (exitFlag === 0 && ['exited', 'resigned', 'terminated', 'separated'].includes(statusLower)) ||
      (exitFlag === 1 && exitDateMs === null);
    if (inconsistent) {
      recordIssue(
        'Inconsistent Exit Status / Exit Date',
        'Align Early_Exit_Flag (1=Exited, 0=Active), Current_Employment_Status, and Exit_Date.',
        rowNum,
        hireId,
        `${exitFlag} / ${empStatus} / ${exitDateStr || 'blank'}`,
        'Mismatch among Early_Exit_Flag, status, and Exit_Date'
      );
    }

    const tenureWindowDays =
      hireDateMs !== null ? Math.max(0, Math.floor((refMs - hireDateMs) / dayMs)) : 0;
    const observedDays =
      hireDateMs !== null
        ? Math.max(
            0,
            Math.floor(((exitDateMs !== null ? exitDateMs : refMs) - hireDateMs) / dayMs)
          )
        : 0;
    const hireCohort = hireDateMs !== null ? formatIsoDate(hireDateMs).slice(0, 7) : 'Unknown';

    const rec: EmployeeRecord = {
      Hire_ID: hireId,
      Hire_Date: hireDateStr,
      Department: dept,
      Job_Level: String(raw.Job_Level ?? '').trim(),
      Employment_Type: String(raw.Employment_Type ?? '').trim(),
      Pre_Boarding_Done: normalizedBin.Pre_Boarding_Done,
      IT_Setup_Day1: normalizedBin.IT_Setup_Day1,
      Buddy_Assigned: normalizedBin.Buddy_Assigned,
      Goal_Clarity_Score: parsedScores.Goal_Clarity_Score,
      Day15_Checkin_Completed: normalizedBin.Day15_Checkin_Completed,
      Day30_Checkin_Completed: normalizedBin.Day30_Checkin_Completed,
      Day30_Checkin_Score: parsedScores.Day30_Checkin_Score,
      Day60_Checkin_Completed: normalizedBin.Day60_Checkin_Completed,
      Day60_Checkin_Score: parsedScores.Day60_Checkin_Score,
      Day90_Checkin_Completed: normalizedBin.Day90_Checkin_Completed,
      Day90_Checkin_Score: parsedScores.Day90_Checkin_Score,
      Manager_Engagement_Score: parsedScores.Manager_Engagement_Score,
      Training_Completion_Percentage: trainingValid,
      Employee_Satisfaction_Score: parsedScores.Employee_Satisfaction_Score,
      Early_Exit_Flag: normalizedBin.Early_Exit_Flag,
      Exit_Date: exitDateStr,
      Exit_Reason: String(raw.Exit_Reason ?? '').trim(),
      Current_Employment_Status: empStatus,
    };

    return {
      rec,
      rowNum,
      hireDateMs,
      exitDateMs,
      hireCohort,
      observedDays,
      tenureWindowDays,
    };
  });

  const prepared: PreparedEmployee[] = preparedBase.map((item) => {
    const r = item.rec;
    const wSum =
      weights.preBoarding +
        weights.itSetup +
        weights.buddy +
        weights.day15 +
        weights.day30 +
        weights.day60 +
        weights.day90 +
        weights.feedbackGoal || 1;

    const dimPre = (r.Pre_Boarding_Done ?? 0) * 100;
    const dimIt = (r.IT_Setup_Day1 ?? 0) * 100;
    const dimBud = (r.Buddy_Assigned ?? 0) * 100;
    const dim15 = (r.Day15_Checkin_Completed ?? 0) * 100;
    const dim30 = (r.Day30_Checkin_Completed ?? 0) * 100;
    const dim60 = (r.Day60_Checkin_Completed ?? 0) * 100;
    const dim90 = (r.Day90_Checkin_Completed ?? 0) * 100;
    const dimFb = (((r.Goal_Clarity_Score ?? 3) + (r.Employee_Satisfaction_Score ?? 3)) / 2) * 20;

    const overallOnboardingScore =
      (weights.preBoarding * dimPre +
        weights.itSetup * dimIt +
        weights.buddy * dimBud +
        weights.day15 * dim15 +
        weights.day30 * dim30 +
        weights.day60 * dim60 +
        weights.day90 * dim90 +
        weights.feedbackGoal * dimFb) /
      wSum;

    const acts = [
      r.Pre_Boarding_Done ?? 0,
      r.IT_Setup_Day1 ?? 0,
      r.Buddy_Assigned ?? 0,
      r.Day15_Checkin_Completed ?? 0,
      r.Day30_Checkin_Completed ?? 0,
      r.Day60_Checkin_Completed ?? 0,
      r.Day90_Checkin_Completed ?? 0,
    ];
    const completedActivities = acts.reduce((a, b) => a + b, 0);
    const activityCompletionPct = (completedActivities / 7) * 100;

    const expVals = [
      r.Goal_Clarity_Score,
      r.Day30_Checkin_Score,
      r.Manager_Engagement_Score,
      r.Employee_Satisfaction_Score,
    ].filter((v): v is number => v !== null && Number.isFinite(v));
    const experienceScore5 =
      expVals.length > 0 ? expVals.reduce((a, b) => a + b, 0) / expVals.length : 3.0;
    const experienceScorePct = experienceScore5 * 20;

    const onboardingStatus: PreparedEmployee['onboardingStatus'] =
      overallOnboardingScore >= 80
        ? 'On Track'
        : overallOnboardingScore >= 60
        ? 'Partial Gaps'
        : 'Critical Attention';

    return {
      ...r,
      _rowNum: item.rowNum,
      hireDateMs: item.hireDateMs,
      exitDateMs: item.exitDateMs,
      hireCohort: item.hireCohort,
      observedDays: item.observedDays,
      tenureWindowDays: item.tenureWindowDays,
      dataQualityStatus: invalidRowSet.has(item.rowNum) ? 'Needs Review' : 'Valid',
      overallOnboardingScore,
      activityCompletionPct,
      experienceScore5,
      experienceScorePct,
      onboardingStatus,
      completedActivities,
      pendingActivities: 7 - completedActivities,
    };
  });

  const issues: QualityIssueSummary[] = Array.from(issueCounts.entries()).map(([category, v]) => ({
    category,
    count: v.count,
    resolution: v.resolution,
  }));

  return {
    prepared,
    qualityReport: {
      validSchema: true,
      missingColumns: [],
      issues,
      affectedRows,
      totalRows: rawRows.length,
      cleanRows: prepared.filter((p) => p.dataQualityStatus === 'Valid').length,
    },
  };
}

export function toCsvString(headers: string[], rows: Record<string, unknown>[]): string {
  const esc = (v: unknown) => {
    const s = v === null || v === undefined ? '' : String(v);
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const head = headers.map(esc).join(',');
  const body = rows.map((r) => headers.map((h) => esc(r[h])).join(','));
  return [head, ...body].join('\n');
}
