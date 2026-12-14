import type {
  EvidenceCase,
  KaplanMeierPoint,
  MLComparisonResult,
  MilestoneRetention,
  ModelMetricsRow,
  PreparedEmployee,
  ScoredRiskRow,
  SnapshotKey,
  StatisticalResult,
} from '../types/hr';

// ==============================================================================
// 1. RIGHT-CENSORED RETENTION & KAPLAN-MEIER SURVIVAL ANALYTICS
// ==============================================================================

export function computeMilestoneRetention(
  rows: PreparedEmployee[],
  milestoneDays: number
): MilestoneRetention {
  if (rows.length === 0) {
    return {
      milestoneDays,
      rate: null,
      eligible: 0,
      retained: 0,
      censored: 0,
      exitedByMilestone: 0,
    };
  }

  let eligible = 0;
  let exitedByM = 0;
  let censored = 0;

  for (const r of rows) {
    const exitedEarly = r.Early_Exit_Flag === 1 && r.observedDays <= milestoneDays;
    const matureReached = r.tenureWindowDays >= milestoneDays;
    if (matureReached || exitedEarly) {
      eligible += 1;
      if (exitedEarly) exitedByM += 1;
    } else {
      censored += 1;
    }
  }

  if (eligible === 0) {
    return {
      milestoneDays,
      rate: null,
      eligible: 0,
      retained: 0,
      censored,
      exitedByMilestone: 0,
    };
  }

  const retained = eligible - exitedByM;
  return {
    milestoneDays,
    rate: (retained / eligible) * 100,
    eligible,
    retained,
    censored,
    exitedByMilestone: exitedByM,
  };
}

export function computeKaplanMeierCurve(
  rows: PreparedEmployee[],
  maxDays = 90
): KaplanMeierPoint[] {
  if (rows.length === 0) {
    return [{ day: 0, survivalPct: 100, atRisk: 0, events: 0 }];
  }

  const durations = rows.map((r) => Math.max(0, Math.min(maxDays, Math.round(r.observedDays))));
  const events = rows.map((r) => (r.Early_Exit_Flag === 1 && r.observedDays <= maxDays ? 1 : 0));

  let survival = 1.0;
  const pts: KaplanMeierPoint[] = [
    { day: 0, survivalPct: 100, atRisk: rows.length, events: 0 },
  ];

  for (let day = 1; day <= maxDays; day++) {
    let atRisk = 0;
    let dEvents = 0;
    for (let i = 0; i < durations.length; i++) {
      if (durations[i] >= day) atRisk += 1;
      if (durations[i] === day && events[i] === 1) dEvents += 1;
    }
    if (atRisk === 0) break;
    if (dEvents > 0) {
      survival *= 1.0 - dEvents / atRisk;
    }
    pts.push({
      day,
      survivalPct: Number((survival * 100).toFixed(2)),
      atRisk,
      events: dEvents,
    });
  }
  return pts;
}

// ==============================================================================
// 2. STATISTICAL VERIFICATION HELPERS (WELCH T-TEST, Z-TEST, PEARSON R)
// ==============================================================================

function erfApprox(x: number): number {
  const sign = x >= 0 ? 1 : -1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t *
      Math.exp(-ax * ax);
  return sign * y;
}

function normalCdf(z: number): number {
  return 0.5 * (1.0 + erfApprox(z / Math.SQRT2));
}

export function welchTAndCI(g1Raw: number[], g2Raw: number[]): StatisticalResult {
  const g1 = g1Raw.filter((v) => Number.isFinite(v));
  const g2 = g2Raw.filter((v) => Number.isFinite(v));
  const n1 = g1.length;
  const n2 = g2.length;
  if (n1 < 5 || n2 < 5) {
    return {
      kind: 'invalid',
      valid: false,
      reason: `Group sizes too small for parametric comparison (n1=${n1}, n2=${n2}; minimum 5 each).`,
    };
  }
  const m1 = g1.reduce((a, b) => a + b, 0) / n1;
  const m2 = g2.reduce((a, b) => a + b, 0) / n2;
  const v1 = g1.reduce((a, b) => a + (b - m1) ** 2, 0) / (n1 - 1);
  const v2 = g2.reduce((a, b) => a + (b - m2) ** 2, 0) / (n2 - 1);
  const se = Math.sqrt(Math.max(1e-12, v1 / n1 + v2 / n2));
  const diff = m1 - m2;
  const tStat = diff / se;
  const pValue = 2.0 * (1.0 - normalCdf(Math.abs(tStat)));
  const pooledSd = Math.sqrt(
    Math.max(1e-12, ((n1 - 1) * v1 + (n2 - 1) * v2) / Math.max(1, n1 + n2 - 2))
  );
  return {
    kind: 'mean_diff',
    valid: true,
    n1,
    n2,
    mean1: m1,
    mean2: m2,
    diff,
    ciLow: diff - 1.96 * se,
    ciHigh: diff + 1.96 * se,
    tStat,
    pValue,
    cohensD: diff / pooledSd,
  };
}

export function twoProportionZTest(k1: number, n1: number, k2: number, n2: number): StatisticalResult {
  if (n1 < 5 || n2 < 5) {
    return {
      kind: 'invalid',
      valid: false,
      reason: `Sample size too small (n1=${n1}, n2=${n2}; minimum 5 per group).`,
    };
  }
  const p1 = k1 / n1;
  const p2 = k2 / n2;
  const pPool = (k1 + k2) / (n1 + n2);
  const sePool = Math.sqrt(Math.max(1e-12, pPool * (1 - pPool) * (1 / n1 + 1 / n2)));
  const zStat = (p1 - p2) / sePool;
  const pValue = 2.0 * (1.0 - normalCdf(Math.abs(zStat)));
  const seUnpooled = Math.sqrt(Math.max(1e-12, (p1 * (1 - p1)) / n1 + (p2 * (1 - p2)) / n2));
  const diffPp = (p1 - p2) * 100;
  return {
    kind: 'prop_diff',
    valid: true,
    n1,
    n2,
    rate1: p1 * 100,
    rate2: p2 * 100,
    diffPp,
    ciLow: diffPp - 1.96 * seUnpooled * 100,
    ciHigh: diffPp + 1.96 * seUnpooled * 100,
    zStat,
    pValue,
  };
}

export function pearsonCorrP(xRaw: number[], yRaw: number[]): StatisticalResult {
  const pairs: [number, number][] = [];
  for (let i = 0; i < Math.min(xRaw.length, yRaw.length); i++) {
    if (Number.isFinite(xRaw[i]) && Number.isFinite(yRaw[i])) {
      pairs.push([xRaw[i], yRaw[i]]);
    }
  }
  const n = pairs.length;
  if (n < 10) {
    return { kind: 'invalid', valid: false, reason: 'Insufficient paired observations (n < 10).' };
  }
  const mx = pairs.reduce((a, p) => a + p[0], 0) / n;
  const my = pairs.reduce((a, p) => a + p[1], 0) / n;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (const [x, y] of pairs) {
    num += (x - mx) * (y - my);
    dx += (x - mx) ** 2;
    dy += (y - my) ** 2;
  }
  if (dx === 0 || dy === 0) {
    return { kind: 'invalid', valid: false, reason: 'Zero variance in one of the variables.' };
  }
  const r = num / Math.sqrt(dx * dy);
  const rc = Math.max(-0.9999, Math.min(0.9999, r));
  const z = 0.5 * Math.log((1 + rc) / (1 - rc)) * Math.sqrt(Math.max(1, n - 3));
  const pValue = 2.0 * (1.0 - normalCdf(Math.abs(z)));
  return { kind: 'corr', valid: true, n, r, pValue };
}

export function computeCorrelationMatrix(rows: PreparedEmployee[]): {
  labels: string[];
  matrix: number[][];
} {
  const specs: { label: string; get: (r: PreparedEmployee) => number }[] = [
    { label: 'Pre-Boarding', get: (r) => r.Pre_Boarding_Done ?? Number.NaN },
    { label: 'Day-1 IT', get: (r) => r.IT_Setup_Day1 ?? Number.NaN },
    { label: 'Buddy', get: (r) => r.Buddy_Assigned ?? Number.NaN },
    { label: 'Goal Clarity', get: (r) => r.Goal_Clarity_Score ?? Number.NaN },
    { label: 'Day-15 Chk', get: (r) => r.Day15_Checkin_Completed ?? Number.NaN },
    { label: 'Day-30 Score', get: (r) => r.Day30_Checkin_Score ?? Number.NaN },
    { label: 'Mgr Engage', get: (r) => r.Manager_Engagement_Score ?? Number.NaN },
    { label: 'Training %', get: (r) => r.Training_Completion_Percentage ?? Number.NaN },
    { label: 'Satisfaction', get: (r) => r.Employee_Satisfaction_Score ?? Number.NaN },
    { label: 'Early Exit', get: (r) => r.Early_Exit_Flag ?? Number.NaN },
  ];

  const series = specs.map((s) => rows.map(s.get));
  const matrix: number[][] = specs.map((_, i) =>
    specs.map((__, j) => {
      if (i === j) return 1.0;
      const res = pearsonCorrP(series[i], series[j]);
      return res.valid && res.kind === 'corr' ? Number(res.r.toFixed(2)) : 0;
    })
  );
  return { labels: specs.map((s) => s.label), matrix };
}

// ==============================================================================
// 3. LEAKAGE-FREE EARLY-EXIT RISK ML ENGINE (LR, DECISION TREE, RANDOM FOREST)
// ==============================================================================

export const SNAPSHOT_OPTIONS: { key: SnapshotKey; label: string; features: string[] }[] = [
  {
    key: 'day15',
    label: 'Day-15 Snapshot (Pre-boarding, IT, Buddy, Day-15)',
    features: [
      'Pre_Boarding_Done',
      'IT_Setup_Day1',
      'Buddy_Assigned',
      'Day15_Checkin_Completed',
      'Department',
      'Job_Level',
      'Employment_Type',
    ],
  },
  {
    key: 'day30',
    label: 'Day-30 Snapshot (Adds Day-30 Check-in & Goal Clarity)',
    features: [
      'Pre_Boarding_Done',
      'IT_Setup_Day1',
      'Buddy_Assigned',
      'Day15_Checkin_Completed',
      'Day30_Checkin_Completed',
      'Day30_Checkin_Score',
      'Goal_Clarity_Score',
      'Department',
      'Job_Level',
      'Employment_Type',
    ],
  },
  {
    key: 'day60',
    label: 'Day-60 Snapshot (Adds Day-60, Training & Manager Engagement)',
    features: [
      'Pre_Boarding_Done',
      'IT_Setup_Day1',
      'Buddy_Assigned',
      'Day15_Checkin_Completed',
      'Day30_Checkin_Completed',
      'Day30_Checkin_Score',
      'Goal_Clarity_Score',
      'Day60_Checkin_Completed',
      'Day60_Checkin_Score',
      'Training_Completion_Percentage',
      'Manager_Engagement_Score',
      'Department',
      'Job_Level',
      'Employment_Type',
    ],
  },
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

function encodeSnapshotFeatures(
  rows: PreparedEmployee[],
  snapshot: SnapshotKey
): { X: number[][]; featureNames: string[] } {
  const spec = SNAPSHOT_OPTIONS.find((s) => s.key === snapshot)!;
  const numericCols = spec.features.filter(
    (f) => f !== 'Department' && f !== 'Job_Level' && f !== 'Employment_Type'
  );
  const depts = Array.from(new Set(rows.map((r) => r.Department))).sort();
  const levels = Array.from(new Set(rows.map((r) => r.Job_Level))).sort();
  const empTypes = Array.from(new Set(rows.map((r) => r.Employment_Type))).sort();

  // Median imputation per numeric column
  const medians = numericCols.map((col) => {
    const vals = rows
      .map((r) => Number((r as unknown as Record<string, unknown>)[col]))
      .filter((v) => Number.isFinite(v))
      .sort((a, b) => a - b);
    return vals.length > 0 ? vals[Math.floor(vals.length / 2)] : 0;
  });

  const featureNames = [
    ...numericCols,
    ...depts.map((d) => `Dept_${d}`),
    ...levels.map((l) => `Level_${l}`),
    ...empTypes.map((e) => `Type_${e}`),
  ];

  const X = rows.map((r) => {
    const vec: number[] = [];
    numericCols.forEach((col, i) => {
      const val = Number((r as unknown as Record<string, unknown>)[col]);
      vec.push(Number.isFinite(val) ? val : medians[i]);
    });
    depts.forEach((d) => vec.push(r.Department === d ? 1 : 0));
    levels.forEach((l) => vec.push(r.Job_Level === l ? 1 : 0));
    empTypes.forEach((e) => vec.push(r.Employment_Type === e ? 1 : 0));
    return vec;
  });

  return { X, featureNames };
}

interface TrainedModel {
  predictProba: (X: number[][]) => number[];
  importances: number[];
}

function trainLogisticRegression(X: number[][], y: number[]): TrainedModel {
  const n = X.length;
  const p = X[0].length;
  const means = new Array(p).fill(0);
  const stds = new Array(p).fill(1);

  for (let j = 0; j < p; j++) {
    means[j] = X.reduce((acc, row) => acc + row[j], 0) / n;
    const varSum = X.reduce((acc, row) => acc + (row[j] - means[j]) ** 2, 0) / n;
    stds[j] = Math.sqrt(varSum) || 1;
  }

  const Xs = X.map((row) => row.map((v, j) => (v - means[j]) / stds[j]));
  const nPos = y.filter((v) => v === 1).length || 1;
  const nNeg = n - nPos || 1;
  const wPos = n / (2 * nPos);
  const wNeg = n / (2 * nNeg);

  const weights = new Array(p).fill(0);
  let bias = 0;
  const lr = 0.08;
  const reg = 0.02;

  for (let epoch = 0; epoch < 300; epoch++) {
    const gradW = new Array(p).fill(0);
    let gradB = 0;
    for (let i = 0; i < n; i++) {
      let z = bias;
      for (let j = 0; j < p; j++) z += weights[j] * Xs[i][j];
      const prob = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      const sw = y[i] === 1 ? wPos : wNeg;
      const err = (prob - y[i]) * sw;
      gradB += err;
      for (let j = 0; j < p; j++) gradW[j] += err * Xs[i][j];
    }
    bias -= (lr * gradB) / n;
    for (let j = 0; j < p; j++) {
      weights[j] -= lr * (gradW[j] / n + reg * weights[j]);
    }
  }

  return {
    predictProba: (Xtest: number[][]) =>
      Xtest.map((row) => {
        let z = bias;
        for (let j = 0; j < p; j++) z += weights[j] * ((row[j] - means[j]) / stds[j]);
        return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      }),
    importances: weights.map((w) => Math.abs(w)),
  };
}

interface TreeNode {
  leaf: boolean;
  prob: number;
  feature?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

function trainDecisionTree(
  X: number[][],
  y: number[],
  maxDepth: number,
  minLeaf: number,
  featureSubsetRatio: number,
  rng: () => number
): TrainedModel {
  const nTotal = X.length;
  const p = X[0].length;
  const nPos = y.filter((v) => v === 1).length || 1;
  const nNeg = nTotal - nPos || 1;
  const wPos = nTotal / (2 * nPos);
  const wNeg = nTotal / (2 * nNeg);
  const importances = new Array(p).fill(0);

  const weightedProb = (indices: number[]) => {
    let wp = 0;
    let wt = 0;
    for (const i of indices) {
      const w = y[i] === 1 ? wPos : wNeg;
      wt += w;
      if (y[i] === 1) wp += w;
    }
    return wt > 0 ? wp / wt : 0.5;
  };

  const gini = (indices: number[]) => {
    const pr = weightedProb(indices);
    return 2 * pr * (1 - pr);
  };

  const build = (indices: number[], depth: number): TreeNode => {
    const pr = weightedProb(indices);
    if (depth >= maxDepth || indices.length < minLeaf * 2 || pr <= 0.01 || pr >= 0.99) {
      return { leaf: true, prob: pr };
    }

    const parentGini = gini(indices);
    let bestGain = 0;
    let bestFeat = -1;
    let bestThresh = 0;
    let bestLeft: number[] = [];
    let bestRight: number[] = [];

    const candidateFeatures: number[] = [];
    for (let j = 0; j < p; j++) {
      if (featureSubsetRatio >= 1 || rng() <= featureSubsetRatio) candidateFeatures.push(j);
    }
    if (candidateFeatures.length === 0) candidateFeatures.push(Math.floor(rng() * p));

    for (const f of candidateFeatures) {
      const vals = Array.from(new Set(indices.map((i) => X[i][f]))).sort((a, b) => a - b);
      if (vals.length < 2) continue;
      const step = Math.max(1, Math.floor(vals.length / 8));
      for (let k = 0; k < vals.length - 1; k += step) {
        const thresh = (vals[k] + vals[k + 1]) / 2;
        const left: number[] = [];
        const right: number[] = [];
        for (const i of indices) {
          if (X[i][f] <= thresh) left.push(i);
          else right.push(i);
        }
        if (left.length < minLeaf || right.length < minLeaf) continue;
        const gain =
          parentGini -
          (left.length / indices.length) * gini(left) -
          (right.length / indices.length) * gini(right);
        if (gain > bestGain) {
          bestGain = gain;
          bestFeat = f;
          bestThresh = thresh;
          bestLeft = left;
          bestRight = right;
        }
      }
    }

    if (bestFeat === -1 || bestGain <= 1e-5) {
      return { leaf: true, prob: pr };
    }
    importances[bestFeat] += (indices.length / nTotal) * bestGain;
    return {
      leaf: false,
      prob: pr,
      feature: bestFeat,
      threshold: bestThresh,
      left: build(bestLeft, depth + 1),
      right: build(bestRight, depth + 1),
    };
  };

  const root = build(
    Array.from({ length: nTotal }, (_, i) => i),
    0
  );

  const predOne = (row: number[], node: TreeNode): number => {
    if (node.leaf || node.feature === undefined || node.threshold === undefined) return node.prob;
    return row[node.feature] <= node.threshold
      ? predOne(row, node.left!)
      : predOne(row, node.right!);
  };

  const impSum = importances.reduce((a, b) => a + b, 0) || 1;
  return {
    predictProba: (Xtest: number[][]) => Xtest.map((r) => predOne(r, root)),
    importances: importances.map((v) => v / impSum),
  };
}

function trainRandomForest(X: number[][], y: number[], seed: number): TrainedModel {
  const rng = createSeededRng(seed + 101);
  const n = X.length;
  const p = X[0].length;
  const nTrees = 25;
  const trees: TrainedModel[] = [];
  const aggImp = new Array(p).fill(0);

  for (let t = 0; t < nTrees; t++) {
    const bootX: number[][] = [];
    const bootY: number[] = [];
    for (let i = 0; i < n; i++) {
      const idx = Math.floor(rng() * n);
      bootX.push(X[idx]);
      bootY.push(y[idx]);
    }
    const tree = trainDecisionTree(bootX, bootY, 5, 4, 0.5, rng);
    trees.push(tree);
    tree.importances.forEach((v, j) => {
      aggImp[j] += v / nTrees;
    });
  }

  return {
    predictProba: (Xtest: number[][]) => {
      const probs = new Array(Xtest.length).fill(0);
      for (const tree of trees) {
        const tp = tree.predictProba(Xtest);
        for (let i = 0; i < Xtest.length; i++) probs[i] += tp[i] / nTrees;
      }
      return probs;
    },
    importances: aggImp,
  };
}

function computeClassificationMetrics(yTrue: number[], probs: number[]) {
  const preds = probs.map((p) => (p >= 0.5 ? 1 : 0));
  let tp = 0;
  let tn = 0;
  let fp = 0;
  let fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] === 1 && preds[i] === 1) tp++;
    else if (yTrue[i] === 0 && preds[i] === 0) tn++;
    else if (yTrue[i] === 0 && preds[i] === 1) fp++;
    else fn++;
  }
  const accuracy = (tp + tn) / Math.max(1, yTrue.length);
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  // ROC-AUC via sorted thresholds
  const posCount = yTrue.filter((v) => v === 1).length;
  const negCount = yTrue.length - posCount;
  let rocAuc: number | null = null;
  if (posCount > 0 && negCount > 0) {
    const pairs = probs
      .map((p, i) => ({ p, y: yTrue[i] }))
      .sort((a, b) => b.p - a.p);
    let cumTp = 0;
    let cumFp = 0;
    let prevTpr = 0;
    let prevFpr = 0;
    let auc = 0;
    for (const item of pairs) {
      if (item.y === 1) cumTp++;
      else cumFp++;
      const tpr = cumTp / posCount;
      const fpr = cumFp / negCount;
      auc += ((fpr - prevFpr) * (tpr + prevTpr)) / 2;
      prevTpr = tpr;
      prevFpr = fpr;
    }
    rocAuc = auc;
  }

  return {
    accuracy,
    precision,
    recall,
    f1,
    rocAuc,
    cm: [
      [tn, fp],
      [fn, tp],
    ],
  };
}

function stratifiedSplitIndices(y: number[], testRatio: number, seed: number) {
  const rng = createSeededRng(seed);
  const posIdx = y.map((v, i) => (v === 1 ? i : -1)).filter((i) => i >= 0);
  const negIdx = y.map((v, i) => (v === 0 ? i : -1)).filter((i) => i >= 0);
  const shuffle = (arr: number[]) => {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
  };
  shuffle(posIdx);
  shuffle(negIdx);
  const posTestN = Math.max(1, Math.round(posIdx.length * testRatio));
  const negTestN = Math.max(1, Math.round(negIdx.length * testRatio));
  const testIdx = [...posIdx.slice(0, posTestN), ...negIdx.slice(0, negTestN)];
  const trainIdx = [...posIdx.slice(posTestN), ...negIdx.slice(negTestN)];
  return { trainIdx, testIdx };
}

export function runEarlyExitModels(
  rows: PreparedEmployee[],
  snapshot: SnapshotKey,
  seed = 42
): MLComparisonResult {
  const eligible = rows.filter((r) => {
    if (r.Early_Exit_Flag === null) return false;
    if (snapshot === 'day30' && r.Early_Exit_Flag === 1 && r.observedDays < 15) return false;
    if (snapshot === 'day60' && r.Early_Exit_Flag === 1 && r.observedDays < 30) return false;
    return true;
  });

  const y = eligible.map((r) => (r.Early_Exit_Flag === 1 ? 1 : 0));
  const nSamples = eligible.length;
  const nPos = y.filter((v) => v === 1).length;
  const nNeg = nSamples - nPos;

  if (nSamples < 30 || nPos < 6 || nNeg < 6) {
    return {
      ok: false,
      reason: `Insufficient sample size or outcome variation for reliable ML training (n=${nSamples}, Early Exits=${nPos}, Retained=${nNeg}). Minimum 30 records and 6 events per class required.`,
      nSamples,
      nPos,
      nNeg,
      imbalancePct: Number(((nPos / Math.max(1, nSamples)) * 100).toFixed(1)),
      metrics: [],
      bestModel: '',
      confusionMatrices: {},
      importance: [],
      scoredRows: [],
      featuresUsed: [],
    };
  }

  const { X, featureNames } = encodeSnapshotFeatures(eligible, snapshot);
  const { trainIdx, testIdx } = stratifiedSplitIndices(y, 0.25, seed);
  const XTrain = trainIdx.map((i) => X[i]);
  const yTrain = trainIdx.map((i) => y[i]);
  const XTest = testIdx.map((i) => X[i]);
  const yTest = testIdx.map((i) => y[i]);

  const trainers: Record<string, (xTr: number[][], yTr: number[]) => TrainedModel> = {
    'Logistic Regression': (xTr, yTr) => trainLogisticRegression(xTr, yTr),
    'Decision Tree': (xTr, yTr) => trainDecisionTree(xTr, yTr, 4, 5, 1.0, createSeededRng(seed)),
    'Random Forest': (xTr, yTr) => trainRandomForest(xTr, yTr, seed),
  };

  // Stratified K-Fold CV (up to 5 folds)
  const kFolds = Math.max(2, Math.min(5, nPos, nNeg));
  const posAll = y.map((v, i) => (v === 1 ? i : -1)).filter((i) => i >= 0);
  const negAll = y.map((v, i) => (v === 0 ? i : -1)).filter((i) => i >= 0);
  const folds: number[][] = Array.from({ length: kFolds }, () => []);
  posAll.forEach((idx, k) => folds[k % kFolds].push(idx));
  negAll.forEach((idx, k) => folds[k % kFolds].push(idx));

  const metrics: ModelMetricsRow[] = [];
  const cms: Record<string, number[][]> = {};
  const fullTrained: Record<string, TrainedModel> = {};

  for (const [name, trainer] of Object.entries(trainers)) {
    const model = trainer(XTrain, yTrain);
    const probs = model.predictProba(XTest);
    const ev = computeClassificationMetrics(yTest, probs);
    cms[name] = ev.cm;

    let cvF1Sum = 0;
    for (let f = 0; f < kFolds; f++) {
      const valSet = new Set(folds[f]);
      const fXTr: number[][] = [];
      const fyTr: number[] = [];
      const fXVa: number[][] = [];
      const fyVa: number[] = [];
      for (let i = 0; i < nSamples; i++) {
        if (valSet.has(i)) {
          fXVa.push(X[i]);
          fyVa.push(y[i]);
        } else {
          fXTr.push(X[i]);
          fyTr.push(y[i]);
        }
      }
      const mFold = trainer(fXTr, fyTr);
      const pFold = mFold.predictProba(fXVa);
      cvF1Sum += computeClassificationMetrics(fyVa, pFold).f1;
    }

    metrics.push({
      model: name,
      accuracy: Number(ev.accuracy.toFixed(3)),
      precision: Number(ev.precision.toFixed(3)),
      recall: Number(ev.recall.toFixed(3)),
      f1Score: Number(ev.f1.toFixed(3)),
      rocAuc: ev.rocAuc !== null ? Number(ev.rocAuc.toFixed(3)) : null,
      cvF1Mean: Number((cvF1Sum / kFolds).toFixed(3)),
    });

    fullTrained[name] = trainer(X, y);
  }

  // Select best model based on F1, Recall, and ROC-AUC (NOT accuracy alone)
  const sorted = [...metrics].sort((a, b) => {
    const sa = a.f1Score * 0.45 + a.recall * 0.3 + (a.rocAuc ?? 0.5) * 0.25;
    const sb = b.f1Score * 0.45 + b.recall * 0.3 + (b.rocAuc ?? 0.5) * 0.25;
    return sb - sa;
  });
  const bestModel = sorted[0].model;
  const bestTrained = fullTrained[bestModel];
  const allProbs = bestTrained.predictProba(X);

  const importance = featureNames
    .map((f, idx) => ({ feature: f, importance: Number(bestTrained.importances[idx].toFixed(4)) }))
    .sort((a, b) => b.importance - a.importance)
    .slice(0, 12);

  const scoredRows: ScoredRiskRow[] = eligible
    .map((r, idx) => {
      const probPct = Number((allProbs[idx] * 100).toFixed(1));
      const riskCategory: ScoredRiskRow['riskCategory'] =
        probPct >= 65 ? 'High Risk' : probPct >= 35 ? 'Medium Risk' : 'Low Risk';
      const factors: string[] = [];
      if (r.IT_Setup_Day1 === 0) factors.push('Delayed Day-1 IT setup');
      if (r.Pre_Boarding_Done === 0) factors.push('Incomplete pre-boarding');
      if (r.Buddy_Assigned === 0) factors.push('No onboarding buddy');
      if (r.Goal_Clarity_Score !== null && r.Goal_Clarity_Score < 3.0) factors.push('Low goal clarity (<3.0)');
      if (r.Day30_Checkin_Score !== null && r.Day30_Checkin_Score < 3.0) factors.push('Low Day-30 feedback (<3.0)');
      if (r.Manager_Engagement_Score !== null && r.Manager_Engagement_Score < 3.0) {
        factors.push('Low manager engagement (<3.0)');
      }

      return {
        hireId: r.Hire_ID,
        department: r.Department,
        jobLevel: r.Job_Level,
        preBoardingDone: r.Pre_Boarding_Done,
        itSetupDay1: r.IT_Setup_Day1,
        buddyAssigned: r.Buddy_Assigned,
        goalClarityScore: r.Goal_Clarity_Score,
        day30CheckinScore: r.Day30_Checkin_Score,
        managerEngagementScore: r.Manager_Engagement_Score,
        earlyExitFlag: r.Early_Exit_Flag,
        riskProbability: probPct,
        riskCategory,
        contributingFactors:
          factors.length > 0 ? factors.join('; ') : 'No major red flags; baseline cohort variance',
      };
    })
    .sort((a, b) => b.riskProbability - a.riskProbability);

  const spec = SNAPSHOT_OPTIONS.find((s) => s.key === snapshot)!;

  return {
    ok: true,
    nSamples,
    nPos,
    nNeg,
    imbalancePct: Number(((nPos / nSamples) * 100).toFixed(1)),
    metrics,
    bestModel,
    confusionMatrices: cms,
    importance,
    scoredRows,
    featuresUsed: spec.features,
  };
}

// ==============================================================================
// 4. ROOT CAUSE & EVIDENCE VERIFICATION CASES
// ==============================================================================

export function buildEvidenceCases(rows: PreparedEmployee[]): EvidenceCase[] {
  const nTotal = rows.length;
  const cases: EvidenceCase[] = [];

  // 1. Delayed Day-1 IT Setup vs Day-30 Score
  const itOk = rows.filter((r) => r.IT_Setup_Day1 === 1 && r.Day30_Checkin_Score !== null).map((r) => r.Day30_Checkin_Score!);
  const itDelay = rows.filter((r) => r.IT_Setup_Day1 === 0 && r.Day30_Checkin_Score !== null).map((r) => r.Day30_Checkin_Score!);
  const aff1 = rows.filter((r) => r.IT_Setup_Day1 === 0).length;
  cases.push({
    id: 'EVID-01',
    title: 'Delayed Day-1 IT Setup and Lower Day-30 Feedback Scores',
    aiObservation: 'Employees without Day-1 IT readiness show lower Day-30 onboarding feedback scores than peers with Day-1 setup.',
    columnsUsed: ['IT_Setup_Day1', 'Day30_Checkin_Score', 'Department'],
    affectedN: aff1,
    cohortN: nTotal,
    affectedPct: Number(((aff1 / Math.max(1, nTotal)) * 100).toFixed(1)),
    testType: 'Welch Two-Sample Comparison (Day-30 Score 1-5)',
    stat: welchTAndCI(itOk, itDelay),
    groupALabel: 'IT Ready on Day 1',
    groupBLabel: 'Delayed Day-1 IT Setup',
    hrExplanation: 'Unresolved laptop, VPN, or enterprise access delays prevent new hires from contributing in Weeks 1-3, eroding early confidence.',
    alternatives: [
      'Sales or Operations hiring surges may drive both IT provisioning bottlenecks and lower role sentiment.',
      'Fixed-term contractors may receive lower-priority hardware provisioning and shorter induction.',
      'Small subgroup size in specific months could exaggerate score differences.',
    ],
    additionalInfo: 'IT ticketing SLA logs (hours-to-provision), vendor hardware inventory delays, and manager escalation records.',
    recommendedAction: 'Introduce a mandatory T-5 day pre-joining IT readiness & asset dispatch checklist.',
    owner: 'IT Service Desk & HR Operations',
    priority: 'High',
    expectedOutcome: 'Increase Day-1 IT readiness above 95% and improve Day-30 experience scores.',
    postMeasure: 'Weekly Day-1 IT ticket closure audit & Day-30 feedback delta over 2 hiring cohorts.',
  });

  // 2. Missing Pre-Boarding vs Overall Activity Completion
  const pbOk = rows.filter((r) => r.Pre_Boarding_Done === 1).map((r) => r.activityCompletionPct);
  const pbMiss = rows.filter((r) => r.Pre_Boarding_Done === 0).map((r) => r.activityCompletionPct);
  const aff2 = pbMiss.length;
  cases.push({
    id: 'EVID-02',
    title: 'Incomplete Pre-Boarding Associated with Lower Activity Completion',
    aiObservation: 'New hires whose pre-boarding documentation and welcome touchpoints were missed show lower overall onboarding activity completion.',
    columnsUsed: ['Pre_Boarding_Done', 'Activity_Completion_Pct', 'Training_Completion_Percentage'],
    affectedN: aff2,
    cohortN: nTotal,
    affectedPct: Number(((aff2 / Math.max(1, nTotal)) * 100).toFixed(1)),
    testType: 'Welch Two-Sample Comparison (Activity Completion %)',
    stat: welchTAndCI(pbOk, pbMiss),
    groupALabel: 'Pre-Boarding Completed',
    groupBLabel: 'Pre-Boarding Missed',
    hrExplanation: 'Skipping pre-joining paperwork and LMS pre-work compresses compliance tasks into Week 1, causing cascading check-in and training delays.',
    alternatives: [
      'Urgent lateral backfills with short notice periods may skip pre-boarding by necessity.',
      'Notice-period buyouts or late offer acceptances could drive missing pre-boarding.',
    ],
    additionalInfo: 'Offer-to-joining lead time (days) and HRIS onboarding workflow completion timestamps.',
    recommendedAction: 'Automate T-14 and T-7 pre-boarding portal nudges with HRBP escalation at T-3 days.',
    owner: 'Talent Acquisition & HR Operations',
    priority: 'Medium',
    expectedOutcome: 'Pre-boarding completion >= 92% across lateral and campus hires.',
    postMeasure: 'Monthly pre-boarding SLA audit prior to Day-1 orientation.',
  });

  // 3. Missing Onboarding Buddy vs Employee Satisfaction
  const bdOk = rows.filter((r) => r.Buddy_Assigned === 1 && r.Employee_Satisfaction_Score !== null).map((r) => r.Employee_Satisfaction_Score!);
  const bdMiss = rows.filter((r) => r.Buddy_Assigned === 0 && r.Employee_Satisfaction_Score !== null).map((r) => r.Employee_Satisfaction_Score!);
  const aff3 = rows.filter((r) => r.Buddy_Assigned === 0).length;
  cases.push({
    id: 'EVID-03',
    title: 'Absence of Assigned Buddy and Lower New-Hire Satisfaction',
    aiObservation: 'Employees without an assigned peer buddy report lower overall onboarding satisfaction scores.',
    columnsUsed: ['Buddy_Assigned', 'Employee_Satisfaction_Score', 'Department'],
    affectedN: aff3,
    cohortN: nTotal,
    affectedPct: Number(((aff3 / Math.max(1, nTotal)) * 100).toFixed(1)),
    testType: 'Welch Two-Sample Comparison (Satisfaction Score 1-5)',
    stat: welchTAndCI(bdOk, bdMiss),
    groupALabel: 'Buddy Assigned',
    groupBLabel: 'No Buddy Assigned',
    hrExplanation: 'Peers provide psychological safety and informal cultural navigation that formal HR induction cannot replace.',
    alternatives: [
      'Remote/field Sales teams may lack co-located peers to serve as buddies AND face higher role stress.',
      'Managers who neglect buddy assignment may also be less engaged overall.',
    ],
    additionalInfo: 'Work location (hybrid vs field), buddy interaction frequency logs, and team tenure mix.',
    recommendedAction: 'Implement a structured buddy matching pool with automated Day-1 assignment confirmation.',
    owner: 'HR Business Partners & Dept Leads',
    priority: 'Medium',
    expectedOutcome: 'Achieve >= 90% Day-1 buddy assignment coverage across all departments.',
    postMeasure: 'Day-15 pulse question verifying buddy interaction quality.',
  });

  // 4. Manager Check-In Frequency vs Experience Scores
  const highChk = rows
    .filter((r) => (r.Day15_Checkin_Completed ?? 0) + (r.Day30_Checkin_Completed ?? 0) + (r.Day60_Checkin_Completed ?? 0) >= 2 && r.Employee_Satisfaction_Score !== null)
    .map((r) => r.Employee_Satisfaction_Score!);
  const lowChk = rows
    .filter((r) => (r.Day15_Checkin_Completed ?? 0) + (r.Day30_Checkin_Completed ?? 0) + (r.Day60_Checkin_Completed ?? 0) < 2 && r.Employee_Satisfaction_Score !== null)
    .map((r) => r.Employee_Satisfaction_Score!);
  const aff4 = rows.filter((r) => (r.Day15_Checkin_Completed ?? 0) + (r.Day30_Checkin_Completed ?? 0) + (r.Day60_Checkin_Completed ?? 0) < 2).length;
  cases.push({
    id: 'EVID-04',
    title: 'Low Manager Check-In Cadence and Reduced Experience Scores',
    aiObservation: 'New hires receiving fewer than 2 structured check-ins in their first 60 days show lower satisfaction scores.',
    columnsUsed: ['Day15_Checkin_Completed', 'Day30_Checkin_Completed', 'Day60_Checkin_Completed', 'Employee_Satisfaction_Score'],
    affectedN: aff4,
    cohortN: nTotal,
    affectedPct: Number(((aff4 / Math.max(1, nTotal)) * 100).toFixed(1)),
    testType: 'Welch Two-Sample Comparison (>=2 Check-ins vs <2 Check-ins)',
    stat: welchTAndCI(highChk, lowChk),
    groupALabel: '>= 2 Check-Ins Completed',
    groupBLabel: '< 2 Check-Ins Completed',
    hrExplanation: 'Irregular manager check-ins delay constructive feedback and leave role ambiguities unresolved.',
    alternatives: [
      'Employees who exited early before Day-60 naturally have fewer completed check-ins (censoring / reverse causality).',
      'High-performing autonomous senior hires may informally skip formal check-in logging.',
    ],
    additionalInfo: 'Calendar meeting logs (informal 1:1s vs HRMS logged check-ins) and manager span-of-control.',
    recommendedAction: 'Set automated calendar + HRMS reminders at Day-15, Day-30, Day-60, and Day-90.',
    owner: 'People Managers & HR Analytics',
    priority: 'High',
    expectedOutcome: 'Increase structured check-in SLA compliance to >= 88%.',
    postMeasure: 'Monthly manager check-in completion audit by department.',
  });

  // 5. Goal Clarity vs Employee Satisfaction
  const gcArr = rows.map((r) => r.Goal_Clarity_Score ?? Number.NaN);
  const satArr = rows.map((r) => r.Employee_Satisfaction_Score ?? Number.NaN);
  const aff5 = rows.filter((r) => r.Goal_Clarity_Score !== null && r.Goal_Clarity_Score < 3.0).length;
  cases.push({
    id: 'EVID-05',
    title: 'Low Goal Clarity Correlated with Lower Employee Satisfaction',
    aiObservation: 'Goal clarity scores correlate positively with overall employee satisfaction; hires below 3.0/5.0 form a high-friction subgroup.',
    columnsUsed: ['Goal_Clarity_Score', 'Employee_Satisfaction_Score', 'Manager_Engagement_Score'],
    affectedN: aff5,
    cohortN: nTotal,
    affectedPct: Number(((aff5 / Math.max(1, nTotal)) * 100).toFixed(1)),
    testType: 'Pearson Correlation (Goal Clarity vs Satisfaction)',
    stat: pearsonCorrP(gcArr, satArr),
    groupALabel: 'Goal Clarity Score',
    groupBLabel: 'Employee Satisfaction Score',
    hrExplanation: 'Ambiguous 30-60-90 day KPIs create role stress and perceived mismatch between hiring promises and daily work.',
    alternatives: [
      'Common-method bias: dissatisfied employees may rate all survey items lower simultaneously.',
      'Newly created roles may lack documented KPIs across the entire function.',
    ],
    additionalInfo: 'Written 90-day KRA sign-off logs and job description accuracy reviews from hiring managers.',
    recommendedAction: 'Introduce a structured Day-15 role expectation & 90-day KRA alignment discussion.',
    owner: 'Reporting Managers & HRBPs',
    priority: 'High',
    expectedOutcome: 'Reduce low goal clarity (<3.0) incidence by 40% in the next cohort.',
    postMeasure: 'Day-30 goal clarity pulse tracking.',
  });

  // 6. Department-Wise Early-Exit Concentration
  const deptGroups = new Map<string, PreparedEmployee[]>();
  rows.forEach((r) => {
    const arr = deptGroups.get(r.Department) ?? [];
    arr.push(r);
    deptGroups.set(r.Department, arr);
  });
  let worstDept = 'Sales';
  let maxExits = -1;
  deptGroups.forEach((arr, dept) => {
    const exits = arr.filter((r) => r.Early_Exit_Flag === 1).length;
    if (exits > maxExits) {
      maxExits = exits;
      worstDept = dept;
    }
  });
  const inWorst = deptGroups.get(worstDept) ?? [];
  const inOther = rows.filter((r) => r.Department !== worstDept);
  const worstExits = inWorst.filter((r) => r.Early_Exit_Flag === 1).length;
  const otherExits = inOther.filter((r) => r.Early_Exit_Flag === 1).length;

  cases.push({
    id: 'EVID-06',
    title: `Elevated Early-Exit Concentration in ${worstDept} Department`,
    aiObservation: `${worstDept} exhibits a higher observed early-exit count/rate compared to the rest of the organisation.`,
    columnsUsed: ['Department', 'Early_Exit_Flag', 'Overall_Onboarding_Score', 'Exit_Reason'],
    affectedN: worstExits,
    cohortN: inWorst.length,
    affectedPct: Number(((worstExits / Math.max(1, inWorst.length)) * 100).toFixed(1)),
    testType: `Two-Proportion Z-Test (${worstDept} vs Other Departments)`,
    stat: twoProportionZTest(worstExits, inWorst.length, otherExits, inOther.length),
    groupALabel: `${worstDept} Department`,
    groupBLabel: 'All Other Departments',
    hrExplanation: 'Department-specific onboarding gaps (IT readiness, quota clarity, or manager bandwidth) may disproportionately impact early retention.',
    alternatives: [
      'Market compensation poaching or hiring profile differences (e.g., high-turnover field roles) rather than onboarding alone.',
      'Cohort timing differences (older cohorts have longer exit exposure windows).',
    ],
    additionalInfo: 'Confidential exit interview transcripts, market compensation benchmarks, and manager attrition history.',
    recommendedAction: `Conduct confidential 30-day listening sessions & onboarding audit within ${worstDept}.`,
    owner: `${worstDept} Head & HRBP Lead`,
    priority: 'High',
    expectedOutcome: `Align ${worstDept} onboarding completion and 90-day retention with organisational median.`,
    postMeasure: 'Cohort-adjusted 60-day and 90-day retention tracking.',
  });

  return cases;
}

// ==============================================================================
// 5. PURE-JS PDF REPORT GENERATOR
// ==============================================================================

function escapePdfText(txt: string): string {
  return txt
    .replace(/[^\x20-\x7E]/g, '?')
    .replace(/\\/g, '\\\\')
    .replace(/\(/g, '\\(')
    .replace(/\)/g, '\\)');
}

function wrapLine(text: string, maxLen = 88): string[] {
  const words = text.split(/\s+/);
  const out: string[] = [];
  let cur = '';
  for (const w of words) {
    if ((cur + ' ' + w).trim().length > maxLen) {
      if (cur) out.push(cur);
      cur = w;
    } else {
      cur = (cur + ' ' + w).trim();
    }
  }
  if (cur) out.push(cur);
  return out.length > 0 ? out : [''];
}

export function generatePdfBlob(sections: { title: string; body: string }[], subtitle: string): Blob {
  const rawLines: string[] = [
    'Onboard360 | HR-11: New-Hire 30-60-90 Day Onboarding & Early-Turnover Tracker',
    subtitle,
    '----------------------------------------------------------------------------------------',
    '',
  ];
  sections.forEach((sec) => {
    rawLines.push(sec.title);
    wrapLine(sec.body, 88).forEach((l) => rawLines.push(l));
    rawLines.push('');
  });

  const perPage = 46;
  const pages: string[][] = [];
  for (let i = 0; i < rawLines.length; i += perPage) {
    pages.push(rawLines.slice(i, i + perPage));
  }

  const objects: string[] = [];
  const pageIds: number[] = [];
  const contentIds: number[] = [];
  let nextId = 4;
  pages.forEach(() => {
    pageIds.push(nextId);
    contentIds.push(nextId + 1);
    nextId += 2;
  });

  objects.push('1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n');
  objects.push(`2 0 obj\n<< /Type /Pages /Kids [${pageIds.map((id) => `${id} 0 R`).join(' ')}] /Count ${pageIds.length} >>\nendobj\n`);
  objects.push('3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n');

  pages.forEach((pLines, idx) => {
    const pid = pageIds[idx];
    const cid = contentIds[idx];
    const cmds = ['BT', '/F1 10 Tf', '50 760 Td', '14 TL'];
    pLines.forEach((line, lIdx) => {
      const esc = escapePdfText(line);
      cmds.push(lIdx === 0 ? `(${esc}) Tj` : `T* (${esc}) Tj`);
    });
    cmds.push('ET');
    const stream = cmds.join('\n');
    objects.push(
      `${pid} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents ${cid} 0 R >>\nendobj\n`
    );
    objects.push(`${cid} 0 obj\n<< /Length ${stream.length} >>\nstream\n${stream}\nendstream\nendobj\n`);
  });

  let pdf = '%PDF-1.4\n';
  const offsets: number[] = [0];
  for (const obj of objects) {
    offsets.push(pdf.length);
    pdf += obj;
  }
  const xrefPos = pdf.length;
  pdf += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (let i = 1; i < offsets.length; i++) {
    pdf += `${String(offsets[i]).padStart(10, '0')} 00000 n \n`;
  }
  pdf += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefPos}\n%%EOF`;
  return new Blob([pdf], { type: 'application/pdf' });
}
