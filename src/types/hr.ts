export interface EmployeeRecord {
  Hire_ID: string;
  Hire_Date: string;
  Department: string;
  Job_Level: string;
  Employment_Type: string;
  Pre_Boarding_Done: number | null;
  IT_Setup_Day1: number | null;
  Buddy_Assigned: number | null;
  Goal_Clarity_Score: number | null;
  Day15_Checkin_Completed: number | null;
  Day30_Checkin_Completed: number | null;
  Day30_Checkin_Score: number | null;
  Day60_Checkin_Completed: number | null;
  Day60_Checkin_Score: number | null;
  Day90_Checkin_Completed: number | null;
  Day90_Checkin_Score: number | null;
  Manager_Engagement_Score: number | null;
  Training_Completion_Percentage: number | null;
  Employee_Satisfaction_Score: number | null;
  Early_Exit_Flag: number | null;
  Exit_Date: string;
  Exit_Reason: string;
  Current_Employment_Status: string;
}

export interface PreparedEmployee extends EmployeeRecord {
  _rowNum: number;
  hireDateMs: number | null;
  exitDateMs: number | null;
  hireCohort: string;
  observedDays: number;
  tenureWindowDays: number;
  dataQualityStatus: 'Valid' | 'Needs Review';
  overallOnboardingScore: number;
  activityCompletionPct: number;
  experienceScore5: number;
  experienceScorePct: number;
  onboardingStatus: 'On Track' | 'Partial Gaps' | 'Critical Attention';
  completedActivities: number;
  pendingActivities: number;
}

export interface QualityIssueSummary {
  category: string;
  count: number;
  resolution: string;
}

export interface AffectedRowDetail {
  rowNum: number;
  hireId: string;
  context: string;
  issueDetail: string;
}

export interface QualityReport {
  validSchema: boolean;
  missingColumns: string[];
  issues: QualityIssueSummary[];
  affectedRows: AffectedRowDetail[];
  totalRows: number;
  cleanRows: number;
}

export interface ScorecardWeights {
  preBoarding: number;
  itSetup: number;
  buddy: number;
  day15: number;
  day30: number;
  day60: number;
  day90: number;
  feedbackGoal: number;
}

export interface MilestoneRetention {
  milestoneDays: number;
  rate: number | null;
  eligible: number;
  retained: number;
  censored: number;
  exitedByMilestone: number;
}

export interface KaplanMeierPoint {
  day: number;
  survivalPct: number;
  atRisk: number;
  events: number;
}

export type SnapshotKey = 'day15' | 'day30' | 'day60';

export interface ModelMetricsRow {
  model: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  rocAuc: number | null;
  cvF1Mean: number;
}

export interface ScoredRiskRow {
  hireId: string;
  department: string;
  jobLevel: string;
  preBoardingDone: number | null;
  itSetupDay1: number | null;
  buddyAssigned: number | null;
  goalClarityScore: number | null;
  day30CheckinScore: number | null;
  managerEngagementScore: number | null;
  earlyExitFlag: number | null;
  riskProbability: number;
  riskCategory: 'Low Risk' | 'Medium Risk' | 'High Risk';
  contributingFactors: string;
}

export interface MLComparisonResult {
  ok: boolean;
  reason?: string;
  nSamples: number;
  nPos: number;
  nNeg: number;
  imbalancePct: number;
  metrics: ModelMetricsRow[];
  bestModel: string;
  confusionMatrices: Record<string, number[][]>;
  importance: { feature: string; importance: number }[];
  scoredRows: ScoredRiskRow[];
  featuresUsed: string[];
}

export type StatisticalResult =
  | {
      kind: 'mean_diff';
      valid: true;
      n1: number;
      n2: number;
      mean1: number;
      mean2: number;
      diff: number;
      ciLow: number;
      ciHigh: number;
      tStat: number;
      pValue: number;
      cohensD: number;
    }
  | {
      kind: 'prop_diff';
      valid: true;
      n1: number;
      n2: number;
      rate1: number;
      rate2: number;
      diffPp: number;
      ciLow: number;
      ciHigh: number;
      zStat: number;
      pValue: number;
    }
  | {
      kind: 'corr';
      valid: true;
      n: number;
      r: number;
      pValue: number;
    }
  | {
      kind: 'invalid';
      valid: false;
      reason: string;
    };

export interface EvidenceCase {
  id: string;
  title: string;
  aiObservation: string;
  columnsUsed: string[];
  affectedN: number;
  cohortN: number;
  affectedPct: number;
  testType: string;
  stat: StatisticalResult;
  groupALabel: string;
  groupBLabel: string;
  hrExplanation: string;
  alternatives: string[];
  additionalInfo: string;
  recommendedAction: string;
  owner: string;
  priority: 'High' | 'Medium' | 'Low';
  expectedOutcome: string;
  postMeasure: string;
}

export type VerificationStatus =
  | 'Pending Verification'
  | 'Verified'
  | 'Rejected'
  | 'Requires Further Investigation';

export interface VerificationDecision {
  status: VerificationStatus;
  comment: string;
  evidenceRef: string;
  reviewer: string;
  updatedAt: string | null;
}

export interface AuditTrailEntry {
  timestamp: string;
  findingId: string;
  decision: VerificationStatus;
  reviewer: string;
  evidenceRef: string;
  notes: string;
}

export type ActionStatus = 'Proposed' | 'In Progress' | 'Completed' | 'Deferred';

export interface ActionTrackerItem {
  actionId: string;
  evidenceId: string;
  identifiedIssue: string;
  supportingEvidence: string;
  recommendedIntervention: string;
  priority: 'High' | 'Medium' | 'Low';
  responsibleOwner: string;
  suggestedDeadline: string;
  actionStatus: ActionStatus;
  expectedOutcome: string;
  postInterventionMeasurement: string;
}
