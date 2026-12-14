"""
HR-11: New-Hire 30-60-90 Day Onboarding & Early-Turnover Tracker
PGDM Human Resource Management Capstone Project | Onboarding & Retention Analytics

A complete HR Decision-Support Prototype implementing:
DATA COLLECTION -> DATA VALIDATION -> HR ANALYTICS -> TRANSPARENT INSIGHT OBSERVATION
-> EVIDENCE VERIFICATION -> HUMAN MANAGER REVIEW -> VERIFIED HR FINDINGS -> HR ACTIONS.

No paid APIs or external LLM keys are used. All insights, statistical checks,
and machine-learning predictions are transparently computed locally.
"""

from __future__ import annotations

import io
import math
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ==============================================================================
# PAGE CONFIGURATION & CORPORATE STYLING
# ==============================================================================

st.set_page_config(
    page_title="Onboard360 | HR-11: 30-60-90 Day Onboarding & Early-Turnover Tracker",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CORPORATE_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hr-banner {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .hr-callout-warn {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        color: #78350f;
        margin-bottom: 0.75rem;
    }
    .hr-callout-info {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        color: #1e3a8a;
        margin-bottom: 0.75rem;
    }
    .hr-callout-danger {
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        color: #7f1d1d;
        margin-bottom: 0.75rem;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.9rem 1rem;
    }
</style>
"""
st.markdown(CORPORATE_CSS, unsafe_allow_html=True)


# ==============================================================================
# CONSTANTS & SCHEMA DEFINITIONS
# ==============================================================================

REQUIRED_COLUMNS: List[str] = [
    "Hire_ID",
    "Hire_Date",
    "Department",
    "Job_Level",
    "Employment_Type",
    "Pre_Boarding_Done",
    "IT_Setup_Day1",
    "Buddy_Assigned",
    "Goal_Clarity_Score",
    "Day15_Checkin_Completed",
    "Day30_Checkin_Completed",
    "Day30_Checkin_Score",
    "Day60_Checkin_Completed",
    "Day60_Checkin_Score",
    "Day90_Checkin_Completed",
    "Day90_Checkin_Score",
    "Manager_Engagement_Score",
    "Training_Completion_Percentage",
    "Employee_Satisfaction_Score",
    "Early_Exit_Flag",
    "Exit_Date",
    "Exit_Reason",
    "Current_Employment_Status",
]

BINARY_COLUMNS: List[str] = [
    "Pre_Boarding_Done",
    "IT_Setup_Day1",
    "Buddy_Assigned",
    "Day15_Checkin_Completed",
    "Day30_Checkin_Completed",
    "Day60_Checkin_Completed",
    "Day90_Checkin_Completed",
    "Early_Exit_Flag",
]

SCORE_1_TO_5_COLUMNS: List[str] = [
    "Goal_Clarity_Score",
    "Day30_Checkin_Score",
    "Day60_Checkin_Score",
    "Day90_Checkin_Score",
    "Manager_Engagement_Score",
    "Employee_Satisfaction_Score",
]

DEPARTMENTS = ["HR", "IT", "Finance", "Sales", "Marketing", "Operations"]
JOB_LEVELS = ["Analyst / Associate", "Executive", "Senior Executive", "Team Lead", "Manager"]
EMPLOYMENT_TYPES = ["Full-Time", "Campus Hire", "Lateral Hire", "Fixed-Term Contract"]
EXIT_REASONS = [
    "Role Expectations Mismatch",
    "Delayed IT & Workspace Readiness",
    "Insufficient Manager Support",
    "Better Compensation Opportunity",
    "Cultural / Team Integration Gap",
    "Personal / Relocation Reasons",
]


# ==============================================================================
# 1. SYNTHETIC DATA GENERATOR (INDIAN CORPORATE ENVIRONMENT)
# ==============================================================================

@st.cache_data(show_spinner=False)
def generate_synthetic_dataset(
    n_records: int = 150,
    seed: int = 42,
    reference_date_iso: str = "2026-03-31",
) -> pd.DataFrame:
    """Generate 150 realistic synthetic employee records for an Indian corporate setup."""
    rng = np.random.default_rng(seed)
    ref_date = date.fromisoformat(reference_date_iso)
    start_date = ref_date - timedelta(days=210)

    dept_weights = [0.10, 0.28, 0.14, 0.20, 0.12, 0.16]
    level_weights = [0.30, 0.30, 0.22, 0.12, 0.06]
    emp_weights = [0.46, 0.20, 0.24, 0.10]

    rows: List[Dict[str, Any]] = []
    for idx in range(1, n_records + 1):
        hire_id = f"IND-{2026000 + idx}"
        days_offset = int(rng.integers(5, 206))
        hire_dt = start_date + timedelta(days=days_offset)
        obs_days = (ref_date - hire_dt).days

        dept = str(rng.choice(DEPARTMENTS, p=dept_weights))
        level = str(rng.choice(JOB_LEVELS, p=level_weights))
        emp_type = str(rng.choice(EMPLOYMENT_TYPES, p=emp_weights))

        dept_it_penalty = 0.14 if dept in ("Sales", "Operations") else (0.04 if dept == "IT" else 0.08)
        dept_mgr_bonus = 0.25 if dept in ("HR", "Finance") else (-0.25 if dept == "Sales" else 0.0)

        pre_boarding = int(rng.random() < (0.82 - (0.08 if emp_type == "Fixed-Term Contract" else 0.0)))
        it_prob = float(np.clip(0.86 - dept_it_penalty - (0.08 if pre_boarding == 0 else 0.0), 0.35, 0.95))
        it_day1 = int(rng.random() < it_prob)
        buddy_prob = float(np.clip(0.78 - (0.14 if dept in ("Sales", "Operations") else 0.0), 0.35, 0.92))
        buddy = int(rng.random() < buddy_prob)

        mgr_eng = float(
            np.clip(rng.normal(3.65 + dept_mgr_bonus + (0.25 if pre_boarding else -0.25), 0.78), 1.0, 5.0)
        )
        goal_clarity = float(
            np.clip(rng.normal(3.55 + (0.35 if buddy else -0.20) + 0.30 * (mgr_eng - 3.5), 0.75), 1.0, 5.0)
        )

        d15_prob = float(np.clip(0.76 + 0.09 * (mgr_eng - 3.5), 0.40, 0.96))
        d15_done = int(rng.random() < d15_prob) if obs_days >= 15 else 0

        d30_prob = float(np.clip(0.72 + 0.10 * (mgr_eng - 3.5) + (0.06 if d15_done else -0.10), 0.30, 0.95))
        d30_done = int(rng.random() < d30_prob) if obs_days >= 30 else 0
        d30_score = float(
            np.clip(
                rng.normal(
                    3.45
                    + (0.48 if it_day1 else -0.58)
                    + (0.28 if buddy else -0.22)
                    + 0.25 * (goal_clarity - 3.5),
                    0.62,
                ),
                1.0,
                5.0,
            )
        )

        d60_prob = float(np.clip(0.68 + 0.10 * (mgr_eng - 3.5) + (0.08 if d30_done else -0.12), 0.25, 0.94))
        d60_done = int(rng.random() < d60_prob) if obs_days >= 60 else 0
        d60_score = float(
            np.clip(rng.normal(0.55 * d30_score + 0.45 * goal_clarity + 0.15 * (mgr_eng - 3.5), 0.55), 1.0, 5.0)
        )

        d90_prob = float(np.clip(0.64 + 0.11 * (mgr_eng - 3.5) + (0.08 if d60_done else -0.12), 0.20, 0.92))
        d90_done = int(rng.random() < d90_prob) if obs_days >= 90 else 0
        d90_score = float(
            np.clip(
                rng.normal(0.50 * d60_score + 0.50 * mgr_eng + (0.15 if d60_done else -0.15), 0.52),
                1.0,
                5.0,
            )
        )

        training_pct = float(
            np.clip(
                rng.normal(76.0 + (8.0 if pre_boarding else -7.0) + (6.0 if it_day1 else -9.0) + 4.0 * (mgr_eng - 3.5), 14.0),
                20.0,
                100.0,
            )
        )
        sat_score = float(
            np.clip(
                rng.normal(
                    0.34 * d30_score + 0.30 * goal_clarity + 0.36 * mgr_eng + (0.22 if buddy else -0.22),
                    0.48,
                ),
                1.0,
                5.0,
            )
        )

        logit = (
            -1.45
            + (0.72 if pre_boarding == 0 else -0.25)
            + (0.85 if it_day1 == 0 else -0.22)
            + (0.62 if buddy == 0 else -0.20)
            + (-0.65 * (goal_clarity - 3.3))
            + (-0.70 * (mgr_eng - 3.4))
            + (-0.52 * (d30_score - 3.4))
            + (-0.025 * (training_pct - 75.0))
            + (0.38 if dept == "Sales" else (-0.25 if dept == "HR" else 0.0))
            + float(rng.normal(0.0, 0.55))
        )
        exit_prob = 1.0 / (1.0 + math.exp(-logit))
        exposure_scale = min(1.0, max(0.18, obs_days / 90.0))
        early_exit = int(rng.random() < (exit_prob * exposure_scale))

        if early_exit == 1 and obs_days >= 8:
            max_exit_day = min(89, obs_days - 1)
            exit_offset = int(rng.integers(7, max(8, max_exit_day + 1)))
            exit_dt = hire_dt + timedelta(days=exit_offset)
            weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.6], dtype=float)
            if goal_clarity < 3.0:
                weights[0] += 2.2
            if it_day1 == 0:
                weights[1] += 2.5
            if mgr_eng < 3.0:
                weights[2] += 2.3
            if buddy == 0:
                weights[4] += 1.8
            weights /= weights.sum()
            exit_reason = str(rng.choice(EXIT_REASONS, p=weights))
            status = "Exited"
            if exit_offset < 15:
                d15_done = 0
            if exit_offset < 30:
                d30_done = 0
            if exit_offset < 60:
                d60_done = 0
            if exit_offset < 90:
                d90_done = 0
            exit_date_str = exit_dt.isoformat()
        else:
            early_exit = 0
            exit_date_str = ""
            exit_reason = ""
            status = "Active"

        rows.append(
            {
                "Hire_ID": hire_id,
                "Hire_Date": hire_dt.isoformat(),
                "Department": dept,
                "Job_Level": level,
                "Employment_Type": emp_type,
                "Pre_Boarding_Done": pre_boarding,
                "IT_Setup_Day1": it_day1,
                "Buddy_Assigned": buddy,
                "Goal_Clarity_Score": round(goal_clarity, 2),
                "Day15_Checkin_Completed": d15_done,
                "Day30_Checkin_Completed": d30_done,
                "Day30_Checkin_Score": round(d30_score, 2),
                "Day60_Checkin_Completed": d60_done,
                "Day60_Checkin_Score": round(d60_score, 2),
                "Day90_Checkin_Completed": d90_done,
                "Day90_Checkin_Score": round(d90_score, 2),
                "Manager_Engagement_Score": round(mgr_eng, 2),
                "Training_Completion_Percentage": round(training_pct, 1),
                "Employee_Satisfaction_Score": round(sat_score, 2),
                "Early_Exit_Flag": early_exit,
                "Exit_Date": exit_date_str,
                "Exit_Reason": exit_reason,
                "Current_Employment_Status": status,
            }
        )

    return pd.DataFrame(rows)


# ==============================================================================
# 2. CSV VALIDATION & NON-DESTRUCTIVE DATA QUALITY ENGINE
# ==============================================================================

def _normalize_binary(val: Any) -> Optional[int]:
    if pd.isna(val):
        return None
    if isinstance(val, (int, np.integer, float, np.floating)):
        if val in (0, 1):
            return int(val)
        return None
    s = str(val).strip().lower()
    if s in ("1", "1.0", "yes", "true", "y", "done", "completed"):
        return 1
    if s in ("0", "0.0", "no", "false", "n", "pending", "not done"):
        return 0
    return None


def validate_and_prepare_dataframe(
    raw_df: pd.DataFrame,
    reference_date: date,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validate uploaded or synthetic dataset without silently discarding invalid rows.
    Returns (prepared_df, quality_report).
    """
    df = raw_df.copy()
    issues: List[Dict[str, Any]] = []
    affected_rows_frames: List[pd.DataFrame] = []

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        return pd.DataFrame(), {
            "valid_schema": False,
            "missing_columns": missing_cols,
            "issues": [
                {
                    "Category": "Missing Required Columns",
                    "Count": len(missing_cols),
                    "Resolution": f"Add the missing columns to your CSV: {', '.join(missing_cols)}",
                }
            ],
            "affected_rows": pd.DataFrame(),
            "total_rows": len(df),
            "clean_rows": 0,
        }

    df["_row_num"] = np.arange(1, len(df) + 1)

    # 1. Duplicate Hire_ID detection
    dup_mask = df["Hire_ID"].duplicated(keep=False) & df["Hire_ID"].notna()
    if dup_mask.any():
        issues.append(
            {
                "Category": "Duplicate Hire_ID",
                "Count": int(dup_mask.sum()),
                "Resolution": "Ensure each employee row has a unique Hire_ID before re-uploading.",
            }
        )
        sub = df.loc[dup_mask, ["_row_num", "Hire_ID", "Department"]].copy()
        sub["Issue_Detail"] = "Duplicate Hire_ID found"
        affected_rows_frames.append(sub)

    # 2. Missing value checks in key metadata
    for col in ["Hire_ID", "Hire_Date", "Department", "Job_Level", "Employment_Type", "Current_Employment_Status"]:
        m = df[col].isna() | (df[col].astype(str).str.strip() == "")
        if m.any():
            issues.append(
                {
                    "Category": f"Missing {col}",
                    "Count": int(m.sum()),
                    "Resolution": f"Populate non-empty values for {col} in the affected rows.",
                }
            )
            sub = df.loc[m, ["_row_num", "Hire_ID", "Department"]].copy()
            sub["Issue_Detail"] = f"Missing required value in {col}"
            affected_rows_frames.append(sub)

    # 3. Date conversion & invalid date detection
    parsed_hire_dt = pd.to_datetime(df["Hire_Date"], errors="coerce")
    bad_hire_dt = parsed_hire_dt.isna()
    if bad_hire_dt.any():
        issues.append(
            {
                "Category": "Invalid Hire_Date",
                "Count": int(bad_hire_dt.sum()),
                "Resolution": "Format Hire_Date as YYYY-MM-DD (e.g., 2026-01-15).",
            }
        )
        sub = df.loc[bad_hire_dt, ["_row_num", "Hire_ID", "Hire_Date"]].copy()
        sub["Issue_Detail"] = "Unparseable Hire_Date"
        affected_rows_frames.append(sub)
    df["Hire_Date_dt"] = parsed_hire_dt

    exit_non_empty = df["Exit_Date"].notna() & (df["Exit_Date"].astype(str).str.strip() != "")
    parsed_exit_dt = pd.to_datetime(df["Exit_Date"], errors="coerce")
    bad_exit_dt = exit_non_empty & parsed_exit_dt.isna()
    if bad_exit_dt.any():
        issues.append(
            {
                "Category": "Invalid Exit_Date",
                "Count": int(bad_exit_dt.sum()),
                "Resolution": "Format Exit_Date as YYYY-MM-DD or leave blank for Active employees.",
            }
        )
        sub = df.loc[bad_exit_dt, ["_row_num", "Hire_ID", "Exit_Date"]].copy()
        sub["Issue_Detail"] = "Unparseable Exit_Date"
        affected_rows_frames.append(sub)
    df["Exit_Date_dt"] = parsed_exit_dt

    # Exit date earlier than hire date
    chrono_bad = df["Hire_Date_dt"].notna() & df["Exit_Date_dt"].notna() & (df["Exit_Date_dt"] < df["Hire_Date_dt"])
    if chrono_bad.any():
        issues.append(
            {
                "Category": "Exit_Date Precedes Hire_Date",
                "Count": int(chrono_bad.sum()),
                "Resolution": "Verify Hire_Date and Exit_Date chronological order.",
            }
        )
        sub = df.loc[chrono_bad, ["_row_num", "Hire_ID", "Hire_Date", "Exit_Date"]].copy()
        sub["Issue_Detail"] = "Exit_Date is earlier than Hire_Date"
        affected_rows_frames.append(sub)

    # 4. Binary conversions & invalid binary detection
    for bcol in BINARY_COLUMNS:
        converted = df[bcol].apply(_normalize_binary)
        invalid_b = df[bcol].notna() & converted.isna()
        if invalid_b.any():
            issues.append(
                {
                    "Category": f"Invalid Binary Flag ({bcol})",
                    "Count": int(invalid_b.sum()),
                    "Resolution": f"Use 0/1 or Yes/No in {bcol}.",
                }
            )
            sub = df.loc[invalid_b, ["_row_num", "Hire_ID", bcol]].copy()
            sub["Issue_Detail"] = f"Invalid binary value in {bcol}"
            affected_rows_frames.append(sub)
        df[bcol] = converted.astype("float")

    # 5. Score range checks
    for scol in SCORE_1_TO_5_COLUMNS:
        num = pd.to_numeric(df[scol], errors="coerce")
        out_of_range = num.notna() & ((num < 1.0) | (num > 5.0))
        non_num = df[scol].notna() & (df[scol].astype(str).str.strip() != "") & num.isna()
        if non_num.any() or out_of_range.any():
            bad_mask = non_num | out_of_range
            issues.append(
                {
                    "Category": f"Invalid Score ({scol})",
                    "Count": int(bad_mask.sum()),
                    "Resolution": f"Ensure {scol} is numeric between 1.0 and 5.0.",
                }
            )
            sub = df.loc[bad_mask, ["_row_num", "Hire_ID", scol]].copy()
            sub["Issue_Detail"] = f"{scol} outside 1.0-5.0 or non-numeric"
            affected_rows_frames.append(sub)
        df[scol] = num

    t_num = pd.to_numeric(df["Training_Completion_Percentage"], errors="coerce")
    t_bad = (df["Training_Completion_Percentage"].notna() & t_num.isna()) | (t_num.notna() & ((t_num < 0) | (t_num > 100)))
    if t_bad.any():
        issues.append(
            {
                "Category": "Invalid Training_Completion_Percentage",
                "Count": int(t_bad.sum()),
                "Resolution": "Ensure Training_Completion_Percentage is numeric between 0 and 100.",
            }
        )
        sub = df.loc[t_bad, ["_row_num", "Hire_ID", "Training_Completion_Percentage"]].copy()
        sub["Issue_Detail"] = "Training_Completion_Percentage outside 0-100"
        affected_rows_frames.append(sub)
    df["Training_Completion_Percentage"] = t_num

    # 6. Exit status consistency check
    status_norm = df["Current_Employment_Status"].astype(str).str.strip().str.lower()
    exit_flag = df["Early_Exit_Flag"].fillna(0)
    inconsistent_1 = (exit_flag == 1) & (status_norm == "active")
    inconsistent_2 = (exit_flag == 0) & (status_norm.isin(["exited", "resigned", "terminated", "separated"]))
    inconsistent_3 = (exit_flag == 1) & df["Exit_Date_dt"].isna()
    inconsistent_mask = inconsistent_1 | inconsistent_2 | inconsistent_3
    if inconsistent_mask.any():
        issues.append(
            {
                "Category": "Inconsistent Exit Status / Exit Date",
                "Count": int(inconsistent_mask.sum()),
                "Resolution": "Align Early_Exit_Flag (1=Exited, 0=Active), Current_Employment_Status, and Exit_Date.",
            }
        )
        sub = df.loc[inconsistent_mask, ["_row_num", "Hire_ID", "Early_Exit_Flag", "Current_Employment_Status", "Exit_Date"]].copy()
        sub["Issue_Detail"] = "Mismatch among Early_Exit_Flag, status, and Exit_Date"
        affected_rows_frames.append(sub)

    # Compute derived observation & survival columns
    ref_ts = pd.Timestamp(reference_date)
    df["Hire_Cohort"] = df["Hire_Date_dt"].dt.to_period("M").astype(str)
    df["Observed_Days"] = np.where(
        df["Exit_Date_dt"].notna(),
        (df["Exit_Date_dt"] - df["Hire_Date_dt"]).dt.days,
        (ref_ts - df["Hire_Date_dt"]).dt.days,
    )
    df["Observed_Days"] = pd.to_numeric(df["Observed_Days"], errors="coerce").clip(lower=0)
    df["Tenure_Window_Days"] = (ref_ts - df["Hire_Date_dt"]).dt.days.clip(lower=0)

    # Row-level validity flag (never silently dropped; exposed for transparent cleaning)
    invalid_row_nums = set()
    if affected_rows_frames:
        affected_df = pd.concat(affected_rows_frames, ignore_index=True)
        invalid_row_nums = set(affected_df["_row_num"].dropna().astype(int).tolist())
    else:
        affected_df = pd.DataFrame(columns=["_row_num", "Hire_ID", "Issue_Detail"])

    df["Data_Quality_Status"] = np.where(df["_row_num"].isin(invalid_row_nums), "Needs Review", "Valid")

    quality_report = {
        "valid_schema": True,
        "missing_columns": [],
        "issues": issues,
        "affected_rows": affected_df,
        "total_rows": len(df),
        "clean_rows": int((df["Data_Quality_Status"] == "Valid").sum()),
    }
    return df, quality_report


# ==============================================================================
# 3. ONBOARDING SCORECARD & EXPERIENCE ENGINE
# ==============================================================================

def compute_onboarding_scores(df: pd.DataFrame, weights: Dict[str, float]) -> pd.DataFrame:
    """
    Compute Activity Completion Score separately from Employee Experience Score.
    A completed checklist activity never implies positive employee experience.
    """
    out = df.copy()
    w_sum = sum(weights.values()) or 1.0

    # Dimension scores (0-100 scale)
    dim_pre = out["Pre_Boarding_Done"].fillna(0) * 100.0
    dim_it = out["IT_Setup_Day1"].fillna(0) * 100.0
    dim_buddy = out["Buddy_Assigned"].fillna(0) * 100.0
    dim_d15 = out["Day15_Checkin_Completed"].fillna(0) * 100.0
    dim_d30 = out["Day30_Checkin_Completed"].fillna(0) * 100.0
    dim_d60 = out["Day60_Checkin_Completed"].fillna(0) * 100.0
    dim_d90 = out["Day90_Checkin_Completed"].fillna(0) * 100.0
    dim_fb_goal = ((out["Goal_Clarity_Score"].fillna(3.0) + out["Employee_Satisfaction_Score"].fillna(3.0)) / 2.0) * 20.0

    out["Overall_Onboarding_Score"] = (
        weights["pre_boarding"] * dim_pre
        + weights["it_setup"] * dim_it
        + weights["buddy"] * dim_buddy
        + weights["day15"] * dim_d15
        + weights["day30"] * dim_d30
        + weights["day60"] * dim_d60
        + weights["day90"] * dim_d90
        + weights["feedback_goal"] * dim_fb_goal
    ) / w_sum

    # Pure Activity Completion % (process checklist only, excludes subjective scores)
    activity_cols = [
        "Pre_Boarding_Done",
        "IT_Setup_Day1",
        "Buddy_Assigned",
        "Day15_Checkin_Completed",
        "Day30_Checkin_Completed",
        "Day60_Checkin_Completed",
        "Day90_Checkin_Completed",
    ]
    out["Activity_Completion_Pct"] = out[activity_cols].fillna(0).mean(axis=1) * 100.0

    # Pure Employee Experience Score (1-5 scale normalized to 0-100)
    exp_cols = ["Goal_Clarity_Score", "Day30_Checkin_Score", "Manager_Engagement_Score", "Employee_Satisfaction_Score"]
    out["Experience_Score_5"] = out[exp_cols].mean(axis=1)
    out["Experience_Score_Pct"] = out["Experience_Score_5"] * 20.0

    # Onboarding status classification
    out["Onboarding_Status"] = np.where(
        out["Overall_Onboarding_Score"] >= 80,
        "On Track",
        np.where(out["Overall_Onboarding_Score"] >= 60, "Partial Gaps", "Critical Attention"),
    )
    out["Completed_Activities"] = out[activity_cols].fillna(0).sum(axis=1).astype(int)
    out["Pending_Activities"] = 7 - out["Completed_Activities"]
    return out


# ==============================================================================
# 4. RETENTION & SURVIVAL ANALYTICS (WITH OBSERVATION CENSORING)
# ==============================================================================

def compute_milestone_retention(df: pd.DataFrame, milestone_days: int) -> Dict[str, Any]:
    """
    Calculate censored milestone retention.
    Employees whose hire-to-reference window < milestone_days and who are still Active
    are CENSORED and NOT counted as retained at that milestone.
    """
    if df.empty or "Tenure_Window_Days" not in df.columns:
        return {"rate": np.nan, "eligible": 0, "retained": 0, "censored": len(df), "exited_by_milestone": 0}

    # Eligible for milestone evaluation: either observed >= milestone_days OR exited within milestone_days
    exited = (df["Early_Exit_Flag"] == 1) & (df["Observed_Days"] <= milestone_days)
    mature_reached = df["Tenure_Window_Days"] >= milestone_days
    eligible_mask = mature_reached | exited
    censored_count = int((~eligible_mask).sum())

    eligible_df = df.loc[eligible_mask]
    eligible_n = len(eligible_df)
    if eligible_n == 0:
        return {"rate": np.nan, "eligible": 0, "retained": 0, "censored": censored_count, "exited_by_milestone": 0}

    exited_by_m = int(((eligible_df["Early_Exit_Flag"] == 1) & (eligible_df["Observed_Days"] <= milestone_days)).sum())
    retained_n = eligible_n - exited_by_m
    rate = (retained_n / eligible_n) * 100.0
    return {
        "rate": rate,
        "eligible": eligible_n,
        "retained": retained_n,
        "censored": censored_count,
        "exited_by_milestone": exited_by_m,
    }


def compute_kaplan_meier_curve(df: pd.DataFrame, max_days: int = 90) -> pd.DataFrame:
    """
    Pure pandas/numpy Kaplan-Meier survival curve over days 0..max_days.
    Properly handles right-censored active employees.
    """
    if df.empty:
        return pd.DataFrame({"Day": [0], "Survival_Pct": [100.0], "At_Risk": [0], "Events": [0]})

    durations = df["Observed_Days"].fillna(0).clip(lower=0, upper=max_days).astype(int).values
    events = ((df["Early_Exit_Flag"] == 1) & (df["Observed_Days"] <= max_days)).astype(int).values

    survival = 1.0
    records = [{"Day": 0, "Survival_Pct": 100.0, "At_Risk": int(len(durations)), "Events": 0}]
    for day in range(1, max_days + 1):
        at_risk = int(np.sum(durations >= day))
        if at_risk == 0:
            break
        d_events = int(np.sum((durations == day) & (events == 1)))
        if d_events > 0:
            survival *= 1.0 - (d_events / at_risk)
        records.append(
            {
                "Day": day,
                "Survival_Pct": round(survival * 100.0, 2),
                "At_Risk": at_risk,
                "Events": d_events,
            }
        )
    return pd.DataFrame(records)


# ==============================================================================
# 5. LEAKAGE-FREE EARLY-EXIT RISK PREDICTION ENGINE
# ==============================================================================

SNAPSHOT_FEATURES: Dict[str, List[str]] = {
    "Day-15 Snapshot (Pre-boarding, IT, Buddy, Day-15)": [
        "Pre_Boarding_Done",
        "IT_Setup_Day1",
        "Buddy_Assigned",
        "Day15_Checkin_Completed",
        "Department",
        "Job_Level",
        "Employment_Type",
    ],
    "Day-30 Snapshot (Adds Day-30 Check-in & Goal Clarity)": [
        "Pre_Boarding_Done",
        "IT_Setup_Day1",
        "Buddy_Assigned",
        "Day15_Checkin_Completed",
        "Day30_Checkin_Completed",
        "Day30_Checkin_Score",
        "Goal_Clarity_Score",
        "Department",
        "Job_Level",
        "Employment_Type",
    ],
    "Day-60 Snapshot (Adds Day-60, Training & Manager Engagement)": [
        "Pre_Boarding_Done",
        "IT_Setup_Day1",
        "Buddy_Assigned",
        "Day15_Checkin_Completed",
        "Day30_Checkin_Completed",
        "Day30_Checkin_Score",
        "Goal_Clarity_Score",
        "Day60_Checkin_Completed",
        "Day60_Checkin_Score",
        "Training_Completion_Percentage",
        "Manager_Engagement_Score",
        "Department",
        "Job_Level",
        "Employment_Type",
    ],
}


def run_early_exit_models(
    df: pd.DataFrame,
    snapshot_key: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Train & compare Logistic Regression, Decision Tree, and Random Forest
    using strictly non-leaking features for the selected onboarding snapshot.
    """
    cols = SNAPSHOT_FEATURES[snapshot_key]
    work = df.copy()
    work = work.loc[work["Early_Exit_Flag"].notna()].copy()

    # For Day-30 or Day-60 snapshots, exclude employees who exited BEFORE the snapshot cutoff
    # to avoid temporal leakage / impossible retrospective conditioning.
    if "Day-30" in snapshot_key:
        work = work.loc[~((work["Early_Exit_Flag"] == 1) & (work["Observed_Days"] < 15))].copy()
    elif "Day-60" in snapshot_key:
        work = work.loc[~((work["Early_Exit_Flag"] == 1) & (work["Observed_Days"] < 30))].copy()

    y = work["Early_Exit_Flag"].astype(int).values
    n_samples = len(work)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    if n_samples < 30 or n_pos < 6 or n_neg < 6:
        return {
            "ok": False,
            "reason": (
                f"Insufficient sample size or outcome variation for reliable ML training "
                f"(n={n_samples}, Early Exits={n_pos}, Retained={n_neg}). Minimum 30 records and 6 events per class required."
            ),
            "n_samples": n_samples,
            "n_pos": n_pos,
            "n_neg": n_neg,
        }

    X_raw = work[cols].copy()
    cat_cols = [c for c in ["Department", "Job_Level", "Employment_Type"] if c in X_raw.columns]
    X_encoded = pd.get_dummies(X_raw, columns=cat_cols, drop_first=False, dtype=float)
    feature_names = list(X_encoded.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.25, random_state=seed, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, class_weight="balanced", random_state=seed)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=4, class_weight="balanced", random_state=seed)),
            ]
        ),
    }

    cv_splits = min(5, n_pos, n_neg)
    cv = StratifiedKFold(n_splits=max(2, cv_splits), shuffle=True, random_state=seed)

    metrics_rows = []
    trained_models = {}
    cms = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        trained_models[name] = pipe
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else preds.astype(float)
        cv_f1 = float(np.mean(cross_val_score(pipe, X_encoded, y, cv=cv, scoring="f1")))
        roc = float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else np.nan
        metrics_rows.append(
            {
                "Model": name,
                "Accuracy": round(float(accuracy_score(y_test, preds)), 3),
                "Precision": round(float(precision_score(y_test, preds, zero_division=0)), 3),
                "Recall": round(float(recall_score(y_test, preds, zero_division=0)), 3),
                "F1_Score": round(float(f1_score(y_test, preds, zero_division=0)), 3),
                "ROC_AUC": round(roc, 3) if not np.isnan(roc) else None,
                "CV_F1_Mean": round(cv_f1, 3),
            }
        )
        cms[name] = confusion_matrix(y_test, preds, labels=[0, 1])

    metrics_df = pd.DataFrame(metrics_rows)
    # Select best model based on composite of F1_Score, Recall, and ROC-AUC (NOT Accuracy alone)
    metrics_df["_composite"] = (
        metrics_df["F1_Score"].fillna(0) * 0.45
        + metrics_df["Recall"].fillna(0) * 0.30
        + metrics_df["ROC_AUC"].fillna(0.5) * 0.25
    )
    best_model_name = str(metrics_df.sort_values("_composite", ascending=False).iloc[0]["Model"])
    metrics_df = metrics_df.drop(columns=["_composite"])

    best_pipe = trained_models[best_model_name]
    all_probs = best_pipe.predict_proba(X_encoded)[:, 1]

    # Feature importance / coefficient magnitudes
    clf = best_pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        importances = np.zeros(len(feature_names))

    imp_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(12)
        .reset_index(drop=True)
    )

    # Risk scoring on full eligible cohort
    scored_df = work[["Hire_ID", "Department", "Job_Level", "Pre_Boarding_Done", "IT_Setup_Day1", "Buddy_Assigned", "Goal_Clarity_Score", "Day30_Checkin_Score", "Manager_Engagement_Score", "Early_Exit_Flag"]].copy()
    scored_df["Risk_Probability"] = np.round(all_probs * 100.0, 1)
    scored_df["Risk_Category"] = np.where(
        scored_df["Risk_Probability"] >= 65.0,
        "High Risk",
        np.where(scored_df["Risk_Probability"] >= 35.0, "Medium Risk", "Low Risk"),
    )

    def _explain_factors(row: pd.Series) -> str:
        factors = []
        if row["IT_Setup_Day1"] == 0:
            factors.append("Delayed Day-1 IT setup")
        if row["Pre_Boarding_Done"] == 0:
            factors.append("Incomplete pre-boarding")
        if row["Buddy_Assigned"] == 0:
            factors.append("No onboarding buddy")
        if pd.notna(row["Goal_Clarity_Score"]) and row["Goal_Clarity_Score"] < 3.0:
            factors.append("Low goal clarity (<3.0)")
        if pd.notna(row["Day30_Checkin_Score"]) and row["Day30_Checkin_Score"] < 3.0:
            factors.append("Low Day-30 feedback (<3.0)")
        if pd.notna(row["Manager_Engagement_Score"]) and row["Manager_Engagement_Score"] < 3.0:
            factors.append("Low manager engagement (<3.0)")
        return "; ".join(factors) if factors else "No major red flags; baseline cohort variance"

    scored_df["Contributing_Factors"] = scored_df.apply(_explain_factors, axis=1)

    imbalance_ratio = round(n_pos / max(1, n_samples) * 100.0, 1)
    return {
        "ok": True,
        "n_samples": n_samples,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "imbalance_pct": imbalance_ratio,
        "metrics_df": metrics_df,
        "best_model": best_model_name,
        "confusion_matrices": cms,
        "importance_df": imp_df,
        "scored_df": scored_df.sort_values("Risk_Probability", ascending=False),
        "features_used": cols,
    }


# ==============================================================================
# 6. PURE PYTHON / NUMPY STATISTICAL VERIFICATION HELPERS
# ==============================================================================

def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def welch_t_and_ci(g1: np.ndarray, g2: np.ndarray) -> Dict[str, Any]:
    """Compute Welch's two-sample difference, 95% CI, effect size (Cohen's d), and two-sided p-value."""
    g1 = g1[~np.isnan(g1)]
    g2 = g2[~np.isnan(g2)]
    n1, n2 = len(g1), len(g2)
    if n1 < 5 or n2 < 5:
        return {"valid": False, "reason": f"Group sizes too small for parametric comparison (n1={n1}, n2={n2}; need >=5 each)."}
    m1, m2 = float(np.mean(g1)), float(np.mean(g2))
    v1, v2 = float(np.var(g1, ddof=1)), float(np.var(g2, ddof=1))
    se = math.sqrt(max(1e-12, v1 / n1 + v2 / n2))
    diff = m1 - m2
    t_stat = diff / se
    # Normal approximation for Welch t when df >= 15; conservative note shown
    p_val = 2.0 * (1.0 - _normal_cdf(abs(t_stat)))
    ci_low = diff - 1.96 * se
    ci_high = diff + 1.96 * se
    pooled_sd = math.sqrt(max(1e-12, ((n1 - 1) * v1 + (n2 - 1) * v2) / max(1, n1 + n2 - 2)))
    cohens_d = diff / pooled_sd
    return {
        "valid": True,
        "n1": n1,
        "n2": n2,
        "mean1": m1,
        "mean2": m2,
        "diff": diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "t_stat": t_stat,
        "p_value": p_val,
        "cohens_d": cohens_d,
    }


def two_proportion_z_test(k1: int, n1: int, k2: int, n2: int) -> Dict[str, Any]:
    """Two-proportion z-test with 95% CI for difference in rates."""
    if n1 < 5 or n2 < 5:
        return {"valid": False, "reason": f"Sample size too small (n1={n1}, n2={n2}; minimum 5 per group)."}
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se_pool = math.sqrt(max(1e-12, p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
    z = (p1 - p2) / se_pool
    p_val = 2.0 * (1.0 - _normal_cdf(abs(z)))
    se_unpooled = math.sqrt(max(1e-12, p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2))
    diff = (p1 - p2) * 100.0
    ci_low = diff - 1.96 * se_unpooled * 100.0
    ci_high = diff + 1.96 * se_unpooled * 100.0
    return {
        "valid": True,
        "n1": n1,
        "n2": n2,
        "rate1": p1 * 100.0,
        "rate2": p2 * 100.0,
        "diff_pp": diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "z_stat": z,
        "p_value": p_val,
    }


def pearson_corr_p(x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    mask = (~np.isnan(x)) & (~np.isnan(y))
    xv, yv = x[mask], y[mask]
    n = len(xv)
    if n < 10 or np.std(xv) == 0 or np.std(yv) == 0:
        return {"valid": False, "reason": "Insufficient paired variance for Pearson correlation."}
    r = float(np.corrcoef(xv, yv)[0, 1])
    r_clamped = max(-0.9999, min(0.9999, r))
    z = 0.5 * math.log((1 + r_clamped) / (1 - r_clamped)) * math.sqrt(max(1, n - 3))
    p_val = 2.0 * (1.0 - _normal_cdf(abs(z)))
    return {"valid": True, "n": n, "r": r, "p_value": p_val}


# ==============================================================================
# 7. ROOT CAUSE HYPOTHESES & EVIDENCE VERIFICATION CATALOG
# ==============================================================================

def build_evidence_cases(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Build 6 structured analytical observations for Root Cause & Evidence Chain."""
    n_total = len(df)
    cases: List[Dict[str, Any]] = []

    # Case 1: Delayed Day-1 IT Setup vs Day-30 Check-in Score
    it_ok = df.loc[df["IT_Setup_Day1"] == 1, "Day30_Checkin_Score"].values
    it_delay = df.loc[df["IT_Setup_Day1"] == 0, "Day30_Checkin_Score"].values
    stat1 = welch_t_and_ci(it_ok, it_delay)
    affected1 = int((df["IT_Setup_Day1"] == 0).sum())
    cases.append(
        {
            "id": "EVID-01",
            "title": "Delayed Day-1 IT Setup and Lower Day-30 Feedback Scores",
            "ai_observation": "Employees without Day-1 IT readiness show lower Day-30 onboarding feedback scores than peers with Day-1 setup.",
            "columns_used": ["IT_Setup_Day1", "Day30_Checkin_Score", "Department"],
            "affected_n": affected1,
            "cohort_n": n_total,
            "affected_pct": round(affected1 / max(1, n_total) * 100.0, 1),
            "test_type": "Welch Two-Sample Comparison (Day-30 Score 1-5)",
            "stat": stat1,
            "group_a_label": "IT Ready on Day 1",
            "group_b_label": "Delayed Day-1 IT Setup",
            "hr_explanation": "Unresolved laptop, VPN, or enterprise access delays prevent new hires from contributing in Weeks 1-3, eroding early confidence.",
            "alternatives": [
                "Sales or Operations hiring surges may drive both IT provisioning bottlenecks and lower role sentiment.",
                "Fixed-term contractors may receive lower-priority hardware provisioning and shorter induction.",
                "Small subgroup size in specific months could exaggerate score differences.",
            ],
            "additional_info": "IT ticketing SLA logs (hours-to-provision), vendor hardware inventory delays, and manager escalation records.",
            "recommended_action": "Introduce a mandatory T-5 day pre-joining IT readiness & asset dispatch checklist.",
            "owner": "IT Service Desk & HR Operations",
            "priority": "High",
            "expected_outcome": "Increase Day-1 IT readiness above 95% and improve Day-30 experience scores.",
            "post_measure": "Weekly Day-1 IT ticket closure audit & Day-30 feedback delta over 2 hiring cohorts.",
        }
    )

    # Case 2: Missing Pre-Boarding vs Overall Onboarding Completion
    pb_ok = df.loc[df["Pre_Boarding_Done"] == 1, "Activity_Completion_Pct"].values
    pb_miss = df.loc[df["Pre_Boarding_Done"] == 0, "Activity_Completion_Pct"].values
    stat2 = welch_t_and_ci(pb_ok, pb_miss)
    affected2 = int((df["Pre_Boarding_Done"] == 0).sum())
    cases.append(
        {
            "id": "EVID-02",
            "title": "Incomplete Pre-Boarding Associated with Lower Activity Completion",
            "ai_observation": "New hires whose pre-boarding documentation and welcome touchpoints were missed show lower overall onboarding activity completion.",
            "columns_used": ["Pre_Boarding_Done", "Activity_Completion_Pct", "Training_Completion_Percentage"],
            "affected_n": affected2,
            "cohort_n": n_total,
            "affected_pct": round(affected2 / max(1, n_total) * 100.0, 1),
            "test_type": "Welch Two-Sample Comparison (Activity Completion %)",
            "stat": stat2,
            "group_a_label": "Pre-Boarding Completed",
            "group_b_label": "Pre-Boarding Missed",
            "hr_explanation": "Skipping pre-joining paperwork and LMS pre-work compresses compliance tasks into Week 1, causing cascading check-in and training delays.",
            "alternatives": [
                "Urgent lateral backfills with short notice periods may skip pre-boarding by necessity.",
                "Notice-period buyouts or late offer acceptances could drive missing pre-boarding.",
            ],
            "additional_info": "Offer-to-joining lead time (days) and HRIS onboarding workflow completion timestamps.",
            "recommended_action": "Automate T-14 and T-7 pre-boarding portal nudges with HRBP escalation at T-3 days.",
            "owner": "Talent Acquisition & HR Operations",
            "priority": "Medium",
            "expected_outcome": "Pre-boarding completion >= 92% across lateral and campus hires.",
            "post_measure": "Monthly pre-boarding SLA audit prior to Day-1 orientation.",
        }
    )

    # Case 3: Missing Onboarding Buddy vs Employee Satisfaction
    bd_ok = df.loc[df["Buddy_Assigned"] == 1, "Employee_Satisfaction_Score"].values
    bd_miss = df.loc[df["Buddy_Assigned"] == 0, "Employee_Satisfaction_Score"].values
    stat3 = welch_t_and_ci(bd_ok, bd_miss)
    affected3 = int((df["Buddy_Assigned"] == 0).sum())
    cases.append(
        {
            "id": "EVID-03",
            "title": "Absence of Assigned Buddy and Lower New-Hire Satisfaction",
            "ai_observation": "Employees without an assigned peer buddy report lower overall onboarding satisfaction scores.",
            "columns_used": ["Buddy_Assigned", "Employee_Satisfaction_Score", "Department"],
            "affected_n": affected3,
            "cohort_n": n_total,
            "affected_pct": round(affected3 / max(1, n_total) * 100.0, 1),
            "test_type": "Welch Two-Sample Comparison (Satisfaction Score 1-5)",
            "stat": stat3,
            "group_a_label": "Buddy Assigned",
            "group_b_label": "No Buddy Assigned",
            "hr_explanation": "Peers provide psychological safety and informal cultural navigation that formal HR induction cannot replace.",
            "alternatives": [
                "Remote/field Sales teams may lack co-located peers to serve as buddies AND face higher role stress.",
                "Managers who neglect buddy assignment may also be less engaged overall.",
            ],
            "additional_info": "Work location (hybrid vs field), buddy interaction frequency logs, and team tenure mix.",
            "recommended_action": "Implement a structured buddy matching pool with automated Day-1 assignment confirmation.",
            "owner": "HR Business Partners & Dept Leads",
            "priority": "Medium",
            "expected_outcome": "Achieve >= 90% Day-1 buddy assignment coverage across all departments.",
            "post_measure": "Day-15 pulse question verifying buddy interaction quality.",
        }
    )

    # Case 4: Manager Check-In Frequency vs Experience Scores
    df_tmp = df.copy()
    df_tmp["_checkins_done"] = df_tmp[["Day15_Checkin_Completed", "Day30_Checkin_Completed", "Day60_Checkin_Completed"]].sum(axis=1)
    high_chk = df_tmp.loc[df_tmp["_checkins_done"] >= 2, "Employee_Satisfaction_Score"].values
    low_chk = df_tmp.loc[df_tmp["_checkins_done"] < 2, "Employee_Satisfaction_Score"].values
    stat4 = welch_t_and_ci(high_chk, low_chk)
    affected4 = int((df_tmp["_checkins_done"] < 2).sum())
    cases.append(
        {
            "id": "EVID-04",
            "title": "Low Manager Check-In Cadence and Reduced Experience Scores",
            "ai_observation": "New hires receiving fewer than 2 structured check-ins in their first 60 days show lower satisfaction scores.",
            "columns_used": ["Day15_Checkin_Completed", "Day30_Checkin_Completed", "Day60_Checkin_Completed", "Employee_Satisfaction_Score"],
            "affected_n": affected4,
            "cohort_n": n_total,
            "affected_pct": round(affected4 / max(1, n_total) * 100.0, 1),
            "test_type": "Welch Two-Sample Comparison (>=2 Check-ins vs <2 Check-ins)",
            "stat": stat4,
            "group_a_label": ">= 2 Check-Ins Completed",
            "group_b_label": "< 2 Check-Ins Completed",
            "hr_explanation": "Irregular manager check-ins delay constructive feedback and leave role ambiguities unresolved.",
            "alternatives": [
                "Employees who exited early before Day-60 naturally have fewer completed check-ins (reverse causality / censoring bias).",
                "High-performing autonomous senior hires may informally skip formal check-in logging.",
            ],
            "additional_info": "Calendar meeting logs (informal 1:1s vs HRMS logged check-ins) and manager span-of-control.",
            "recommended_action": "Set automated calendar + HRMS reminders at Day-15, Day-30, Day-60, and Day-90.",
            "owner": "People Managers & HR Analytics",
            "priority": "High",
            "expected_outcome": "Increase structured check-in SLA compliance to >= 88%.",
            "post_measure": "Monthly manager check-in completion audit by department.",
        }
    )

    # Case 5: Goal Clarity vs Manager Engagement & Early Exit
    corr5 = pearson_corr_p(df["Goal_Clarity_Score"].values, df["Employee_Satisfaction_Score"].values)
    affected5 = int((df["Goal_Clarity_Score"] < 3.0).sum())
    cases.append(
        {
            "id": "EVID-05",
            "title": "Low Goal Clarity Correlated with Lower Employee Satisfaction",
            "ai_observation": "Goal clarity scores correlate positively with overall employee satisfaction; hires below 3.0/5.0 form a high-friction subgroup.",
            "columns_used": ["Goal_Clarity_Score", "Employee_Satisfaction_Score", "Manager_Engagement_Score"],
            "affected_n": affected5,
            "cohort_n": n_total,
            "affected_pct": round(affected5 / max(1, n_total) * 100.0, 1),
            "test_type": "Pearson Correlation (Goal Clarity vs Satisfaction)",
            "stat": corr5,
            "group_a_label": "Goal Clarity Score",
            "group_b_label": "Employee Satisfaction Score",
            "hr_explanation": "Ambiguous 30-60-90 day KPIs create role stress and perceived mismatch between hiring promises and daily work.",
            "alternatives": [
                "Common-method bias: dissatisfied employees may rate all survey items lower simultaneously.",
                "Newly created roles may lack documented KPIs across the entire function.",
            ],
            "additional_info": "Written 90-day KRA sign-off logs and job description accuracy reviews from hiring managers.",
            "recommended_action": "Introduce a structured Day-15 role expectation & 90-day KRA alignment discussion.",
            "owner": "Reporting Managers & HRBPs",
            "priority": "High",
            "expected_outcome": "Reduce low goal clarity (<3.0) incidence by 40% in the next cohort.",
            "post_measure": "Day-30 goal clarity pulse tracking.",
        }
    )

    # Case 6: Department-Wise Onboarding Quality vs Early Exits
    dept_rates = df.groupby("Department", dropna=True).agg(
        n=("Hire_ID", "count"),
        exits=("Early_Exit_Flag", "sum"),
        avg_score=("Overall_Onboarding_Score", "mean"),
    ).reset_index()
    worst_dept = dept_rates.sort_values("exits", ascending=False).iloc[0]["Department"] if not dept_rates.empty else "Sales"
    in_worst = df[df["Department"] == worst_dept]
    in_other = df[df["Department"] != worst_dept]
    stat6 = two_proportion_z_test(
        int(in_worst["Early_Exit_Flag"].sum()),
        len(in_worst),
        int(in_other["Early_Exit_Flag"].sum()),
        len(in_other),
    )
    cases.append(
        {
            "id": "EVID-06",
            "title": f"Elevated Early-Exit Concentration in {worst_dept} Department",
            "ai_observation": f"{worst_dept} exhibits a higher observed early-exit rate compared to the rest of the organisation.",
            "columns_used": ["Department", "Early_Exit_Flag", "Overall_Onboarding_Score", "Exit_Reason"],
            "affected_n": int(in_worst["Early_Exit_Flag"].sum()),
            "cohort_n": len(in_worst),
            "affected_pct": round(int(in_worst["Early_Exit_Flag"].sum()) / max(1, len(in_worst)) * 100.0, 1),
            "test_type": f"Two-Proportion Z-Test ({worst_dept} vs Other Departments)",
            "stat": stat6,
            "group_a_label": f"{worst_dept} Department",
            "group_b_label": "All Other Departments",
            "hr_explanation": "Department-specific onboarding gaps (IT readiness, quota clarity, or manager bandwidth) may disproportionately impact early retention.",
            "alternatives": [
                "Market compensation poaching or hiring profile differences (e.g., high-turnover field roles) rather than onboarding alone.",
                "Cohort timing differences (older cohorts have longer exit exposure windows).",
            ],
            "additional_info": "Confidential exit interview transcripts, market compensation benchmarks, and manager attrition history.",
            "recommended_action": f"Conduct confidential 30-day listening sessions & onboarding audit within {worst_dept}.",
            "owner": f"{worst_dept} Head & HRBP Lead",
            "priority": "High",
            "expected_outcome": f"Align {worst_dept} onboarding completion and 90-day retention with organisational median.",
            "post_measure": "Cohort-adjusted 60-day and 90-day retention tracking.",
        }
    )

    return cases


# ==============================================================================
# 8. PURE-PYTHON PDF REPORT GENERATOR (NO EXTERNAL DEPENDENCY REQUIRED)
# ==============================================================================

def _escape_pdf_text(txt: str) -> str:
    clean = txt.encode("latin-1", errors="replace").decode("latin-1")
    return clean.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def generate_pdf_report_bytes(lines: List[str]) -> bytes:
    """Create a valid multi-line single/multi-page PDF document using pure Python."""
    pages_lines: List[List[str]] = []
    per_page = 46
    for i in range(0, len(lines), per_page):
        pages_lines.append(lines[i : i + per_page])
    if not pages_lines:
        pages_lines = [["HR-11 Capstone Management Report"]]

    objects: List[str] = []
    # 1: Catalog, 2: Pages, 3: Font
    page_obj_ids = []
    content_obj_ids = []
    next_id = 4
    for _ in pages_lines:
        page_obj_ids.append(next_id)
        content_obj_ids.append(next_id + 1)
        next_id += 2

    objects.append("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_ids)} >>\nendobj\n")
    objects.append("3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for pid, cid, p_lines in zip(page_obj_ids, content_obj_ids, pages_lines):
        stream_cmds = ["BT", "/F1 10 Tf", "50 760 Td", "14 TL"]
        for idx, line in enumerate(p_lines):
            esc = _escape_pdf_text(line[:96])
            if idx == 0:
                stream_cmds.append(f"({esc}) Tj")
            else:
                stream_cmds.append(f"T* ({esc}) Tj")
        stream_cmds.append("ET")
        stream_data = "\n".join(stream_cmds)
        objects.append(
            f"{pid} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>\nendobj\n"
        )
        objects.append(
            f"{cid} 0 obj\n<< /Length {len(stream_data.encode('latin-1'))} >>\nstream\n{stream_data}\nendstream\nendobj\n"
        )

    pdf_parts = ["%PDF-1.4\n"]
    offsets = [0]
    for obj in objects:
        offsets.append(sum(len(p.encode("latin-1")) for p in pdf_parts))
        pdf_parts.append(obj)

    xref_pos = sum(len(p.encode("latin-1")) for p in pdf_parts)
    pdf_parts.append(f"xref\n0 {len(objects) + 1}\n")
    pdf_parts.append("0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf_parts.append(f"{off:010d} 00000 n \n")
    pdf_parts.append(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF"
    )
    return "".join(pdf_parts).encode("latin-1")


# ==============================================================================
# 9. SESSION STATE INITIALIZATION
# ==============================================================================

def init_session_state() -> None:
    if "verification_state" not in st.session_state:
        st.session_state["verification_state"] = {}
    if "audit_trail" not in st.session_state:
        st.session_state["audit_trail"] = []
    if "action_tracker" not in st.session_state:
        st.session_state["action_tracker"] = []
    if "resp_ai_checklist" not in st.session_state:
        st.session_state["resp_ai_checklist"] = {
            "remove_pii": True,
            "aggregate_feedback": True,
            "no_unauthorized_disclosure": True,
            "min_group_enforced": True,
            "prevent_reidentification": True,
            "secure_csv_handling": True,
            "no_adverse_decisions": True,
            "label_synthetic_vs_real": True,
        }


init_session_state()


# ==============================================================================
# 10. SIDEBAR: DATA INPUT MODES, FILTERS & GOVERNANCE CONTROLS
# ==============================================================================

with st.sidebar:
    st.title("HR-11 Controls")
    st.caption("PGDM HR Capstone | Onboarding & Retention Analytics")

    data_mode = st.radio(
        "Data Input Mode",
        options=["Mode A: Synthetic Dataset (150 Indian Corporate Records)", "Mode B: Custom CSV Upload"],
        index=0,
    )

    ref_date_input = st.date_input("Observation Reference Date", value=date(2026, 12, 13))
    seed_val = st.number_input("Synthetic Random Seed", min_value=1, max_value=9999, value=42, step=1)
    min_group_size = st.number_input(
        "Min Reporting Group Size (Confidentiality)",
        min_value=3,
        max_value=25,
        value=5,
        step=1,
        help="Subgroups smaller than this threshold are suppressed in management reports to prevent re-identification.",
    )
    replacement_cost_inr = st.number_input(
        "Synthetic Est. Early-Exit Cost (INR)",
        min_value=25000,
        max_value=1500000,
        value=185000,
        step=5000,
        help="Illustrative synthetic estimate in INR for academic cost-of-turnover modelling only.",
    )

    is_synthetic = data_mode.startswith("Mode A")
    raw_df = pd.DataFrame()
    uploaded_filename = None

    if is_synthetic:
        raw_df = generate_synthetic_dataset(
            n_records=150,
            seed=int(seed_val),
            reference_date_iso=ref_date_input.isoformat(),
        )
        st.info("Synthetic Mode Active: 150 simulated Indian corporate hires. Do not treat synthetic patterns as real-world proof.")
        csv_bytes = raw_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Sample CSV (150 rows)",
            data=csv_bytes,
            file_name=f"hr11_sample_synthetic_seed_{int(seed_val)}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        uploaded_file = st.file_uploader("Upload Onboarding CSV", type=["csv"])
        sample_df_for_dl = generate_synthetic_dataset(150, int(seed_val), ref_date_input.isoformat())
        st.download_button(
            "Download CSV Template (Sample)",
            data=sample_df_for_dl.to_csv(index=False).encode("utf-8"),
            file_name="hr11_csv_template.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if uploaded_file is not None:
            uploaded_filename = uploaded_file.name
            try:
                raw_df = pd.read_csv(uploaded_file)
                max_csv_dt = pd.concat(
                    [
                        pd.to_datetime(raw_df.get("Hire_Date"), errors="coerce"),
                        pd.to_datetime(raw_df.get("Exit_Date"), errors="coerce"),
                    ]
                ).max()
                if pd.notna(max_csv_dt) and max_csv_dt.date() > ref_date_input:
                    ref_date_input = max_csv_dt.date()
                    st.info(f"Observation Reference Date auto-adjusted to {ref_date_input.isoformat()} to match uploaded CSV dates.")
            except Exception as exc:
                st.error(f"Could not parse CSV file: {exc}")
                raw_df = pd.DataFrame()
        else:
            st.warning("Upload a CSV file or switch to Mode A to explore the prototype.")


# ==============================================================================
# HEADER & BUSINESS CONTEXT BANNER
# ==============================================================================

st.markdown(
    """
    <div class="hr-banner">
        <h2 style="margin:0 0 0.25rem 0;">Onboard360 &mdash; HR-11: New-Hire 30-60-90 Day Onboarding &amp; Early-Turnover Tracker</h2>
        <div style="color:#475569; font-size:0.92rem;">
            PGDM Human Resource Management Capstone &middot; Presented by <strong>Diya Patole</strong> &amp; <strong>Vedika Tembe</strong> &middot;
            Data Collection &rarr; Validation &rarr; Analytics &rarr; Evidence Verification &rarr; Human Manager Review &rarr; HR Actions
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("Business Context & Benchmark Disclaimer (External Literature vs. Dataset Evidence)", expanded=False):
    st.markdown(
        """
        - **Contextual Industry Benchmark (External Assumption):** HR literature commonly cites that **up to 20% of early employee turnover** can occur within the initial onboarding window due to incomplete pre-boarding, delayed IT setup, missing buddies, unclear role expectations, or insufficient manager check-ins.
        - **Important Analytical Safeguard:** That 20% benchmark is **contextual background only**, not a verified finding from your dataset.
        - **Data Provenance:** Currently running on **{}**. All financial estimates in **INR (₹)** are clearly labelled synthetic modelling estimates.
        """.format(
            f"Mode A: Synthetic Dataset (Seed {int(seed_val)}, 150 records)"
            if is_synthetic
            else f"Mode B: Custom CSV Upload ({uploaded_filename or 'Awaiting File'})"
        )
    )


if raw_df.empty:
    st.info("No dataset loaded yet. Please upload a CSV file in the sidebar or select Mode A (Synthetic Dataset).")
    st.stop()


# Validate dataset non-destructively
prepared_df, quality_report = validate_and_prepare_dataframe(raw_df, ref_date_input)

if not quality_report["valid_schema"]:
    st.error("CSV Schema Validation Failed: Required columns are missing.")
    st.table(pd.DataFrame(quality_report["issues"]))
    st.stop()

# Show Data Quality Report whenever issues exist or in Mode B
if quality_report["issues"] or not is_synthetic:
    with st.expander(
        f"Data Quality & Validation Report — {quality_report['clean_rows']} / {quality_report['total_rows']} Clean Rows",
        expanded=bool(quality_report["issues"]),
    ):
        if not quality_report["issues"]:
            st.success("All required columns, data types, dates, binary flags, score bounds, and exit statuses passed validation.")
        else:
            st.warning(
                "Validation detected data quality issues. Invalid rows are NEVER silently discarded — inspect affected rows below and resolve before executive reporting."
            )
            st.dataframe(pd.DataFrame(quality_report["issues"]), use_container_width=True, hide_index=True)
            st.markdown("**Affected Rows Requiring Resolution**")
            st.dataframe(quality_report["affected_rows"], use_container_width=True, hide_index=True)

        cleaned_only_df = prepared_df.loc[prepared_df["Data_Quality_Status"] == "Valid", REQUIRED_COLUMNS].copy()
        st.download_button(
            "Download Cleaned Dataset (Valid Rows Only CSV)",
            data=cleaned_only_df.to_csv(index=False).encode("utf-8"),
            file_name="hr11_cleaned_dataset.csv",
            mime="text/csv",
        )


# Sidebar Scorecard Weights & Dashboard Filters
with st.sidebar:
    st.divider()
    st.subheader("Global Dashboard Filters")
    all_depts = sorted([d for d in prepared_df["Department"].dropna().unique()])
    sel_depts = st.multiselect("Department", options=all_depts, default=all_depts)

    all_cohorts = sorted([c for c in prepared_df["Hire_Cohort"].dropna().unique() if c != "NaT"])
    sel_cohorts = st.multiselect("Hiring Cohort (Month)", options=all_cohorts, default=all_cohorts)

    all_statuses = sorted([s for s in prepared_df["Current_Employment_Status"].dropna().unique()])
    sel_statuses = st.multiselect("Employment Status", options=all_statuses, default=all_statuses)

    valid_dates = prepared_df["Hire_Date_dt"].dropna()
    if not valid_dates.empty:
        min_dt, max_dt = valid_dates.min().date(), valid_dates.max().date()
        date_range = st.date_input("Hire Date Range", value=(min_dt, max_dt), min_value=min_dt, max_value=max_dt)
    else:
        date_range = None

    st.divider()
    st.subheader("Scorecard Weights")
    w_pre = st.slider("Pre-Boarding", 0, 30, 15)
    w_it = st.slider("Day-1 IT Readiness", 0, 30, 15)
    w_buddy = st.slider("Buddy Assignment", 0, 30, 10)
    w_d15 = st.slider("Day-15 Check-In", 0, 30, 10)
    w_d30 = st.slider("Day-30 Check-In", 0, 30, 15)
    w_d60 = st.slider("Day-60 Check-In", 0, 30, 10)
    w_d90 = st.slider("Day-90 Check-In", 0, 30, 10)
    w_fb = st.slider("Feedback & Goal Clarity", 0, 30, 15)


weights_cfg = {
    "pre_boarding": w_pre,
    "it_setup": w_it,
    "buddy": w_buddy,
    "day15": w_d15,
    "day30": w_d30,
    "day60": w_d60,
    "day90": w_d90,
    "feedback_goal": w_fb,
}

# Score full prepared data, then apply global filters
scored_full_df = compute_onboarding_scores(prepared_df, weights_cfg)

mask = pd.Series(True, index=scored_full_df.index)
if sel_depts:
    mask &= scored_full_df["Department"].isin(sel_depts)
if sel_cohorts:
    mask &= scored_full_df["Hire_Cohort"].isin(sel_cohorts)
if sel_statuses:
    mask &= scored_full_df["Current_Employment_Status"].isin(sel_statuses)
if isinstance(date_range, tuple) and len(date_range) == 2:
    d_start, d_end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    mask &= (scored_full_df["Hire_Date_dt"] >= d_start) & (scored_full_df["Hire_Date_dt"] <= d_end)

filtered_df = scored_full_df.loc[mask].copy()

if filtered_df.empty:
    st.warning("No employee records match the selected sidebar filters. Please widen your filter selection.")
    st.stop()

# Precompute key analytical summaries shared across tabs
ret_30 = compute_milestone_retention(filtered_df, 30)
ret_60 = compute_milestone_retention(filtered_df, 60)
ret_90 = compute_milestone_retention(filtered_df, 90)
evidence_cases = build_evidence_cases(filtered_df)
ml_day30_summary = run_early_exit_models(filtered_df, "Day-30 Snapshot (Adds Day-30 Check-in & Goal Clarity)", seed=int(seed_val))


# Initialize default action tracker entries once per dataset if empty
if not st.session_state["action_tracker"]:
    st.session_state["action_tracker"] = [
        {
            "Action_ID": f"ACT-{i+1:02d}",
            "Evidence_ID": c["id"],
            "Identified_Issue": c["title"],
            "Supporting_Evidence": f"Affected: {c['affected_n']}/{c['cohort_n']} ({c['affected_pct']}%)",
            "Recommended_Intervention": c["recommended_action"],
            "Priority": c["priority"],
            "Responsible_Owner": c["owner"],
            "Suggested_Deadline": (ref_date_input + timedelta(days=30 + i * 7)).isoformat(),
            "Action_Status": "Proposed",
            "Expected_Outcome": c["expected_outcome"],
            "Post_Intervention_Measurement": c["post_measure"],
        }
        for i, c in enumerate(evidence_cases)
    ]


# ==============================================================================
# 11 APPLICATION TABS
# ==============================================================================

tab_names = [
    "Executive Dashboard",
    "Employee Onboarding Scorecard",
    "Retention Analytics",
    "Early-Exit Risk Predictor",
    "Root Cause Analysis",
    "SLA Compliance",
    "Manager Check-In Guide",
    "Evidence Verification Chain",
    "AI Verification & Responsible AI",
    "HR Action Tracker",
    "Capstone Research Report",
]
tabs = st.tabs(tab_names)


# ------------------------------------------------------------------------------
# TAB 1: EXECUTIVE DASHBOARD
# ------------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Executive Onboarding & Retention Overview")
    st.caption(
        f"Displaying {len(filtered_df)} filtered records ({'Synthetic Mode' if is_synthetic else 'Uploaded CSV'}). "
        "Note: 90-day retention excludes recent hires whose observation window has not reached 90 days."
    )

    total_hires = len(filtered_df)
    avg_completion = float(filtered_df["Activity_Completion_Pct"].mean())
    ret_90_val = f"{ret_90['rate']:.1f}%" if pd.notna(ret_90["rate"]) else "Insufficient Maturity"
    ret_90_delta = f"Mature cohort n={ret_90['eligible']} (censored: {ret_90['censored']})"

    if ml_day30_summary.get("ok"):
        hr_pct = float((ml_day30_summary["scored_df"]["Risk_Category"] == "High Risk").mean() * 100.0)
        hr_display = f"{hr_pct:.1f}%"
        hr_help = f"Based on Day-30 Snapshot ({ml_day30_summary['best_model']})"
    else:
        hr_display = "N/A"
        hr_help = "Insufficient outcome variation for risk model"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total New Hires", f"{total_hires}", delta=f"Active: {int((filtered_df['Early_Exit_Flag'] == 0).sum())}")
    k2.metric("Onboarding Completion Rate", f"{avg_completion:.1f}%", delta=f"Avg Score: {filtered_df['Overall_Onboarding_Score'].mean():.1f}/100")
    k3.metric("90-Day Retention Rate", ret_90_val, delta=ret_90_delta)
    k4.metric("High-Risk Employee %", hr_display, delta=hr_help)

    c1, c2 = st.columns(2)
    with c1:
        dept_perf = (
            filtered_df.groupby("Department", as_index=False)
            .agg(
                Hires=("Hire_ID", "count"),
                Activity_Completion=("Activity_Completion_Pct", "mean"),
                Experience_Pct=("Experience_Score_Pct", "mean"),
            )
        )
        dept_perf = dept_perf.loc[dept_perf["Hires"] >= int(min_group_size)] if (dept_perf["Hires"] >= int(min_group_size)).any() else dept_perf
        fig_dept = px.bar(
            dept_perf.melt(id_vars=["Department", "Hires"], value_vars=["Activity_Completion", "Experience_Pct"], var_name="Metric", value_name="Score (%)"),
            x="Department",
            y="Score (%)",
            color="Metric",
            barmode="group",
            title="Onboarding Completion vs. Employee Experience by Department",
            color_discrete_sequence=["#0f4c81", "#0d9488"],
        )
        fig_dept.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_dept, use_container_width=True)

    with c2:
        exit_dist = filtered_df.groupby("Department", as_index=False).agg(
            Total=("Hire_ID", "count"),
            Early_Exits=("Early_Exit_Flag", "sum"),
        )
        exit_dist["Early_Exit_Rate"] = (exit_dist["Early_Exits"] / exit_dist["Total"]) * 100.0
        fig_exit = px.bar(
            exit_dist,
            x="Department",
            y="Early_Exit_Rate",
            text=exit_dist["Early_Exits"].astype(int).astype(str) + " exits",
            title="Observed Early-Exit Rate by Department (%)",
            color_discrete_sequence=["#dc2626"],
        )
        fig_exit.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_exit, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        km_df = compute_kaplan_meier_curve(filtered_df, 90)
        fig_ret = px.line(
            km_df,
            x="Day",
            y="Survival_Pct",
            title="90-Day Kaplan-Meier Retention Curve (Right-Censored)",
            labels={"Day": "Tenure Day", "Survival_Pct": "Retention Probability (%)"},
            color_discrete_sequence=["#0f4c81"],
        )
        fig_ret.update_yaxes(range=[50, 102])
        fig_ret.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_ret, use_container_width=True)

    with c4:
        fig_fb = px.histogram(
            filtered_df,
            x="Employee_Satisfaction_Score",
            nbins=16,
            color="Current_Employment_Status",
            title="Employee Satisfaction Score Distribution (1.0 - 5.0)",
            color_discrete_map={"Active": "#16a34a", "Exited": "#dc2626"},
        )
        fig_fb.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_fb, use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        if ml_day30_summary.get("ok"):
            risk_counts = ml_day30_summary["scored_df"]["Risk_Category"].value_counts().reset_index()
            risk_counts.columns = ["Risk_Category", "Employees"]
            fig_risk = px.pie(
                risk_counts,
                names="Risk_Category",
                values="Employees",
                hole=0.48,
                title="Early-Exit Risk Category Distribution (Day-30 Model)",
                color="Risk_Category",
                color_discrete_map={"Low Risk": "#16a34a", "Medium Risk": "#d97706", "High Risk": "#dc2626"},
            )
            fig_risk.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_risk, use_container_width=True)
        else:
            st.info("Risk category chart requires >=30 rows and >=6 events per class.")

    with c6:
        if ml_day30_summary.get("ok"):
            fig_imp = px.bar(
                ml_day30_summary["importance_df"].head(8).iloc[::-1],
                x="Importance",
                y="Feature",
                orientation="h",
                title=f"Top Predictive Drivers ({ml_day30_summary['best_model']} - Day-30)",
                color_discrete_sequence=["#0f4c81"],
            )
            fig_imp.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Feature importance requires sufficient training records.")

    # SLA & Root Cause Snapshot
    sla_summary_df = pd.DataFrame(
        [
            {"Milestone": "Pre-Boarding", "Completion %": filtered_df["Pre_Boarding_Done"].mean() * 100},
            {"Milestone": "Day-1 IT", "Completion %": filtered_df["IT_Setup_Day1"].mean() * 100},
            {"Milestone": "Buddy Assigned", "Completion %": filtered_df["Buddy_Assigned"].mean() * 100},
            {"Milestone": "Day-15 Check-In", "Completion %": filtered_df["Day15_Checkin_Completed"].mean() * 100},
            {"Milestone": "Day-30 Check-In", "Completion %": filtered_df["Day30_Checkin_Completed"].mean() * 100},
            {"Milestone": "Day-60 Check-In", "Completion %": filtered_df["Day60_Checkin_Completed"].mean() * 100},
            {"Milestone": "Day-90 Check-In", "Completion %": filtered_df["Day90_Checkin_Completed"].mean() * 100},
        ]
    )
    fig_sla_exec = px.bar(
        sla_summary_df,
        x="Milestone",
        y="Completion %",
        title="Onboarding Milestone Completion Across Cohort (%)",
        color_discrete_sequence=["#0d9488"],
    )
    fig_sla_exec.update_yaxes(range=[0, 105])
    fig_sla_exec.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig_sla_exec, use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 2: EMPLOYEE ONBOARDING SCORECARD
# ------------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Onboarding Completion Scorecard (8 Dimensions)")
    st.markdown(
        """
        <div class="hr-callout-info">
            <strong>Activity Completion vs. Employee Experience:</strong> Completing checklist steps (e.g., logging a Day-30 meeting)
            does <strong>not</strong> guarantee a positive employee experience. Both metrics are tracked separately below.
        </div>
        """,
        unsafe_allow_html=True,
    )

    dim_df = pd.DataFrame(
        [
            {"Dimension": "1. Pre-Boarding Completion", "Weight": w_pre, "Score (%)": round(filtered_df["Pre_Boarding_Done"].mean() * 100, 1), "Completed": int(filtered_df["Pre_Boarding_Done"].sum()), "Pending": int((filtered_df["Pre_Boarding_Done"] == 0).sum())},
            {"Dimension": "2. Day-1 IT Readiness", "Weight": w_it, "Score (%)": round(filtered_df["IT_Setup_Day1"].mean() * 100, 1), "Completed": int(filtered_df["IT_Setup_Day1"].sum()), "Pending": int((filtered_df["IT_Setup_Day1"] == 0).sum())},
            {"Dimension": "3. Buddy Assignment", "Weight": w_buddy, "Score (%)": round(filtered_df["Buddy_Assigned"].mean() * 100, 1), "Completed": int(filtered_df["Buddy_Assigned"].sum()), "Pending": int((filtered_df["Buddy_Assigned"] == 0).sum())},
            {"Dimension": "4. Day-15 Manager Check-In", "Weight": w_d15, "Score (%)": round(filtered_df["Day15_Checkin_Completed"].mean() * 100, 1), "Completed": int(filtered_df["Day15_Checkin_Completed"].sum()), "Pending": int((filtered_df["Day15_Checkin_Completed"] == 0).sum())},
            {"Dimension": "5. Day-30 Manager Check-In", "Weight": w_d30, "Score (%)": round(filtered_df["Day30_Checkin_Completed"].mean() * 100, 1), "Completed": int(filtered_df["Day30_Checkin_Completed"].sum()), "Pending": int((filtered_df["Day30_Checkin_Completed"] == 0).sum())},
            {"Dimension": "6. Day-60 Manager Check-In", "Weight": w_d60, "Score (%)": round(filtered_df["Day60_Checkin_Completed"].mean() * 100, 1), "Completed": int(filtered_df["Day60_Checkin_Completed"].sum()), "Pending": int((filtered_df["Day60_Checkin_Completed"] == 0).sum())},
            {"Dimension": "7. Day-90 Manager Check-In", "Weight": w_d90, "Score (%)": round(filtered_df["Day90_Checkin_Completed"].mean() * 100, 1), "Completed": int(filtered_df["Day90_Checkin_Completed"].sum()), "Pending": int((filtered_df["Day90_Checkin_Completed"] == 0).sum())},
            {"Dimension": "8. Employee Feedback & Goal Clarity", "Weight": w_fb, "Score (%)": round(((filtered_df["Goal_Clarity_Score"].mean() + filtered_df["Employee_Satisfaction_Score"].mean()) / 2.0) * 20.0, 1), "Completed": int(((filtered_df["Goal_Clarity_Score"] >= 3.5) & (filtered_df["Employee_Satisfaction_Score"] >= 3.5)).sum()), "Pending": int(((filtered_df["Goal_Clarity_Score"] < 3.5) | (filtered_df["Employee_Satisfaction_Score"] < 3.5)).sum())},
        ]
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Weighted Overall Onboarding Score", f"{filtered_df['Overall_Onboarding_Score'].mean():.1f} / 100")
    m2.metric("Activity Completion Rate (Checklist)", f"{filtered_df['Activity_Completion_Pct'].mean():.1f}%")
    m3.metric("Employee Experience Score", f"{filtered_df['Experience_Score_5'].mean():.2f} / 5.0 ({filtered_df['Experience_Score_Pct'].mean():.1f}%)")

    st.dataframe(dim_df, use_container_width=True, hide_index=True)

    fig_act_exp = px.scatter(
        filtered_df,
        x="Activity_Completion_Pct",
        y="Experience_Score_5",
        color="Onboarding_Status",
        hover_data=["Hire_ID", "Department", "Current_Employment_Status"],
        title="Activity Completion (%) vs. Employee Experience Score (1-5)",
        color_discrete_map={"On Track": "#16a34a", "Partial Gaps": "#d97706", "Critical Attention": "#dc2626"},
    )
    fig_act_exp.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig_act_exp, use_container_width=True)

    st.markdown("**Department-Wise Scorecard Breakdown**")
    dept_sc = (
        filtered_df.groupby("Department", as_index=False)
        .agg(
            Employees=("Hire_ID", "count"),
            Overall_Score=("Overall_Onboarding_Score", "mean"),
            Activity_Pct=("Activity_Completion_Pct", "mean"),
            Experience_5=("Experience_Score_5", "mean"),
            Completed_Tasks=("Completed_Activities", "sum"),
            Pending_Tasks=("Pending_Activities", "sum"),
        )
        .round(2)
    )
    st.dataframe(dept_sc, use_container_width=True, hide_index=True)

    st.markdown("**Employee-Level Onboarding Status**")
    emp_sc_cols = [
        "Hire_ID",
        "Department",
        "Job_Level",
        "Hire_Date",
        "Completed_Activities",
        "Pending_Activities",
        "Activity_Completion_Pct",
        "Experience_Score_5",
        "Overall_Onboarding_Score",
        "Onboarding_Status",
    ]
    st.dataframe(filtered_df[emp_sc_cols].round(2), use_container_width=True, hide_index=True)
    st.download_button(
        "Export Onboarding Scorecard CSV",
        data=filtered_df[emp_sc_cols].to_csv(index=False).encode("utf-8"),
        file_name="hr11_onboarding_scorecard.csv",
        mime="text/csv",
    )


# ------------------------------------------------------------------------------
# TAB 3: RETENTION ANALYTICS
# ------------------------------------------------------------------------------
with tabs[2]:
    st.subheader("30-60-90 Day Retention & Survival Analytics")
    st.markdown(
        """
        <div class="hr-callout-info">
            <strong>Censoring Methodology:</strong> Employees who are still active but have not yet reached 30, 60, or 90 days
            from their Hire Date to the Reference Date are <strong>right-censored</strong> and excluded from that milestone's retention denominator.
        </div>
        """,
        unsafe_allow_html=True,
    )

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("30-Day Retention", f"{ret_30['rate']:.1f}%" if pd.notna(ret_30["rate"]) else "N/A", delta=f"Eligible n={ret_30['eligible']} | Censored={ret_30['censored']}")
    r2.metric("60-Day Retention", f"{ret_60['rate']:.1f}%" if pd.notna(ret_60["rate"]) else "N/A", delta=f"Eligible n={ret_60['eligible']} | Censored={ret_60['censored']}")
    r3.metric("90-Day Retention", f"{ret_90['rate']:.1f}%" if pd.notna(ret_90["rate"]) else "N/A", delta=f"Eligible n={ret_90['eligible']} | Censored={ret_90['censored']}")
    early_exit_pct = float(filtered_df["Early_Exit_Flag"].mean() * 100.0)
    r4.metric("Overall Early-Exit Rate", f"{early_exit_pct:.1f}%", delta=f"Exits={int(filtered_df['Early_Exit_Flag'].sum())} of {len(filtered_df)}")

    km_all = compute_kaplan_meier_curve(filtered_df, 90)
    fig_km = go.Figure()
    fig_km.add_trace(go.Scatter(x=km_all["Day"], y=km_all["Survival_Pct"], mode="lines", name="All Selected Hires", line=dict(color="#0f4c81", width=3, shape="hv")))
    for dept in sorted(filtered_df["Department"].unique()):
        sub_d = filtered_df.loc[filtered_df["Department"] == dept]
        if len(sub_d) >= int(min_group_size):
            km_d = compute_kaplan_meier_curve(sub_d, 90)
            fig_km.add_trace(go.Scatter(x=km_d["Day"], y=km_d["Survival_Pct"], mode="lines", name=dept, line=dict(width=1.6, shape="hv")))
    fig_km.update_layout(
        title="Kaplan-Meier 90-Day Employee Survival Curve (with Department Comparison)",
        xaxis_title="Days Since Joining",
        yaxis_title="Estimated Survival Probability (%)",
        yaxis_range=[50, 102],
        height=390,
    )
    st.plotly_chart(fig_km, use_container_width=True)

    rc1, rc2 = st.columns(2)
    with rc1:
        cohort_rows = []
        for cohort, grp in filtered_df.groupby("Hire_Cohort"):
            c90 = compute_milestone_retention(grp, 90)
            cohort_rows.append(
                {
                    "Cohort": cohort,
                    "Cohort_Size": len(grp),
                    "Mature_90d_n": c90["eligible"],
                    "Censored_n": c90["censored"],
                    "Early_Exits": int(grp["Early_Exit_Flag"].sum()),
                    "Retention_90d_Pct": round(c90["rate"], 1) if pd.notna(c90["rate"]) else None,
                }
            )
        cohort_df = pd.DataFrame(cohort_rows).sort_values("Cohort")
        st.markdown("**Monthly Hiring Cohort Comparison & Maturity**")
        st.dataframe(cohort_df, use_container_width=True, hide_index=True)

    with rc2:
        exits_only = filtered_df.loc[filtered_df["Early_Exit_Flag"] == 1].copy()
        if not exits_only.empty:
            exits_only["Exit_Reason_Clean"] = exits_only["Exit_Reason"].replace("", "Unspecified").fillna("Unspecified")
            er_df = exits_only["Exit_Reason_Clean"].value_counts().reset_index()
            er_df.columns = ["Exit_Reason", "Count"]
            fig_er = px.bar(
                er_df.iloc[::-1],
                x="Count",
                y="Exit_Reason",
                orientation="h",
                title="Reported Early-Exit Reasons",
                color_discrete_sequence=["#b91c1c"],
            )
            fig_er.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_er, use_container_width=True)
        else:
            st.info("No early exits observed in the filtered cohort.")


# ------------------------------------------------------------------------------
# TAB 4: EARLY-EXIT RISK PREDICTOR
# ------------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Leakage-Free Early-Exit Risk Prediction Engine")
    st.markdown(
        """
        <div class="hr-callout-warn">
            <strong>Model Governance &amp; Responsible AI Safeguards:</strong>
            Exit_Date, Exit_Reason, Early_Exit_Flag, Current_Employment_Status, and post-cutoff features are strictly excluded.
            Synthetic-data performance demonstrates analytical pipeline feasibility and must <strong>never</strong> be presented as real-world predictive validity.
            Risk predictions must never trigger automated termination or disciplinary action.
        </div>
        """,
        unsafe_allow_html=True,
    )

    snapshot_choice = st.selectbox("Select Prediction Snapshot (Prevents Future Information Leakage)", options=list(SNAPSHOT_FEATURES.keys()), index=1)
    ml_res = run_early_exit_models(filtered_df, snapshot_choice, seed=int(seed_val))

    if not ml_res.get("ok"):
        st.warning(ml_res["reason"])
    else:
        st.caption(
            f"Eligible Cohort: n={ml_res['n_samples']} | Early Exits={ml_res['n_pos']} ({ml_res['imbalance_pct']}%) | Retained={ml_res['n_neg']}. "
            f"Class imbalance handled via class_weight='balanced' and stratified splitting."
        )
        st.markdown("**Model Comparison (Selected via F1-Score, Recall & ROC-AUC — Not Accuracy Alone)**")
        st.dataframe(ml_res["metrics_df"], use_container_width=True, hide_index=True)
        if (ml_res["metrics_df"]["F1_Score"].fillna(0) >= 0.98).any() or (ml_res["metrics_df"]["ROC_AUC"].fillna(0) >= 0.98).any():
            st.warning(
                "Leakage / Perfect-Separation Audit Alert: Near-perfect classification metrics (>= 0.98) detected. "
                "Verify whether missed check-in flags (e.g., Day15_Checkin_Completed=0 or Day30_Checkin_Completed=0) reflect "
                "retrospective post-exit non-logging rather than genuinely prospective Day-15/Day-30 predictors."
            )
        st.success(f"Recommended Model for {snapshot_choice.split('(')[0].strip()}: **{ml_res['best_model']}**")

        mc1, mc2 = st.columns(2)
        with mc1:
            cm = ml_res["confusion_matrices"][ml_res["best_model"]]
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Predicted Retained (0)", "Predicted Early Exit (1)"],
                y=["Actual Retained (0)", "Actual Early Exit (1)"],
                title=f"Confusion Matrix ({ml_res['best_model']})",
                color_continuous_scale="Blues",
            )
            fig_cm.update_layout(height=340)
            st.plotly_chart(fig_cm, use_container_width=True)

        with mc2:
            fig_fi = px.bar(
                ml_res["importance_df"].iloc[::-1],
                x="Importance",
                y="Feature",
                orientation="h",
                title=f"Feature Importance / Coefficient Magnitude ({ml_res['best_model']})",
                color_discrete_sequence=["#0f4c81"],
            )
            fig_fi.update_layout(height=340)
            st.plotly_chart(fig_fi, use_container_width=True)

        st.markdown("**Individual Risk Scores & Contributing Factors (Supportive HR Check-In Prioritization Only)**")
        st.dataframe(ml_res["scored_df"], use_container_width=True, hide_index=True)
        st.download_button(
            "Export Risk Prediction Results CSV",
            data=ml_res["scored_df"].to_csv(index=False).encode("utf-8"),
            file_name="hr11_early_exit_risk_predictions.csv",
            mime="text/csv",
        )


# ------------------------------------------------------------------------------
# TAB 5: ROOT CAUSE ANALYSIS
# ------------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Root Cause Analysis Engine")
    st.markdown(
        """
        <div class="hr-callout-warn">
            <strong>Correlation Is Not Causation:</strong> Observed statistical associations highlight friction patterns for human HR investigation;
            they do not prove single-factor causation.
        </div>
        """,
        unsafe_allow_html=True,
    )

    num_corr_cols = [
        "Pre_Boarding_Done",
        "IT_Setup_Day1",
        "Buddy_Assigned",
        "Goal_Clarity_Score",
        "Day15_Checkin_Completed",
        "Day30_Checkin_Score",
        "Manager_Engagement_Score",
        "Training_Completion_Percentage",
        "Employee_Satisfaction_Score",
        "Early_Exit_Flag",
    ]
    corr_mat = filtered_df[num_corr_cols].corr().round(2)
    fig_corr = px.imshow(
        corr_mat,
        text_auto=True,
        title="Onboarding Indicators & Early-Exit Correlation Matrix",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
    )
    fig_corr.update_layout(height=440)
    st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown("**Structured Root-Cause Pattern Investigation**")
    for case in evidence_cases:
        with st.expander(f"{case['id']}: {case['title']} (Affected: {case['affected_n']} / {case['cohort_n']} | {case['affected_pct']}%)", expanded=False):
            st.markdown(f"**1. Observed Pattern:** {case['ai_observation']}")
            stat = case["stat"]
            if stat.get("valid"):
                if "diff" in stat:
                    st.markdown(
                        f"**2. Supporting Data:** {case['group_a_label']} mean = `{stat['mean1']:.2f}` (n={stat['n1']}) vs. "
                        f"{case['group_b_label']} mean = `{stat['mean2']:.2f}` (n={stat['n2']}), diff = `{stat['diff']:+.2f}` "
                        f"(95% CI: [{stat['ci_low']:.2f}, {stat['ci_high']:.2f}], p={stat['p_value']:.4f})."
                    )
                elif "diff_pp" in stat:
                    st.markdown(
                        f"**2. Supporting Data:** {case['group_a_label']} rate = `{stat['rate1']:.1f}%` (n={stat['n1']}) vs. "
                        f"{case['group_b_label']} rate = `{stat['rate2']:.1f}%` (n={stat['n2']}), diff = `{stat['diff_pp']:+.1f} pp` "
                        f"(p={stat['p_value']:.4f})."
                    )
                elif "r" in stat:
                    st.markdown(f"**2. Supporting Data:** Pearson r = `{stat['r']:.3f}` (n={stat['n']}, p={stat['p_value']:.4f}).")
            else:
                st.markdown(f"**2. Supporting Data:** {stat.get('reason')}")
            st.markdown(f"**3. Affected Employees:** `{case['affected_n']}`")
            st.markdown(f"**4. Percentage of Relevant Cohort:** `{case['affected_pct']}%`")
            st.markdown(f"**5. Possible HR Explanation:** {case['hr_explanation']}")
            st.markdown("**6. Alternative Explanations:**")
            for alt in case["alternatives"]:
                st.markdown(f"- {alt}")
            st.markdown(f"**7. Additional Information Needed to Confirm:** {case['additional_info']}")


# ------------------------------------------------------------------------------
# TAB 6: SLA COMPLIANCE
# ------------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Onboarding SLA Compliance Dashboard")
    sc1, sc2, sc3, sc4 = st.columns(4)
    t_pre = sc1.number_input("Pre-Boarding SLA (%)", 50, 100, 90)
    t_it = sc2.number_input("Day-1 IT SLA (%)", 50, 100, 95)
    t_bud = sc3.number_input("Day-1 Buddy SLA (%)", 50, 100, 90)
    t_d15 = sc4.number_input("Day-15 Check-In SLA (%)", 50, 100, 88)
    sc5, sc6, sc7 = st.columns(3)
    t_d30 = sc5.number_input("Day-30 Feedback SLA (%)", 50, 100, 85)
    t_d60 = sc6.number_input("Day-60 Review SLA (%)", 50, 100, 80)
    t_d90 = sc7.number_input("Day-90 Evaluation SLA (%)", 50, 100, 80)

    sla_specs = [
        ("Pre-Boarding Before Joining", "Pre_Boarding_Done", t_pre, 0),
        ("IT Setup by Day-1", "IT_Setup_Day1", t_it, 1),
        ("Buddy Assignment by Day-1", "Buddy_Assigned", t_bud, 1),
        ("First Manager Check-In by Day-15", "Day15_Checkin_Completed", t_d15, 15),
        ("Day-30 Feedback Completion", "Day30_Checkin_Completed", t_d30, 30),
        ("Day-60 Progress Review", "Day60_Checkin_Completed", t_d60, 60),
        ("Day-90 Onboarding Evaluation", "Day90_Checkin_Completed", t_d90, 90),
    ]

    sla_rows = []
    for label, col, target, min_days in sla_specs:
        elig = filtered_df.loc[filtered_df["Tenure_Window_Days"] >= min_days]
        elig_n = len(elig)
        actual_pct = float(elig[col].mean() * 100.0) if elig_n > 0 else 0.0
        pending_n = int((elig[col] == 0).sum()) if elig_n > 0 else 0
        gap = actual_pct - target
        sla_rows.append(
            {
                "SLA_Milestone": label,
                "Eligible_Hires": elig_n,
                "SLA_Target_Pct": target,
                "Actual_Completion_Pct": round(actual_pct, 1),
                "Variance_Pct": round(gap, 1),
                "Pending_Count": pending_n,
                "Compliance_Status": "Compliant" if gap >= 0 else ("Critical Breach" if gap <= -10 else "Watch"),
            }
        )
    sla_df = pd.DataFrame(sla_rows)
    st.dataframe(sla_df, use_container_width=True, hide_index=True)

    fig_sla = go.Figure()
    fig_sla.add_trace(go.Bar(x=sla_df["SLA_Milestone"], y=sla_df["Actual_Completion_Pct"], name="Actual (%)", marker_color="#0f4c81"))
    fig_sla.add_trace(go.Scatter(x=sla_df["SLA_Milestone"], y=sla_df["SLA_Target_Pct"], name="Target (%)", mode="lines+markers", line=dict(color="#dc2626", width=2, dash="dash")))
    fig_sla.update_layout(title="Onboarding SLA Compliance vs. Target", yaxis_range=[0, 105], height=360)
    st.plotly_chart(fig_sla, use_container_width=True)

    breaches = filtered_df.loc[(filtered_df["IT_Setup_Day1"] == 0) | (filtered_df["Pre_Boarding_Done"] == 0) | (filtered_df["Buddy_Assigned"] == 0), ["Hire_ID", "Department", "Hire_Date", "Pre_Boarding_Done", "IT_Setup_Day1", "Buddy_Assigned", "Day15_Checkin_Completed"]]
    st.markdown(f"**Critical Day-1 / Pre-Boarding SLA Breaches ({len(breaches)} Employees)**")
    st.dataframe(breaches, use_container_width=True, hide_index=True)
    st.download_button(
        "Export SLA Compliance Report CSV",
        data=sla_df.to_csv(index=False).encode("utf-8"),
        file_name="hr11_sla_compliance.csv",
        mime="text/csv",
    )


# ------------------------------------------------------------------------------
# TAB 7: MANAGER CHECK-IN GUIDE
# ------------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Automated Manager Check-In Prompt Generator")
    col_g1, col_g2 = st.columns([1, 2])

    with col_g1:
        selected_emp_id = st.selectbox("Select Employee (Hire_ID)", options=filtered_df["Hire_ID"].tolist())
        emp_row = filtered_df.loc[filtered_df["Hire_ID"] == selected_emp_id].iloc[0]
        st.markdown(
            f"""
            **Employee Snapshot**
            - Department: `{emp_row['Department']}`
            - Job Level: `{emp_row['Job_Level']}`
            - Tenure Window: `{int(emp_row['Tenure_Window_Days'])} days`
            - Pre-Boarding: `{'Done' if emp_row['Pre_Boarding_Done'] == 1 else 'Pending'}`
            - Day-1 IT Setup: `{'Ready' if emp_row['IT_Setup_Day1'] == 1 else 'Delayed'}`
            - Buddy Assigned: `{'Yes' if emp_row['Buddy_Assigned'] == 1 else 'No'}`
            - Goal Clarity: `{emp_row['Goal_Clarity_Score']:.2f} / 5.0`
            - Day-30 Score: `{emp_row['Day30_Checkin_Score']:.2f} / 5.0`
            """
        )

    with col_g2:
        stage = st.radio(
            "Select Check-In Milestone",
            options=[
                "Day-15: Initial Experience",
                "Day-30: Integration and Feedback",
                "Day-60: Performance and Development",
                "Day-90: Retention and Long-Term Integration",
            ],
            horizontal=True,
        )

        standard_prompts = {
            "Day-15: Initial Experience": [
                "Is the employee comfortable with the team?",
                "Are IT tools and access working?",
                "Does the employee understand their responsibilities?",
                "Has the buddy provided adequate support?",
                "Are there any immediate challenges?",
            ],
            "Day-30: Integration and Feedback": [
                "Is the employee clear about performance expectations?",
                "Is the onboarding training sufficient?",
                "Has the employee received constructive feedback?",
                "Are any process or IT issues unresolved?",
                "What improvements would make the experience better?",
            ],
            "Day-60: Performance and Development": [
                "Is the employee progressing towards expected goals?",
                "Are there skill or training gaps?",
                "Is manager support sufficient?",
                "What challenges remain?",
            ],
            "Day-90: Retention and Long-Term Integration": [
                "Does the employee feel integrated into the organisation?",
                "Are role expectations being met?",
                "Is there a clear development plan?",
                "What improvements should HR consider?",
            ],
        }

        st.markdown(f"**Standard Guide — {stage}**")
        for idx_q, q in enumerate(standard_prompts[stage], start=1):
            st.markdown(f"{idx_q}. {q}")

        st.markdown("**Tailored Follow-Up Prompts Based on Employee's Observed Onboarding Gaps**")
        tailored = []
        if emp_row["IT_Setup_Day1"] == 0:
            tailored.append("IT Readiness Gap: Confirm whether all delayed Day-1 hardware, VPN, and system access tickets are now 100% resolved.")
        if emp_row["Pre_Boarding_Done"] == 0:
            tailored.append("Pre-Boarding Gap: Verify whether any statutory documentation, payroll, or compliance modules remain pending.")
        if emp_row["Buddy_Assigned"] == 0:
            tailored.append("Buddy Gap: Assign a peer buddy this week and schedule an introductory coffee/virtual sync.")
        if pd.notna(emp_row["Goal_Clarity_Score"]) and emp_row["Goal_Clarity_Score"] < 3.5:
            tailored.append("Goal Clarity Gap (<3.5): Co-create concrete 30-60-90 day deliverables and clarify success metrics.")
        if pd.notna(emp_row["Training_Completion_Percentage"]) and emp_row["Training_Completion_Percentage"] < 75:
            tailored.append("Training Gap (<75%): Block protected calendar hours this week to complete mandatory domain/compliance modules.")
        if pd.notna(emp_row["Day30_Checkin_Score"]) and emp_row["Day30_Checkin_Score"] < 3.3:
            tailored.append("Early Experience Friction (<3.3): Conduct a supportive listening check-in to surface blockers before Day-60.")

        if tailored:
            for tq in tailored:
                st.warning(tq)
        else:
            st.success("No critical onboarding gaps flagged for this hire. Focus on stretch learning and career integration.")


# ------------------------------------------------------------------------------
# TAB 8: EVIDENCE VERIFICATION & DECISION INTELLIGENCE CHAIN
# ------------------------------------------------------------------------------
with tabs[7]:
    st.subheader("6-Step Evidence Verification & Decision Intelligence Chain")
    st.caption("No finding is marked Verified automatically. Human manager verification is mandatory with timestamped audit logging.")

    selected_case_id = st.selectbox(
        "Select Analytical Observation to Verify",
        options=[f"{c['id']} — {c['title']}" for c in evidence_cases],
    )
    case_obj = next(c for c in evidence_cases if f"{c['id']} — {c['title']}" == selected_case_id)
    cid = case_obj["id"]

    if cid not in st.session_state["verification_state"]:
        st.session_state["verification_state"][cid] = {
            "status": "Pending Verification",
            "comment": "",
            "evidence_ref": "",
            "reviewer": "HR Manager",
            "updated_at": None,
        }

    vstate = st.session_state["verification_state"][cid]

    st.markdown("#### Step 1: AI-Generated Observation (Rule-Based Pattern Detection)")
    st.info(case_obj["ai_observation"])

    st.markdown("#### Step 2: Data Evidence")
    e1, e2, e3 = st.columns(3)
    e1.metric("Employees Analysed", f"{case_obj['cohort_n']}")
    e2.metric("Affected Employees", f"{case_obj['affected_n']}")
    e3.metric("Affected Cohort %", f"{case_obj['affected_pct']}%")
    st.caption(f"Relevant Dataset Columns: {', '.join(case_obj['columns_used'])}")

    st.markdown("#### Step 3: Statistical Verification")
    st.caption(f"Test Applied: {case_obj['test_type']}")
    stat = case_obj["stat"]
    if stat.get("valid"):
        if "diff" in stat:
            st.write(
                f"- Group A ({case_obj['group_a_label']}, n={stat['n1']}): Mean = **{stat['mean1']:.3f}** | "
                f"Group B ({case_obj['group_b_label']}, n={stat['n2']}): Mean = **{stat['mean2']:.3f}**\n"
                f"- Difference = **{stat['diff']:+.3f}** (95% CI: [{stat['ci_low']:.3f}, {stat['ci_high']:.3f}])\n"
                f"- Effect Size (Cohen's d) = **{stat['cohens_d']:.3f}** | p-value = **{stat['p_value']:.4f}**"
            )
            st.caption("Practical vs. Statistical Significance: A small p-value in a large sample may represent a modest practical shift; interpret alongside Cohen's d and HR impact.")
        elif "diff_pp" in stat:
            st.write(
                f"- {case_obj['group_a_label']} (n={stat['n1']}): **{stat['rate1']:.1f}%** | "
                f"{case_obj['group_b_label']} (n={stat['n2']}): **{stat['rate2']:.1f}%**\n"
                f"- Difference = **{stat['diff_pp']:+.1f} pp** (95% CI: [{stat['ci_low']:.1f}, {stat['ci_high']:.1f}] pp) | p-value = **{stat['p_value']:.4f}**"
            )
        elif "r" in stat:
            st.write(f"- Pearson r = **{stat['r']:.3f}** (n={stat['n']}) | p-value = **{stat['p_value']:.4f}**")
    else:
        st.warning(f"Statistical test skipped because assumptions were not met: {stat.get('reason')}")

    st.markdown("#### Step 4: Alternative Explanations & Confounders")
    for alt in case_obj["alternatives"]:
        st.markdown(f"- {alt}")
    st.caption(f"Additional Information Needed: {case_obj['additional_info']}")

    st.markdown("#### Step 5: Human Manager Verification")
    with st.form(f"verify_form_{cid}"):
        vf_status = st.selectbox(
            "Verification Decision",
            options=["Pending Verification", "Verified", "Rejected", "Requires Further Investigation"],
            index=["Pending Verification", "Verified", "Rejected", "Requires Further Investigation"].index(vstate["status"]),
        )
        vf_reviewer = st.text_input("Reviewer Role / Initials (No employee PII)", value=vstate["reviewer"])
        vf_ref = st.text_input("Supporting Evidence Reference (e.g., IT Ticket Log Q1, Exit Audit)", value=vstate["evidence_ref"])
        vf_comment = st.text_area("Manager Verification Comments", value=vstate["comment"])
        submitted = st.form_submit_button("Save Verification Decision & Log Audit Trail")
        if submitted:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state["verification_state"][cid] = {
                "status": vf_status,
                "comment": vf_comment,
                "evidence_ref": vf_ref,
                "reviewer": vf_reviewer,
                "updated_at": ts,
            }
            st.session_state["audit_trail"].append(
                {
                    "Timestamp": ts,
                    "Finding_ID": cid,
                    "Decision": vf_status,
                    "Reviewer": vf_reviewer,
                    "Evidence_Ref": vf_ref,
                    "Notes": vf_comment,
                }
            )
            st.success(f"Verification status saved as '{vf_status}' at {ts}.")
            vstate = st.session_state["verification_state"][cid]

    st.markdown("#### Step 6: Final HR Conclusion")
    conclusion_map = {
        "Verified": "Verified Finding",
        "Pending Verification": "Preliminary Finding (Awaiting Human Review)",
        "Requires Further Investigation": "Inconclusive Finding (Requires Additional Data)",
        "Rejected": "Rejected Finding",
    }
    final_class = conclusion_map[vstate["status"]]
    if vstate["status"] == "Verified":
        st.success(f"Classification: **{final_class}** — Eligible for formal HR intervention rollout.")
    elif vstate["status"] == "Rejected":
        st.error(f"Classification: **{final_class}** — Do not deploy corrective actions based on this hypothesis.")
    else:
        st.warning(f"Classification: **{final_class}** — Human verification required before final reporting.")

    if st.session_state["audit_trail"]:
        st.markdown("**Verification Audit Trail**")
        audit_df = pd.DataFrame(st.session_state["audit_trail"])
        st.dataframe(audit_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Export Verification Findings & Audit CSV",
            data=audit_df.to_csv(index=False).encode("utf-8"),
            file_name="hr11_verified_findings_audit.csv",
            mime="text/csv",
        )


# ------------------------------------------------------------------------------
# TAB 9: AI VERIFICATION & RESPONSIBLE AI
# ------------------------------------------------------------------------------
with tabs[8]:
    st.subheader("AI Verification & Responsible AI Governance")
    st.markdown(
        """
        <div class="hr-callout-danger">
            <strong>Mandatory Confidentiality Requirement:</strong>
            "Keep 30-day new-hire feedback confidential when reporting systemic IT or process bottlenecks."
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_ai, col_ev, col_hm = st.columns(3)
    with col_ai:
        st.markdown("### 1. AI Says (Transparent Rules)")
        for c in evidence_cases[:4]:
            st.markdown(f"**{c['id']}**: {c['ai_observation']}")
    with col_ev:
        st.markdown("### 2. Data Evidence")
        for c in evidence_cases[:4]:
            st.markdown(f"**{c['id']}**: {c['affected_n']}/{c['cohort_n']} ({c['affected_pct']}%) affected.")
    with col_hm:
        st.markdown("### 3. Human Manager Checklist")
        for c in evidence_cases[:4]:
            cur_st = st.session_state["verification_state"].get(c["id"], {}).get("status", "Pending Verification")
            st.markdown(f"**{c['id']}**: Status = `{cur_st}`")

    st.divider()
    st.markdown(f"### Confidentiality Aggregation Enforcer (Minimum Group Size = {int(min_group_size)})")
    dept_agg = filtered_df.groupby("Department", as_index=False).agg(
        Group_Size=("Hire_ID", "count"),
        Avg_Day30_Feedback=("Day30_Checkin_Score", "mean"),
        Avg_Satisfaction=("Employee_Satisfaction_Score", "mean"),
        Delayed_IT_Count=("IT_Setup_Day1", lambda s: int((s == 0).sum())),
    )
    dept_agg["Avg_Day30_Feedback"] = np.where(
        dept_agg["Group_Size"] >= int(min_group_size),
        dept_agg["Avg_Day30_Feedback"].round(2).astype(str),
        f"SUPPRESSED (n < {int(min_group_size)})",
    )
    dept_agg["Avg_Satisfaction"] = np.where(
        dept_agg["Group_Size"] >= int(min_group_size),
        dept_agg["Avg_Satisfaction"].round(2).astype(str),
        f"SUPPRESSED (n < {int(min_group_size)})",
    )
    st.dataframe(dept_agg, use_container_width=True, hide_index=True)

    st.markdown("### Responsible AI & Employee Confidentiality Governance Checklist")
    chk = st.session_state["resp_ai_checklist"]
    chk["remove_pii"] = st.checkbox("Remove employee names and personal identifiers from management reports", value=chk["remove_pii"])
    chk["aggregate_feedback"] = st.checkbox("Aggregate sensitive 30-day feedback before reporting IT or process bottlenecks", value=chk["aggregate_feedback"])
    chk["no_unauthorized_disclosure"] = st.checkbox("No disclosure of individual employee feedback without appropriate authorisation", value=chk["no_unauthorized_disclosure"])
    chk["min_group_enforced"] = st.checkbox(f"Enforce minimum reporting group-size threshold (currently n >= {int(min_group_size)})", value=chk["min_group_enforced"])
    chk["prevent_reidentification"] = st.checkbox("Prevent employee re-identification across Department x Job_Level slices", value=chk["prevent_reidentification"])
    chk["secure_csv_handling"] = st.checkbox("Session-only in-memory handling of uploaded CSV files (no unauthorized external transmission)", value=chk["secure_csv_handling"])
    chk["no_adverse_decisions"] = st.checkbox("No automated termination, PIP, or adverse employment decisions from risk scores", value=chk["no_adverse_decisions"])
    chk["label_synthetic_vs_real"] = st.checkbox("Clearly distinguish synthetic/benchmark assumptions from verified organisational evidence", value=chk["label_synthetic_vs_real"])


# ------------------------------------------------------------------------------
# TAB 10: HR ACTION TRACKER
# ------------------------------------------------------------------------------
with tabs[9]:
    st.subheader("HR Action Tracker & Intervention Engine")
    tracker_df = pd.DataFrame(st.session_state["action_tracker"])

    proposed_count = int((tracker_df["Action_Status"] != "Completed").sum())
    completed_count = int((tracker_df["Action_Status"] == "Completed").sum())
    a1, a2, a3 = st.columns(3)
    a1.metric("Total HR Interventions", len(tracker_df))
    a2.metric("Proposed / Active Interventions", proposed_count)
    a3.metric("Completed Interventions", completed_count)

    st.markdown("**Update Intervention Statuses (Proposed vs. Completed)**")
    edited_tracker = st.data_editor(
        tracker_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Action_Status": st.column_config.SelectboxColumn(
                "Action Status",
                options=["Proposed", "In Progress", "Completed", "Deferred"],
                required=True,
            ),
            "Priority": st.column_config.SelectboxColumn(
                "Priority",
                options=["High", "Medium", "Low"],
                required=True,
            ),
        },
        key="action_tracker_editor",
    )
    st.session_state["action_tracker"] = edited_tracker.to_dict(orient="records")

    st.download_button(
        "Export HR Action Tracker CSV",
        data=edited_tracker.to_csv(index=False).encode("utf-8"),
        file_name="hr11_action_tracker.csv",
        mime="text/csv",
    )


# ------------------------------------------------------------------------------
# TAB 11: CAPSTONE RESEARCH REPORT
# ------------------------------------------------------------------------------
with tabs[10]:
    st.subheader("PGDM Capstone Research & Management Report")

    verified_count = sum(1 for v in st.session_state["verification_state"].values() if v.get("status") == "Verified")
    report_sections = {
        "1. Project Overview": "HR-11 investigates how structured 30-60-90 day onboarding practices relate to early employee retention in an Indian corporate context using a human-in-the-loop analytics architecture.",
        "2. Business Problem": "Organisations face early attrition risks linked to incomplete pre-boarding, Day-1 IT delays, lack of buddies, unclear role goals, and inconsistent manager check-ins. Industry literature cites up to 20% early turnover as contextual motivation (treated as an external assumption, not an empirical finding of this dataset).",
        "3. Research Objectives": "Evaluate onboarding completion vs. employee experience, estimate maturity-adjusted 30-60-90 day retention, train leakage-free early-exit classifiers, verify statistical evidence, and enforce Responsible AI confidentiality.",
        "4. Data Source Description": f"{'Synthetic Indian Corporate Dataset (150 records, Seed ' + str(int(seed_val)) + ')' if is_synthetic else 'Uploaded Organisational CSV (' + str(uploaded_filename) + ')'}; filtered cohort size = {len(filtered_df)}.",
        "5. Data Cleaning Methodology": f"Non-destructive validation checks schema, duplicates, date parsing, binary flags, score bounds (1-5 and 0-100%), and exit consistency. Clean rows: {quality_report['clean_rows']}/{quality_report['total_rows']}.",
        "6. Analytical Methodology": "Weighted 8-dimension scorecard separating checklist completion from subjective experience; right-censored Kaplan-Meier retention; Day-15/30/60 leakage-free ML models; Welch t-tests, z-tests, and Pearson correlations.",
        "7. Key Findings": f"Activity completion averages {filtered_df['Activity_Completion_Pct'].mean():.1f}%, Experience averages {filtered_df['Experience_Score_5'].mean():.2f}/5.0, 90-day censored retention is {ret_90_val}, and {verified_count} observation(s) have been explicitly verified by a human manager.",
        "8. Statistical Evidence": "All statistical comparisons report sample sizes, confidence intervals, effect sizes, and p-values while explicitly distinguishing statistical significance from practical HR significance and avoiding causal claims.",
        "9. HR Recommendations": "Prioritise T-5 IT readiness checklists, Day-1 buddy allocation, Day-15 goal clarity alignment, automated manager check-in reminders, and confidential Day-30 listening sessions.",
        "10. Responsible AI & Limitations": f"Minimum reporting group size enforced at n>={int(min_group_size)}; 30-day feedback remains aggregated and confidential; ML models must never automate adverse employment actions; synthetic findings lack external validity.",
        "11. Conclusion": "Combining rigorous censoring, leakage-free ML, statistical checks, and mandatory human manager verification transforms HR dashboards into accountable decision-support systems.",
    }

    for heading, body in report_sections.items():
        st.markdown(f"**{heading}**")
        st.write(body)

    report_lines = [
        "Onboard360 | HR-11: New-Hire 30-60-90 Day Onboarding & Early-Turnover Tracker",
        f"Presenters: Diya Patole & Vedika Tembe | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Cohort Size: {len(filtered_df)}",
        "-" * 75,
    ]
    for h, b in report_sections.items():
        report_lines.append(h)
        report_lines.append(b)
        report_lines.append("")

    pdf_bytes = generate_pdf_report_bytes(report_lines)
    report_csv_df = pd.DataFrame([{"Section": k, "Content": v} for k, v in report_sections.items()])

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Download Management Report (PDF)",
        data=pdf_bytes,
        file_name="hr11_capstone_management_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
    dl2.download_button(
        "Download Management Report (CSV)",
        data=report_csv_df.to_csv(index=False).encode("utf-8"),
        file_name="hr11_capstone_management_report.csv",
        mime="text/csv",
        use_container_width=True,
    )
