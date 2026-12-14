"""
Sample Synthetic CSV Generator for HR-11:
New-Hire 30-60-90 Day Onboarding & Early-Turnover Tracker

Generates 150 realistic synthetic employee onboarding records modeled on an
Indian corporate environment for academic capstone demonstration.
All records and financial values (INR) are strictly synthetic.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import numpy as np
import pandas as pd


DEPARTMENTS = ["HR", "IT", "Finance", "Sales", "Marketing", "Operations"]
DEPT_WEIGHTS = [0.10, 0.28, 0.14, 0.20, 0.12, 0.16]
JOB_LEVELS = ["Analyst / Associate", "Executive", "Senior Executive", "Team Lead", "Manager"]
LEVEL_WEIGHTS = [0.30, 0.30, 0.22, 0.12, 0.06]
EMPLOYMENT_TYPES = ["Full-Time", "Campus Hire", "Lateral Hire", "Fixed-Term Contract"]
EMP_TYPE_WEIGHTS = [0.46, 0.20, 0.24, 0.10]

EXIT_REASONS = [
    "Role Expectations Mismatch",
    "Delayed IT & Workspace Readiness",
    "Insufficient Manager Support",
    "Better Compensation Opportunity",
    "Cultural / Team Integration Gap",
    "Personal / Relocation Reasons",
]


def generate_synthetic_onboarding_data(
    n_records: int = 150,
    seed: int = 42,
    reference_date: date | None = None,
) -> pd.DataFrame:
    """Generate a reproducible synthetic Indian corporate onboarding dataset."""
    rng = np.random.default_rng(seed)
    ref_date = reference_date or date(2026, 3, 31)

    records = []
    # Spread hires across ~7 months so cohorts include both mature (>=90 days)
    # and recent (<90 days) hires for proper survival censoring.
    start_date = ref_date - timedelta(days=210)

    for idx in range(1, n_records + 1):
        hire_id = f"IND-{2026000 + idx}"
        days_offset = int(rng.integers(5, 206))
        hire_dt = start_date + timedelta(days=days_offset)
        tenure_obs_days = (ref_date - hire_dt).days

        dept = str(rng.choice(DEPARTMENTS, p=DEPT_WEIGHTS))
        level = str(rng.choice(JOB_LEVELS, p=LEVEL_WEIGHTS))
        emp_type = str(rng.choice(EMPLOYMENT_TYPES, p=EMP_TYPE_WEIGHTS))

        # Department-specific friction factors (realistic variation, not deterministic)
        dept_it_penalty = 0.14 if dept in ("Sales", "Operations") else (0.04 if dept == "IT" else 0.08)
        dept_mgr_bonus = 0.25 if dept in ("HR", "Finance") else (-0.25 if dept == "Sales" else 0.0)

        pre_boarding = int(rng.random() < (0.82 - (0.08 if emp_type == "Fixed-Term Contract" else 0.0)))
        it_prob = 0.86 - dept_it_penalty - (0.08 if pre_boarding == 0 else 0.0)
        it_setup_day1 = int(rng.random() < np.clip(it_prob, 0.35, 0.95))

        buddy_prob = 0.78 - (0.14 if dept in ("Sales", "Operations") else 0.0)
        buddy_assigned = int(rng.random() < np.clip(buddy_prob, 0.35, 0.92))

        # Latent manager engagement & goal clarity
        mgr_eng = float(
            np.clip(
                rng.normal(3.65 + dept_mgr_bonus + (0.25 if pre_boarding else -0.25), 0.78),
                1.0,
                5.0,
            )
        )
        goal_clarity = float(
            np.clip(
                rng.normal(3.55 + (0.35 if buddy_assigned else -0.20) + 0.30 * (mgr_eng - 3.5), 0.75),
                1.0,
                5.0,
            )
        )

        # Check-in completion depends on observation window & manager engagement
        d15_prob = np.clip(0.76 + 0.09 * (mgr_eng - 3.5), 0.40, 0.96) if tenure_obs_days >= 15 else 0.0
        d15_done = int(rng.random() < d15_prob) if tenure_obs_days >= 15 else 0

        d30_prob = np.clip(0.72 + 0.10 * (mgr_eng - 3.5) + (0.06 if d15_done else -0.10), 0.30, 0.95)
        d30_done = int(rng.random() < d30_prob) if tenure_obs_days >= 30 else 0

        d30_score = float(
            np.clip(
                rng.normal(
                    3.45
                    + (0.48 if it_setup_day1 else -0.58)
                    + (0.28 if buddy_assigned else -0.22)
                    + 0.25 * (goal_clarity - 3.5),
                    0.62,
                ),
                1.0,
                5.0,
            )
        )

        d60_prob = np.clip(0.68 + 0.10 * (mgr_eng - 3.5) + (0.08 if d30_done else -0.12), 0.25, 0.94)
        d60_done = int(rng.random() < d60_prob) if tenure_obs_days >= 60 else 0
        d60_score = float(
            np.clip(
                rng.normal(0.55 * d30_score + 0.45 * goal_clarity + 0.15 * (mgr_eng - 3.5), 0.55),
                1.0,
                5.0,
            )
        )

        d90_prob = np.clip(0.64 + 0.11 * (mgr_eng - 3.5) + (0.08 if d60_done else -0.12), 0.20, 0.92)
        d90_done = int(rng.random() < d90_prob) if tenure_obs_days >= 90 else 0
        d90_score = float(
            np.clip(
                rng.normal(0.50 * d60_score + 0.50 * mgr_eng + (0.15 if d60_done else -0.15), 0.52),
                1.0,
                5.0,
            )
        )

        training_pct = float(
            np.clip(
                rng.normal(76 + (8 if pre_boarding else -7) + (6 if it_setup_day1 else -9) + 4 * (mgr_eng - 3.5), 14.0),
                20.0,
                100.0,
            )
        )

        sat_score = float(
            np.clip(
                rng.normal(
                    0.34 * d30_score + 0.30 * goal_clarity + 0.36 * mgr_eng + (0.22 if buddy_assigned else -0.22),
                    0.48,
                ),
                1.0,
                5.0,
            )
        )

        # Early-exit probability logit (includes realistic randomness & exceptions)
        logit = (
            -1.45
            + (0.72 if pre_boarding == 0 else -0.25)
            + (0.85 if it_setup_day1 == 0 else -0.22)
            + (0.62 if buddy_assigned == 0 else -0.20)
            + (-0.65 * (goal_clarity - 3.3))
            + (-0.70 * (mgr_eng - 3.4))
            + (-0.52 * (d30_score - 3.4))
            + (-0.025 * (training_pct - 75.0))
            + (0.38 if dept == "Sales" else (-0.25 if dept == "HR" else 0.0))
            + rng.normal(0.0, 0.55)
        )
        exit_prob = 1.0 / (1.0 + np.exp(-logit))
        # Very short observation hires have lower realized exit hazard simply due to less exposure time
        exposure_scale = min(1.0, max(0.18, tenure_obs_days / 90.0))
        early_exit = int(rng.random() < (exit_prob * exposure_scale))

        if early_exit == 1 and tenure_obs_days >= 8:
            max_exit_day = min(89, tenure_obs_days - 1)
            exit_day_offset = int(rng.integers(7, max(8, max_exit_day + 1)))
            exit_dt = hire_dt + timedelta(days=exit_day_offset)
            # Pick exit reason weighted by employee's friction areas
            weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.6], dtype=float)
            if goal_clarity < 3.0:
                weights[0] += 2.2
            if it_setup_day1 == 0:
                weights[1] += 2.5
            if mgr_eng < 3.0:
                weights[2] += 2.3
            if buddy_assigned == 0:
                weights[4] += 1.8
            weights /= weights.sum()
            exit_reason = str(rng.choice(EXIT_REASONS, p=weights))
            emp_status = "Exited"
            # Post-exit check-ins cannot be completed
            if exit_day_offset < 15:
                d15_done = 0
            if exit_day_offset < 30:
                d30_done = 0
            if exit_day_offset < 60:
                d60_done = 0
            if exit_day_offset < 90:
                d90_done = 0
            exit_date_str = exit_dt.isoformat()
        else:
            early_exit = 0
            exit_date_str = ""
            exit_reason = ""
            emp_status = "Active"

        records.append(
            {
                "Hire_ID": hire_id,
                "Hire_Date": hire_dt.isoformat(),
                "Department": dept,
                "Job_Level": level,
                "Employment_Type": emp_type,
                "Pre_Boarding_Done": pre_boarding,
                "IT_Setup_Day1": it_setup_day1,
                "Buddy_Assigned": buddy_assigned,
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
                "Current_Employment_Status": emp_status,
            }
        )

    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic HR-11 onboarding dataset.")
    parser.add_argument("--rows", type=int, default=150, help="Number of synthetic employee rows.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--output", type=str, default="sample_onboarding_data.csv", help="Output CSV path.")
    args = parser.parse_args()

    df = generate_synthetic_onboarding_data(n_records=args.rows, seed=args.seed)
    df.to_csv(args.output, index=False)
    print(f"Generated {len(df)} synthetic records -> {args.output}")
