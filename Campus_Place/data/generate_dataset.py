import numpy as np
import pandas as pd
from pathlib import Path


SEED = 42
rng = np.random.default_rng(SEED)
rows = 1200

branches = ["CSE", "AIML", "ECE", "EEE", "MECH", "CIVIL"]
skills_options = ["Python", "Java", "SQL", "Web Development", "Data Science", "AI/ML"]

cgpa = np.clip(rng.normal(7.2, 1.15, rows), 4.0, 10.0)
internships = rng.choice([0, 1, 2, 3, 4], rows, p=[0.22, 0.31, 0.28, 0.14, 0.05])
skill_count = np.clip(rng.poisson(3.1, rows), 1, 6)
branch = rng.choice(branches, rows)
skills = [
    ", ".join(rng.choice(skills_options, size=min(count, 3), replace=False))
    for count in skill_count
]

score = (
    (cgpa - 6.0) * 0.36
    + internships * 0.28
    + (skill_count - 2) * 0.22
    + rng.normal(0, 0.75, rows)
)
probability = 1 / (1 + np.exp(-(score - 1.15)))
placed = rng.random(rows) < probability
salary = np.where(
    placed,
    np.clip(rng.normal(5.2 + cgpa * 0.28 + internships * 0.18, 1.35, rows), 3.0, 18.0),
    np.nan,
)

df = pd.DataFrame({
    "cgpa": np.round(cgpa, 2),
    "internships": internships,
    "branch": branch,
    "skills": skills,
    "skill_count": skill_count,
    "salary_lpa": np.round(salary, 2),
    "placement_status": np.where(placed, "Placed", "Not Placed"),
})

missing_indices = rng.choice(rows, size=36, replace=False)
df.loc[missing_indices[:12], "cgpa"] = np.nan
df.loc[missing_indices[12:24], "internships"] = np.nan
df.loc[missing_indices[24:], "skills"] = np.nan

out = Path(__file__).resolve().parent / "campus_placement.csv"
df.to_csv(out, index=False)
print(out)
