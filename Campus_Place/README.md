# Campus Placement Data Analytics

A reproducible Streamlit dashboard for campus placement analysis and placement-status prediction.

## Features

- CSV upload and built-in demonstration dataset
- Guided placement-target selection for datasets with unfamiliar column names
- Data quality checks and preprocessing
- SQLite storage with traceable SQL queries
- CGPA, internship, branch, skill, and salary analysis
- Branch filtering
- Interactive branch, placement-status, CGPA, and internship filters
- Logistic-regression placement predictor
- Accuracy, precision, recall, F1 score, and confusion matrix
- No identifiable student records are displayed

## Setup

```powershell
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

Open `http://localhost:8501`.

## Data format

The application works with these columns when present:

- `student_id` (optional; removed from model features)
- `cgpa`
- `internships`
- `branch`
- `skills`
- `skill_count`
- `salary_lpa`
- `placement_status`, `PlacementStatus`, `PlacedOrNot`, `placed`, or `status` (target)

The target may be `Placed`, `Not Placed`, `Yes`, `No`, `1`, or `0`. If the target column has another name, select it after uploading.
