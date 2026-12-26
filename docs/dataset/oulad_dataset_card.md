# Dataset Card — Open University Learning Analytics Dataset (OULAD)

## 1. Source & Integrity
- **Name**: Open University Learning Analytics Dataset (OULAD)
- **Provider**: Knowledge Media Institute (KMi), The Open University
- **Official Landing Page**: https://analyse.kmi.open.ac.uk/open_dataset
- **Official Repository / DOI**: https://doi.org/10.6084/m9.figshare.5081998
- **License**: CC-BY 4.0
- **Archive Downloaded**: `anonymisedData.zip` (46.8 MB)
- **MD5 Checksum Verified**: `7412686fd77cf0e0ee1e8c3e9b354308`

## 2. Verified Table Summary

| File | Rows | Columns | Size (MB) | Key Missing Values |
|---|---:|---:|---:|---|
| `courses.csv` | 22 | 3 | 0.00 | None |
| `studentInfo.csv` | 32,593 | 12 | 3.30 | `imd_band`: 1,111 |
| `studentRegistration.csv` | 32,593 | 5 | 1.06 | `date_registration`: 45; `date_unregistration`: 22,521 (dropped to prevent leakage) |
| `assessments.csv` | 206 | 6 | 0.01 | `date`: 11 (106 TMA, 76 CMA, 24 Exam excluded) |
| `studentAssessment.csv` | 173,912 | 5 | 5.43 | `score`: 173 |
| `vle.csv` | 6,364 | 6 | 0.25 | `week_from`/`week_to`: 5,243 |
| `studentVle.csv` | 10,655,280 | 6 | 432.81 | None (39,605,099 total clicks across 26,074 unique students) |

- **Unique Students**: 28,785 (`3,538` enrolled in multiple modules → necessitates student-grouped splitting!)
- **Modules**: `AAA`, `BBB`, `CCC`, `DDD`, `EEE`, `FFF`, `GGG`

## 3. Target Variable Construction
Derived strictly from `studentInfo.csv → final_result`:

| Risk Label | Class Name | OULAD `final_result` | Count | Share |
|---:|---|---|---:|---:|
| 0 | **Low** | `Distinction` (3,024) + `Pass` (12,361) | 15,385 | 47.20% |
| 1 | **Medium** | `Fail` | 7,052 | 21.64% |
| 2 | **High** | `Withdrawn` | 10,156 | 31.16% |

## 4. Explicit Limitations & Dataset Honesty
OULAD is a real-world university LMS dataset. It **does NOT contain**:
- Individual quiz/assignment question correctness.
- Exact time spent per question.
- Topic-level repeated mistakes or sub-topic conceptual mastery logs.
- DBMS-specific or CS-subject-specific topic performance records.

Accordingly, StudentMind AI **strictly separates** its two evidence sources:
1. **Course-level ML risk prediction**: trained exclusively on official OULAD coursework (TMA/CMA) and VLE engagement records.
2. **Topic-level diagnosis** (`Topic Weakness`, `Repeated Mistakes`, `Inconsistent Practice`, `Revision Requirement`): computed transparently using documented diagnostic rules evaluated on the student responses submitted through the application.

Synthetic demo presets located in `data/sample/demo_scenarios.json` are clearly flagged `is_synthetic: true`, used exclusively for interactive UI/API testing, and never mixed into training or evaluation sets.
