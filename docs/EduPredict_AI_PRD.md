# EduPredict AI

## Product Requirements Document (PRD)

**EduPredict AI: An Explainable Deep Learning-Based Student Academic Analytics, Skill Assessment and Intelligent Placement Recommendation System**

**Prepared by:** Project author (MCA, Artificial Intelligence)

**Document version:** 1.0 · **Status:** Baseline for development · **Date:** 15 December 2026

# Document Control

## Version History

| Version | Date | Author | Description |
|---|---|---|---|
| 0.1 | 03 Dec 2026 | Project author | Initial pipeline with real-time data collection, resume analysis, K-Means and LLM assistant (superseded). |
| 0.5 | 15 Dec 2026 | Project author | Project proposal approved scope: hybrid risk model, XAI, counterfactuals, assessment-based skill profiling and placement recommendation. |
| 1.0 | 15 Dec 2026 | Project author | Complete PRD aligned with the final proposal and the dataset-based pipeline; resume analysis, real-time collection, K-Means and LLM/RAG removed. |

## Reference Documents

| ID | Document | Use in this PRD |
|---|---|---|
| D1 | EduPredict AI Project Proposal (final, 9 pages) | Approved scope, modules, datasets and weights. |
| D2 | EduPredict AI pipeline (earlier version) | Source of superseded items listed in Appendix B. |
| R1 | Omarbekova et al., 2026, Frontiers in Artificial Intelligence | Primary base paper: Bi-LSTM + Temporal Attention + MLP on OULAD. |
| R2 | Lu et al., 2026, AI in Education (MDPI) | GRU with Gradient SHAP and DiCE; explanation agreement. |
| R3 | Pan et al., 2024, Applied Sciences (MDPI) | Programming knowledge tracing (GPPKT) on Luogu and Codeforces. |
| R4 | Afzaal et al., 2024, Technology, Knowledge and Learning (Springer) | DiCE-based actionable recommendations on a student dashboard. |
| R5 | Skondras et al., 2025, Electronics (MDPI) | Zero-shot semantic matching with embeddings and cosine similarity. |

## Document Conventions

- **Must / Should / Could / Won't** follow the MoSCoW framework (Section 6).
- Requirement identifiers: FR (functional), NFR (non-functional), F (feature), US (user story), TC (test case), RISK, G (goal), MR (model requirement).
- "Proposed target" means a design target to be verified during testing; it is not a measured result. No model performance values in this document are results of this project.
- Body text uses Times New Roman 12 pt with 1.5 line spacing. Tables use single spacing and 9.5–10 pt (8.5–9 pt for tables with seven or more columns, which are also placed on landscape pages where needed). Code and JSON examples use a monospaced font (Courier New) so that alignment is preserved.

## Table of Contents

- [1. Introduction and Product Overview](#1-introduction-and-product-overview)
- [2. Executive Summary](#2-executive-summary)
- [3. Problem Statement](#3-problem-statement)
- [4. Product Goals and Non-Goals](#4-product-goals-and-non-goals)
- [5. Target Users and Personas](#5-target-users-and-personas)
- [6. Feature Prioritization](#6-feature-prioritization)
- [7. Functional Requirements](#7-functional-requirements)
- [8. AI and Deep Learning Requirements](#8-ai-and-deep-learning-requirements)
- [9. Dataset Requirements](#9-dataset-requirements)
- [10. System Architecture](#10-system-architecture)
- [11. Database Requirements](#11-database-requirements)
- [12. API Requirements](#12-api-requirements)
- [13. UI/UX Requirements](#13-uiux-requirements)
- [14. User Stories](#14-user-stories)
- [15. End-to-End Workflows](#15-end-to-end-workflows)
- [16. Non-Functional Requirements](#16-non-functional-requirements)
- [17. Model Evaluation Requirements](#17-model-evaluation-requirements)
- [18. MVP Definition](#18-mvp-definition)
- [19. Development Roadmap](#19-development-roadmap)
- [20. Testing Strategy](#20-testing-strategy)
- [21. Risks and Mitigation](#21-risks-and-mitigation)
- [22. Product Success Criteria](#22-product-success-criteria)
- [23. Research Contribution](#23-research-contribution)
- [24. Requirements Traceability Matrix](#24-requirements-traceability-matrix)
- [25. Glossary and References](#25-glossary-and-references)
- [Appendix A: Verification Checklist](#appendix-a-verification-checklist)
- [Appendix B: Items Superseded from the Earlier Pipeline](#appendix-b-items-superseded-from-the-earlier-pipeline)

# 1. Introduction and Product Overview

## 1.1 Purpose of this PRD

This PRD defines what EduPredict AI is, who it serves, which problems it solves and exactly how each part must behave. It is the primary reference for implementing the system with conventional development or AI coding assistants. Every functional requirement has an identifier, acceptance criteria and a linked test case (Section 24).

## 1.2 Product Information

| Item | Detail |
|---|---|
| Product name | EduPredict AI |
| Full title | EduPredict AI: An Explainable Deep Learning-Based Student Academic Analytics, Skill Assessment and Intelligent Placement Recommendation System |
| Product type | AI-powered educational analytics and placement decision-support web application |
| Target environment | Colleges and higher education institutions (department level) |
| User roles | Student, Faculty, Head of Department (HOD), Placement Officer |
| Development approach | Dataset-based offline model development with batch, dataset-based inference |
| Duration | 16 weeks (3–4 months), single developer with guide supervision |
| Technology | React.js, FastAPI, PostgreSQL, PyTorch, Scikit-learn, XGBoost, Sentence-Transformers, SHAP, Captum, DiCE |

## 1.3 PRD at a Glance

| Question | Answer |
|---|---|
| What are we building? | A role-based web platform that predicts academic risk and performance, explains predictions, suggests feasible improvements, assesses technical knowledge, builds evidence-based skill profiles and recommends up to five students per placement role. |
| Who is it for? | Students, Faculty, HODs and Placement Officers of a college department. |
| What problems does it solve? | Late identification of at-risk students, unexplained AI outputs, marks-only quizzes, absence of verified skill profiles and manual, opaque placement shortlisting (Section 3). |
| Why is it necessary? | Support is most effective early; decisions about students must be explainable and reviewable. |
| How is it different from a student management system? | It predicts, explains and recommends instead of only storing and reporting records (Section 2.3). |
| Must-have features? | Authentication and RBAC, dataset import, hybrid risk prediction, forecasting, XAI, counterfactuals, assessments, skill profiling, skill gap analysis, placement ranking with explanations, four dashboards (Section 6). |
| Nice-to-have features? | DKT in the application, engagement forecasting, learning recommendations, interventions (Should); anomaly detection, adaptive testing, learning-to-rank (Could). |
| Where is AI used? | Forecasting, risk prediction, engagement forecasting, knowledge tracing, semantic matching, explanations and counterfactuals (Section 8.2). |
| Which models are trained? | LSTM, GRU, hybrid Bi-LSTM + Attention + MLP, GRU engagement model, LSTM-based DKT, optional Autoencoder, and baselines (LR, RF, XGBoost, MLP). |
| Which pretrained models? | Sentence-BERT (all-MiniLM-L6-v2 by default) for semantic skill matching; no fine-tuning required for the MVP. |
| Which datasets? | OULAD; a programming KT dataset or ASSISTments benchmark; ESCO or O*NET; stored technical assessment records; placement requirement and relevance records (Section 9). |
| Inputs and outputs? | Defined per requirement in Section 7 and per model in Section 8. |
| How do users interact? | Through role-specific dashboards and screens (Sections 5, 13 and 15). |
| How do modules communicate? | Through a FastAPI REST API, a shared PostgreSQL database and versioned model artifacts (Sections 10–12). |
| How is it evaluated? | Classification, regression, knowledge tracing, ranking, explanation and counterfactual metrics with leakage-safe protocols (Section 17). |
| What defines completion? | The success criteria in Section 22. |

## 1.4 Product Scope

EduPredict AI integrates seven capability areas: (1) Academic Intelligence, (2) Explainable Intelligence, (3) Technical Knowledge Assessment, (4) Skill Intelligence, (5) Placement Intelligence, (6) Personalized Recommendations and (7) Institutional Decision Support. Models are developed offline on existing datasets. The running application performs inference on imported, held-out or compatible records and on assessment records stored by the application. Initial model development does not depend on collecting live student data.

## 1.5 Mandatory Exclusions

The following are outside the core product and must not be implemented: resume analysis; resume PDF upload; automatic resume skill extraction; resume OCR; resume-specific named entity recognition; real-time student data collection; real-time monitoring infrastructure; automatic live model retraining; physical classroom attendance forecasting; MCA SGPA forecasting using OULAD; LLM and RAG chatbot; and K-Means student clustering.

# 2. Executive Summary

## 2.1 Vision and Mission

**Vision:** Every student at risk of failing is identified early enough to be helped, and every placement recommendation can be explained and justified.

**Mission:** Provide colleges with an explainable AI decision-support platform that turns existing academic and assessment records into early, transparent and actionable guidance for students, faculty, department heads and placement officers.

## 2.2 Problem and Proposed Solution

Colleges hold large amounts of academic data, yet most systems only record and report it. At-risk students are usually noticed after poor results are published, quiz systems report a single mark, and placement shortlisting relies on manual inspection of marks and self-declared skills. Existing AI prototypes often provide predictions without reasons.

EduPredict AI addresses this with two connected intelligence branches. **Academic Intelligence** forecasts assessment scores and predicts failure risk with a hybrid Bidirectional LSTM, Temporal Attention and Multi-Layer Perceptron model trained on the Open University Learning Analytics Dataset (OULAD). Each prediction is explained with SHAP, Gradient SHAP and Integrated Gradients, and DiCE generates feasible what-if scenarios that change only actionable behaviour. **Skill and Placement Intelligence** stores question-level technical assessment results, estimates topic-wise knowledge (using Deep Knowledge Tracing where validated), builds evidence-based skill profiles, identifies skill gaps with Sentence-BERT and occupational skill data, and recommends up to five eligible students for each placement role with a transparent, component-wise explanation that the Placement Officer reviews before approval.

## 2.3 Why EduPredict AI Is More Than a Student Management System

| Conventional system | EduPredict AI |
|---|---|
| Stores and reports past marks | Forecasts future assessment scores and failure risk before final results |
| No reasoning for flags | Feature-level and week-level explanations for every prediction |
| No guidance | Feasible, constrained counterfactual improvement scenarios |
| Quiz gives a total mark | Question-level interaction records and topic-wise knowledge estimates |
| Skills are self-declared | Skills are derived from assessments and verified evidence with provenance |
| Manual shortlisting | Eligibility filtering, semantic matching, weighted ranking and explanations, with human approval |

## 2.4 Target Users, Contribution, Benefits and Feasibility

**Target users:** students, faculty members, the HOD and the Placement Officer of an MCA or similar department.

**Primary AI research contribution:** development and comparative evaluation of a temporal attention-based hybrid deep learning model for academic risk prediction, integrated with explainable AI and actionable counterfactual analysis (Section 23).

**Expected institutional benefits:** earlier and better-targeted academic support; consistent, explainable at-risk lists; topic-level insight into technical weaknesses; department-level training planning; and faster, auditable placement shortlisting.

**Feasibility:** the primary dataset (OULAD) is public and sufficient for the main research contribution; all models are small enough for Google Colab GPUs and CPU inference; pretrained Sentence-BERT avoids training a language model; and modules with data dependencies (DKT, engagement forecasting, anomaly detection) are prioritized as Should or Could Have, so the MVP does not depend on them.

# 3. Problem Statement

| # | Problem | Impact | How EduPredict AI addresses it |
|---|---|---|---|
| P1 | Reactive academic monitoring | Problems are seen only in published results | Weekly sequence models produce predictions at a configurable mid-course cutoff |
| P2 | Late identification of at-risk students | Little time remains for remediation | Hybrid risk model ranks students by predicted failure probability early in the course |
| P3 | Lack of predictive analytics | Faculty cannot plan support in advance | LSTM/GRU forecasting of next assessment scores and engagement |
| P4 | Black-box AI predictions | Low trust; predictions cannot be acted on or challenged | SHAP, Gradient SHAP and Integrated Gradients with plain-language summaries |
| P5 | No actionable improvement advice | Students know they are at risk but not what to change | DiCE counterfactuals restricted to actionable, future-facing features |
| P6 | Quizzes only calculate marks | Total marks hide topic-level weaknesses | Question-level records with skill tags and topic-wise estimates |
| P7 | Difficulty identifying topic-wise weaknesses | Remediation is generic | Knowledge tracing or smoothed topic accuracy per skill topic |
| P8 | No assessment-based skill profiles | Skills are self-declared and unverifiable | Skill profiles built from assessments and faculty-verified evidence |
| P9 | Manual placement shortlisting | Slow, inconsistent and hard to justify | Automated eligibility filtering and weighted ranking |
| P10 | Hard to match students to role requirements | Mismatched shortlists | Sentence-BERT semantic matching of required and evidenced skills |
| P11 | No transparent placement ranking | Students and officers cannot see why someone was chosen | Per-component contributions, matched and missing skills, and human approval |

# 4. Product Goals and Non-Goals

## 4.1 Product Goals

| ID | Goal | Proposed measurable target |
|---|---|---|
| G1 | Early academic risk identification | Hybrid model evaluated at a mid-course cutoff and compared with seven baselines on recall, F1, ROC-AUC and PR-AUC |
| G2 | Academic performance forecasting | LSTM and GRU forecasts report MAE and RMSE against naive baselines (last score, running mean) |
| G3 | Explainable academic predictions | 100% of risk predictions shown in the application have a stored explanation |
| G4 | Counterfactual recommendations | At least one valid, feasible counterfactual for a stated majority of sampled at-risk test cases, or a documented reason when none exists |
| G5 | Technical knowledge estimation | Topic-wise estimates available for every student with sufficient assessment evidence |
| G6 | Assessment-based skill profiling | Every profile entry records its evidence source and date |
| G7 | Skill gap identification | Gap reports list matched, partial, missing and insufficient-evidence skills for a chosen role |
| G8 | Personalized learning recommendations | Each recommendation links to the gap, explanation or counterfactual that triggered it |
| G9 | Transparent placement ranking | Every recommended student has component contributions that sum to the displayed score |
| G10 | Institutional decision support | HOD dashboard presents risk distribution, skill gaps and intervention status for the department |

## 4.2 Non-Goals

The system will not guarantee academic success or employment; replace faculty, HOD or placement decisions; automatically reject or block students from placements; treat predictions as final academic judgments; extract skills from resumes; require real-time student data collection; or claim that OULAD contains programming assessment, attendance, SGPA or placement data.

# 5. Target Users and Personas

## 5.1 Persona: Student (Aisha, MCA second year)

| Attribute | Description |
|---|---|
| Role description | Postgraduate student preparing for internal assessments and campus placements |
| Responsibilities | Complete coursework and assessments; maintain project and certification records |
| Current problems | Learns about academic risk only from results; does not know which topics are weak or what employers expect |
| Goals | Understand risk early, know what to improve, build a credible skill profile, find suitable roles |
| Technical familiarity | High familiarity with web applications; limited knowledge of AI concepts |
| Main interactions | Dashboard, prediction and explanation view, what-if view, quizzes, skill profile, skill gaps, careers, placement opportunities, correction requests |
| Expected benefits | Early, understandable feedback and a personal improvement roadmap |
| Access permissions | Read own records only; attempt published assessments; submit projects, certifications and correction requests |

**Journey:** Aisha logs in and sees a "Moderate risk" card for Database Systems. The explanation shows that low activity in weeks 5–7 and a late submission contributed most. The what-if view shows that completing the two remaining assignments on time and maintaining weekly activity would lower the predicted risk. She attempts a DBMS quiz; her profile shows "Normalization: insufficient evidence" and "SQL joins: 0.82". The gap report for "Data Analyst" lists missing skills, and she follows the recommended practice set.

## 5.2 Persona: Faculty (Dr. Ravi, Assistant Professor)

| Attribute | Description |
|---|---|
| Role description | Teaches two courses and mentors a student group |
| Responsibilities | Teaching, assessment, mentoring and remedial support |
| Current problems | Cannot see who is drifting until results; no topic-level view; manual verification of student claims |
| Goals | Identify at-risk students with reasons, create skill-tagged assessments, track interventions |
| Technical familiarity | Moderate; comfortable with spreadsheets and LMS tools |
| Main interactions | Import records, at-risk list, explanation reports, question bank and assessments, verification queue, interventions |
| Expected benefits | Prioritized, explained risk lists and less manual analysis |
| Access permissions | Assigned students and own courses; create assessments; verify evidence; manage interventions |

**Journey:** Dr. Ravi imports the latest assessment and activity CSVs for his course. The import report flags 12 missing scores. He opens the at-risk list, reviews the top explanation for each flagged student, opens an intervention case for three students and assigns a revision worksheet. Two weeks later he reviews their newly imported quiz records and closes one case.

## 5.3 Persona: HOD (Dr. Meera, Head of Department)

| Attribute | Description |
|---|---|
| Role description | Head of the Computer Applications department |
| Responsibilities | Academic quality, staff coordination, training and placement readiness |
| Current problems | Department picture assembled manually from many reports |
| Goals | Monitor risk and skill gaps across classes and plan workshops |
| Technical familiarity | Moderate |
| Main interactions | Department analytics, class comparison, skill-gap heatmap, intervention overview, reports, account management |
| Expected benefits | Evidence-based planning of remedial classes and training |
| Access permissions | Read all department data; manage department faculty and student accounts; no editing of assessment answers |

**Journey:** Dr. Meera opens the department dashboard and sees that "Data Structures: Trees" and "Deep Learning: CNN basics" are the most common gaps among final-year students. She schedules a two-day workshop and exports the department report for the academic council.

## 5.4 Persona: Placement Officer (Mr. Arun)

| Attribute | Description |
|---|---|
| Role description | Training and Placement Officer coordinating campus drives |
| Responsibilities | Company liaison, drive organization, shortlisting and outcome records |
| Current problems | Manual filtering of spreadsheets; shortlists are hard to justify |
| Goals | Quickly identify eligible, well-matched students per role and justify each recommendation |
| Technical familiarity | Moderate |
| Main interactions | Drives, companies, job roles, skill requirements, eligibility, rankings, explanations, weight configuration, approval, export, outcomes |
| Expected benefits | Faster, consistent and auditable shortlisting |
| Access permissions | Read eligibility-relevant academic summaries and skill profiles of final-year students; manage drives and shortlists |

**Journey:** Mr. Arun creates a drive for "Nimbus Analytics" with two roles. For "Junior ML Engineer" he lists Python (mandatory), Machine Learning (mandatory), SQL and Deep Learning, and sets a minimum aggregate of 60% with no active backlogs. The system finds 18 eligible students and shows five recommendations with component contributions. He replaces the fifth student after reviewing a tie note, approves the shortlist and exports it.

## 5.5 Role Permission Summary

| Capability | Student | Faculty | HOD | Placement Officer |
|---|---|---|---|---|
| View own predictions, explanations, what-if | Yes | – | – | – |
| View student predictions and explanations | – | Assigned | Department | – |
| Import academic or assessment records | – | Own courses | Department | – |
| Create assessments and questions | – | Yes | Read | – |
| Attempt assessments | Yes | – | – | – |
| Verify projects and certifications | – | Yes | Yes | – |
| Interventions | View own | Create/manage | Review | – |
| Department analytics and reports | – | Course level | Yes | Placement readiness |
| Placement drives, ranking, approval | View eligible drives | – | Read summaries | Yes |
| Configure ranking weights | – | – | – | Within permitted ranges |
| Manage user accounts | – | – | Department | – |

# 6. Feature Prioritization

## 6.1 MoSCoW Summary

**Must Have:** secure authentication; RBAC; dataset import and validation; academic preprocessing; hybrid risk prediction; assessment score forecasting; model training and evaluation; explainable AI; counterfactual AI; technical assessment management; assessment-based skill profiling; skill gap analysis; semantic career matching; placement drive management; eligibility filtering; role-specific ranking; up to Top 5 recommendations; explainable ranking; four dashboards; human review of placement recommendations.

**Should Have:** LSTM-based DKT; topic-wise knowledge estimation; engagement forecasting; personalized learning recommendations; intervention tracking; department skill-gap analytics; practical coding scores; project and certification verification; report export; profile correction requests. DKT is an important research component, but its application deployment depends on suitable domain-specific data and validation.

**Could Have:** Autoencoder anomaly detection; adaptive question selection; advanced visual analytics; learning-to-rank placement model; additional occupational knowledge bases; email notifications; advanced report customization.

**Won't Have:** resume analysis; automatic resume skill extraction; real-time student data collection; automatic live retraining; LLM chatbot; physical attendance forecasting without suitable data; SGPA forecasting without suitable data.

## 6.2 Feature Prioritization Matrix

| ID | Feature | Description | Priority | Role | AI Technology | Dependencies | Acceptance Criteria |
|---|---|---|---|---|---|---|---|
| F-01 | Authentication | Login, logout, password management, sessions | Must | All | None | – | Valid users log in; invalid attempts rejected and logged |
| F-02 | Role-based access control | Permissions enforced on every endpoint | Must | All | None | F-01 | Cross-role requests return 403 |
| F-03 | Dataset import and validation | CSV upload, schema and quality checks | Must | Faculty, HOD | None | F-02 | Invalid files rejected with a report |
| F-04 | Academic preprocessing | Sequences, encoding, grouped splits, cutoff | Must | System | None (data engineering) | F-03 | Reproducible processed dataset with no leakage |
| F-05 | Hybrid risk prediction | Bi-LSTM + Attention + MLP failure risk | Must | Faculty, HOD, Student | Trained DL | F-04 | Risk probability and band for each record |
| F-06 | Score forecasting | Next assessment score by LSTM/GRU | Must | Faculty, Student | Trained DL | F-04 | Forecast with MAE/RMSE reported |
| F-07 | Model training and evaluation | Baselines, ablation, registry | Must | System | ML/DL | F-04 | Comparison table and model card stored |
| F-08 | Explainable AI | SHAP, Gradient SHAP, IG reports | Must | Faculty, Student, HOD | XAI methods | F-05 | Each prediction has local and temporal explanation |
| F-09 | Counterfactual AI | Constrained DiCE what-if scenarios | Must | Student, Faculty | Counterfactual optimization | F-05 | Only actionable features change; validity checked |
| F-10 | Technical assessment management | Subjects, topics, question bank, quizzes | Must | Faculty, Student | None | F-02 | Attempts stored at question level |
| F-11 | Skill profiling | Evidence-based proficiency per topic | Must | Student, Faculty, PO | Rule-based aggregation (DKT input optional) | F-10 | Each skill has source, date, evidence count |
| F-12 | Skill gap analysis | Matched, partial, missing, insufficient | Must | Student, HOD | Pretrained SBERT | F-11, F-13 | Gap report for any selected role |
| F-13 | Semantic career matching | Profile vs occupational skills | Must | Student | Pretrained SBERT | F-11 | Ranked career roles with compatibility scores |
| F-14 | Placement drive management | Companies, drives, roles, skills | Must | PO | None | F-02 | Drive with roles saved and validated |
| F-15 | Eligibility filtering | Academic and backlog criteria | Must | PO | Rule-based | F-14 | Only students meeting criteria are ranked |
| F-16 | Role-specific ranking | Weighted, normalized scoring | Must | PO | Weighted ranking + SBERT | F-11, F-15 | Scores reproducible from components |
| F-17 | Top 5 recommendations | Up to five per role; ties; shortfalls | Must | PO | Ranking | F-16 | Fewer than five shown when fewer eligible |
| F-18 | Explainable ranking | Contributions, matched and missing skills | Must | PO, Student (own) | Rule-based explanation | F-16 | Contributions sum to total score |
| F-19 | Human review and approval | Approve, revise, export shortlists | Must | PO | None | F-17 | No shortlist final without approval |
| F-20 | Student dashboard | Risk, explanations, skills, careers | Must | Student | Displays AI outputs | F-05–F-13 | All cards load or show empty state |
| F-21 | Faculty dashboard | At-risk list, assessments, verification | Must | Faculty | Displays AI outputs | F-05, F-10 | Filterable at-risk list with explanations |
| F-22 | HOD dashboard | Department analytics | Must | HOD | Aggregation | F-05, F-11 | Distribution charts by class and course |
| F-23 | Placement Officer dashboard | Drives, rankings, approvals | Must | PO | Displays ranking | F-14–F-19 | Drive status and pending approvals visible |
| F-24 | Deep Knowledge Tracing | LSTM DKT trained and benchmarked | Should | System | Trained DL | Benchmark data | AUC, accuracy and BCE reported |
| F-25 | Topic-wise knowledge estimates | DKT or fallback estimates in app | Should | Student, Faculty | DKT if validated | F-10, F-24 | Estimates labelled with method used |
| F-26 | Engagement forecasting | GRU forecast of weekly activity | Should | Faculty | Trained DL | F-04 | Forecast and MAE reported |
| F-27 | Learning recommendations | Topics, practice, resources, roadmap | Should | Student | Rule-based on AI outputs | F-08, F-09, F-12 | Each item cites its trigger |
| F-28 | Intervention tracking | Cases, activities, progress, closure | Should | Faculty, HOD | None | F-21 | Full case lifecycle recorded |
| F-29 | Department skill-gap analytics | Aggregated gaps and readiness | Should | HOD | Aggregation | F-12 | Top gaps per subject displayed |
| F-30 | Coding assessment scores | Practical score entry and import | Should | Faculty | None | F-10 | Scores stored per student and topic |
| F-31 | Evidence verification | Projects and certifications | Should | Faculty, HOD | None | F-11 | Only verified items count in ranking |
| F-32 | Report export | PDF and CSV reports | Should | Faculty, HOD, PO | None | Dashboards | Downloaded file matches screen data |
| F-33 | Profile correction requests | Student requests correction | Should | Student, Faculty | None | F-11 | Request tracked to resolution |
| F-34 | Anomaly detection | Autoencoder reconstruction error | Could | Faculty | Trained DL | F-04 | Flags with threshold documented |
| F-35 | Adaptive question selection | Next question by estimated mastery | Could | Student | DKT | F-24 | Selection logged |
| F-36 | Advanced visual analytics | Cohort trends and drill-down | Could | HOD | None | F-22 | – |
| F-37 | Learning-to-rank | Learned ranking model | Could | PO | Trained ML | Relevance labels | Compared against weighted baseline |
| F-38 | Additional knowledge bases | Further occupational taxonomies | Could | System | Pretrained SBERT | F-13 | – |
| F-39 | Email notifications | Alerts for cases and drives | Could | All | None | SMTP | – |
| F-40 | Advanced report customization | User-defined report fields | Could | HOD | None | F-32 | – |
| W-01 | Resume analysis, upload, OCR, NER | – | Won't | – | – | – | Not present in code, UI or API |
| W-02 | Real-time collection and monitoring | – | Won't | – | – | – | Batch import only |
| W-03 | Automatic live retraining | – | Won't | – | – | – | Retraining is a manual offline step |
| W-04 | LLM / RAG chatbot | – | Won't | – | – | – | – |
| W-05 | Attendance and SGPA forecasting without data | – | Won't | – | – | – | – |
| W-06 | K-Means student clustering | – | Won't | – | – | – | – |

# 7. Functional Requirements

Each requirement is specified with its role, priority, dependencies, preconditions, input, processing logic, output, validation rules, error handling and acceptance criteria. Error responses follow the common format in Section 12.1.

## 7.1 Module 1: Authentication and Authorization

| FR-AUTH-001 | User Login |
|---|---|
| Role · Priority · Depends on | All roles · Must · – |
| Description and preconditions | Authenticate a user with email and password and issue a JWT access token and refresh token. **Preconditions:** Account exists and is active. |
| Input and output | **Input:** email, password **Output:** Tokens, user profile and role; client routes to the role dashboard. |
| Processing logic | Look up user; verify bcrypt hash; check status; issue access token (30 min) and refresh token (8 h) containing user_id and role; log event. |
| Validation and error handling | **Validation:** Valid email format; password 8–128 characters; account not locked. **Errors:** Generic "invalid credentials" (401) without revealing which field failed; lock account for 15 min after 5 consecutive failures (423). |
| Acceptance criteria | Given valid credentials, a token is issued and the correct dashboard opens; given invalid credentials, 401 is returned and the attempt is logged. |

| FR-AUTH-002 | Logout and Session Handling |
|---|---|
| Role · Priority · Depends on | All roles · Must · FR-AUTH-001 |
| Description and preconditions | End a session and manage token expiry and refresh. **Preconditions:** User holds a valid refresh token. |
| Input and output | **Input:** Refresh token **Output:** Session ended; client clears stored tokens. |
| Processing logic | Revoke refresh token (stored hash marked revoked); access tokens expire naturally; refresh endpoint issues new access token only for non-revoked tokens; idle timeout of 30 minutes on the client. |
| Validation and error handling | **Validation:** Token signature, expiry and revocation status. **Errors:** Expired or revoked token returns 401 and redirects to login. |
| Acceptance criteria | After logout, the old refresh token cannot obtain a new access token. |

| FR-AUTH-003 | Password Management |
|---|---|
| Role · Priority · Depends on | All roles · Must · FR-AUTH-001 |
| Description and preconditions | Change own password; HOD resets passwords of department accounts; first login forces change. **Preconditions:** Authenticated user (change) or HOD role (reset). |
| Input and output | **Input:** current_password, new_password; or user_id for reset **Output:** Confirmation message. |
| Processing logic | Verify current password; enforce policy; store bcrypt hash (cost 12); reset issues a one-time temporary password with must_change flag; audit log. |
| Validation and error handling | **Validation:** Minimum 8 characters with letter and digit; differs from current password. **Errors:** Wrong current password returns 400; weak password returns 422 with rule list. |
| Acceptance criteria | Passwords are never stored or logged in plain text; a reset user must change the password at next login. |

| FR-AUTH-004 | Role-Based Access Control |
|---|---|
| Role · Priority · Depends on | All roles · Must · FR-AUTH-001 |
| Description and preconditions | Enforce role and data-scope permissions (Section 5.5) on every API endpoint and screen. **Preconditions:** Authenticated request. |
| Input and output | **Input:** JWT claims, requested resource **Output:** Request allowed or rejected. |
| Processing logic | FastAPI dependency checks role; a scope check restricts Students to own records, Faculty to assigned students and courses, HOD to own department, Placement Officer to placement data and eligibility summaries. |
| Validation and error handling | **Validation:** Role is one of four defined roles; resource ownership verified server-side, never only in the UI. **Errors:** 403 with "insufficient permission"; event written to audit log. |
| Acceptance criteria | Automated permission tests (TC-03, TC-04) pass for every endpoint group. |

| FR-AUTH-005 | User Account Management |
|---|---|
| Role · Priority · Depends on | HOD · Must · FR-AUTH-004 |
| Description and preconditions | Create, update, deactivate and bulk-import Faculty, Student and Placement Officer accounts for the department. Initial HOD account is created by a setup script. **Preconditions:** HOD logged in. |
| Input and output | **Input:** Name, email, role, department, register number (students), assigned courses (faculty); or CSV **Output:** Account list with status. |
| Processing logic | Validate uniqueness; create user and role record; generate temporary password; audit log. Accounts are deactivated, not deleted, to preserve history. |
| Validation and error handling | **Validation:** Unique email and register number; valid role; department matches HOD. **Errors:** Duplicate returns 409 with the conflicting field; CSV rows with errors reported individually. |
| Acceptance criteria | Deactivated users cannot log in; their historical records remain visible to authorized roles. |

| FR-AUTH-006 | Unauthorized Access Prevention and Audit |
|---|---|
| Role · Priority · Depends on | System · Must · FR-AUTH-004 |
| Description and preconditions | Protect against common attacks and record security-relevant events. **Preconditions:** – |
| Input and output | **Input:** All requests **Output:** Audit records. |
| Processing logic | HTTPS in deployment; CORS restricted to the frontend origin; ORM-parameterized queries; Pydantic input validation; rate limiting on login (10/min per IP); audit log of logins, permission failures, imports, model changes, weight changes and approvals. |
| Validation and error handling | **Validation:** Audit records are append-only for application roles. **Errors:** 429 on rate limit. |
| Acceptance criteria | Security tests TC-01 to TC-05 pass; audit log contains user, action, entity, timestamp and outcome. |

## 7.2 Module 2: Dataset Management

Public research datasets and application records are stored separately. A public dataset is identified by (import_id, external_subject_key); its identifiers are never linked to application students or to another dataset.

| FR-DATA-001 | Dataset Import |
|---|---|
| Role · Priority · Depends on | Faculty, HOD · Must · FR-AUTH-004 |
| Description and preconditions | Upload CSV files for a declared dataset type: OULAD (seven files), application academic records, assessment records, coding scores, occupational skills or placement relevance labels. **Preconditions:** User has import permission for the target scope. |
| Input and output | **Input:** Dataset type, one or more CSV files (UTF-8, at most 200 MB per file; studentVle.csv may be loaded by a command-line loader), description **Output:** Import ID, status and link to validation report. |
| Processing logic | Store raw files with checksum; create dataset_imports record (status = uploaded); run FR-DATA-002 and FR-DATA-003 as a background task; set status validated or rejected. |
| Validation and error handling | **Validation:** File extension and encoding; dataset type is supported; file set complete for the type. **Errors:** Unsupported type or encoding returns 422; partial upload removed; status rejected with reason. |
| Acceptance criteria | A valid OULAD file set imports with status validated; an incomplete set is rejected with the missing file named. |

| FR-DATA-002 | Schema and Required-Column Validation |
|---|---|
| Role · Priority · Depends on | System · Must · FR-DATA-001 |
| Description and preconditions | Check each file against a versioned schema definition (columns, types, allowed values, key relations). **Preconditions:** Import uploaded. |
| Input and output | **Input:** Raw files, schema definition for the dataset type **Output:** Validation section of the import report. |
| Processing logic | Verify required columns and types; check categorical domains (e.g., final_result in Pass, Fail, Distinction, Withdrawn); check referential consistency (e.g., every id_assessment in studentAssessment exists in assessments). |
| Validation and error handling | **Validation:** All required columns present; no type violations above a configurable threshold (default 0%). **Errors:** Report lists file, row and column of each violation (first 100 shown, full list downloadable). |
| Acceptance criteria | A file missing a required column is rejected and the column is named in the report. |

| FR-DATA-003 | Missing-Value and Duplicate Report |
|---|---|
| Role · Priority · Depends on | System · Must · FR-DATA-002 |
| Description and preconditions | Quantify data quality before use. **Preconditions:** Schema validation passed. |
| Input and output | **Input:** Validated files **Output:** Data quality report (counts, percentages, duplicate examples). |
| Processing logic | Count missing values per column; detect exact duplicate rows and duplicate keys; summarize class distribution for labelled data. |
| Validation and error handling | **Validation:** – **Errors:** Duplicate keys block approval until the user chooses "drop duplicates" or cancels. |
| Acceptance criteria | Report for OULAD shows missing IMD band and score counts and the final_result distribution. |

| FR-DATA-004 | Dataset Version Management |
|---|---|
| Role · Priority · Depends on | HOD, System · Must · FR-DATA-001 |
| Description and preconditions | Each import is an immutable version; processed datasets record their source versions and preprocessing configuration. **Preconditions:** – |
| Input and output | **Input:** Import records, preprocessing configuration **Output:** Version history. |
| Processing logic | Assign semantic version; store checksum, row counts, schema version and config hash; mark one version active per dataset type. |
| Validation and error handling | **Validation:** Active version must be validated. **Errors:** Attempt to activate a rejected version returns 409. |
| Acceptance criteria | Every model version references the exact dataset version used to train it. |

| FR-DATA-005 | Academic Preprocessing Pipeline |
|---|---|
| Role · Priority · Depends on | System · Must · FR-DATA-004 |
| Description and preconditions | Transform OULAD-format records into model-ready static and weekly sequential features. **Preconditions:** Active validated dataset version. |
| Input and output | **Input:** Seven OULAD tables, preprocessing configuration **Output:** Feature arrays (static, sequential), labels, metadata, fitted transformers. |
| Processing logic | Composite key (code_module, code_presentation, id_student); weekly aggregation of sum_click by activity group; assessment features (submitted count, mean score so far, days late); missing IMD band as its own category; one-hot or ordinal encoding; scalers fitted on training split only; sequences padded and masked to the cutoff week. |
| Validation and error handling | **Validation:** No feature uses data after the cutoff (automated check, TC-07). **Errors:** Records without any activity before the cutoff are kept with zero activity and flagged. |
| Acceptance criteria | Re-running with the same version and seed produces identical arrays (checksum match). |

| FR-DATA-006 | Student-Grouped Data Splitting |
|---|---|
| Role · Priority · Depends on | System · Must · FR-DATA-005 |
| Description and preconditions | Split into training (70%), validation (15%) and test (15%) sets grouped by id_student and stratified by label. **Preconditions:** Processed dataset. |
| Input and output | **Input:** Keys, labels, random seed **Output:** Split index files stored with the dataset version. |
| Processing logic | StratifiedGroupKFold-style assignment so a student never appears in two splits; optional presentation-based temporal test split (train on 2013 presentations, test on 2014) as a robustness experiment. |
| Validation and error handling | **Validation:** Intersection of student IDs across splits is empty. **Errors:** Split fails if any class has fewer than 30 samples in a split. |
| Acceptance criteria | TC-08 confirms zero overlap. |

| FR-DATA-007 | Prediction-Time Cutoff Configuration |
|---|---|
| Role · Priority · Depends on | HOD · Must · FR-DATA-005 |
| Description and preconditions | Configure the week (or day) up to which data may be used for a prediction. **Preconditions:** – |
| Input and output | **Input:** Cutoff week (default experiment set: weeks 4, 8, 12, 16, 20) **Output:** Stored cutoff with each processed dataset and prediction. |
| Processing logic | Preprocessing truncates sequences and excludes assessments whose submission date is after the cutoff; final results are never inputs. |
| Validation and error handling | **Validation:** Cutoff within course length; predictions display the cutoff used. **Errors:** Invalid cutoff returns 422. |
| Acceptance criteria | Each prediction shows "based on data up to week N". |

| FR-DATA-008 | Dataset Isolation |
|---|---|
| Role · Priority · Depends on | System · Must · FR-DATA-001 |
| Description and preconditions | Prevent merging of unrelated datasets by student identifiers. **Preconditions:** – |
| Input and output | **Input:** Import requests **Output:** – |
| Processing logic | Public dataset records have NULL student_id and use external_subject_key; application student_id is assigned only to records created in or imported for the application with a declared mapping to registered students. No join across different source datasets is exposed. |
| Validation and error handling | **Validation:** Database constraint: exactly one of (student_id) or (import_id, external_subject_key) identifies a record. **Errors:** Attempted mapping of public records to students returns 422. |
| Acceptance criteria | No API returns a combined record built from two different datasets. |

## 7.3 Module 3: Academic Performance Forecasting

| FR-ACAD-001 | Forecasting Dataset Construction |
|---|---|
| Role · Priority · Depends on | System · Must · FR-DATA-005 |
| Description and preconditions | Build sequences to predict the score of the next due assessment (TMA or CMA) for each student–module record. **Preconditions:** Processed OULAD data. |
| Input and output | **Input:** Assessment scores and dates, weekly activity, static features **Output:** Regression samples linked to split indices. |
| Processing logic | For each assessment k (k ≥ 2), inputs are previous scores, submission delays and weekly activity up to the due date of assessment k; target is score k (0–100). Banked and missing scores are excluded from targets. |
| Validation and error handling | **Validation:** Inputs end before the target due date. **Errors:** Students with fewer than two scored assessments are excluded and counted. |
| Acceptance criteria | Sample counts and exclusions reported in the experiment log. |

| FR-ACAD-002 | LSTM and GRU Forecasting Models |
|---|---|
| Role · Priority · Depends on | System · Must · FR-ACAD-001 |
| Description and preconditions | Train LSTM and GRU regressors and compare with naive baselines (last score, running mean). **Preconditions:** Forecasting samples. |
| Input and output | **Input:** Sequential features, static features **Output:** Model artifacts with MAE and RMSE on test set. |
| Processing logic | 1–2 recurrent layers (hidden 64–128), dense output; MSE or Huber loss; Adam; early stopping on validation MAE; hyperparameters tuned on validation only. |
| Validation and error handling | **Validation:** Same splits and seeds for all models. **Errors:** Training run failures logged with configuration. |
| Acceptance criteria | Comparison table of LSTM, GRU and naive baselines produced. |

| FR-ACAD-003 | Forecast Inference and Trend Display |
|---|---|
| Role · Priority · Depends on | Faculty, Student · Must · FR-ACAD-002 |
| Description and preconditions | Show predicted next assessment score and recent trend. **Preconditions:** Approved forecasting model; record with at least two scored assessments. |
| Input and output | **Input:** Record ID **Output:** Predicted score (0–100, rounded), an uncertainty note based on validation MAE, trend label, chart. |
| Processing logic | Load model; run inference; classify trend (improving, stable, declining) from slope of the last three scores plus forecast. |
| Validation and error handling | **Validation:** Output clipped to 0–100. **Errors:** Insufficient history shows "not enough assessment history". |
| Acceptance criteria | Forecast card shows value, trend, model version and cutoff. |

## 7.4 Module 4: Academic Risk Prediction

**Model specification.** Sequential features (T weeks × F features up to the cutoff) pass through a Bidirectional LSTM (initial setting: 2 layers, 64 units per direction, dropout 0.3), then a temporal attention layer that produces weights over weeks and a context vector. Static features pass through an MLP (64 → 32, ReLU, dropout). The two representations are concatenated (feature fusion) and passed to dense layers with a single sigmoid output giving P(Fail). Loss is weighted binary cross-entropy (positive class weight from inverse class frequency). These settings are starting points to be tuned on the validation set (Figure 2).

![Figure 2: Hybrid Bi-LSTM + Temporal Attention + MLP risk model](assets/fig_hybrid_model.png)

| FR-ACAD-004 | Risk Label Definition and Withdrawn Handling |
|---|---|
| Role · Priority · Depends on | System · Must · FR-DATA-005 |
| Description and preconditions | Define the binary target and the treatment of withdrawn students. **Preconditions:** OULAD final_result available. |
| Input and output | **Input:** final_result **Output:** Labelled dataset and exclusion log. |
| Processing logic | Positive class (1) = Fail; negative class (0) = Pass or Distinction. Withdrawn records are excluded from the primary experiment and documented (count and reason). An optional secondary experiment trains a separate withdrawal-risk model on records active at the cutoff. |
| Validation and error handling | **Validation:** Class counts reported (in the full OULAD file: Pass 12,361; Fail 7,052; Distinction 3,024; Withdrawn 10,156). **Errors:** – |
| Acceptance criteria | Model card states the label definition and the number of withdrawn records excluded. |

| FR-ACAD-005 | Hybrid Model Training |
|---|---|
| Role · Priority · Depends on | System · Must · FR-ACAD-004, FR-DATA-006 |
| Description and preconditions | Train the hybrid model at each configured cutoff. **Preconditions:** Grouped splits; fitted scalers. |
| Input and output | **Input:** Static and sequential arrays, labels **Output:** Model artifact, threshold, training curves, validation metrics. |
| Processing logic | Mini-batch training (batch 128–256), Adam (lr 1e-3), early stopping on validation PR-AUC, gradient clipping; decision threshold chosen on validation set to meet a configured recall target (default 0.75) and reported with precision; seeds fixed. |
| Validation and error handling | **Validation:** Test set used once, after model selection. **Errors:** Divergence (NaN loss) stops training and logs configuration. |
| Acceptance criteria | Training is reproducible from the stored configuration (metric difference under 0.01 across reruns with the same seed on the same hardware). |

| FR-ACAD-006 | Baselines and Ablation Study |
|---|---|
| Role · Priority · Depends on | System · Must · FR-ACAD-005 |
| Description and preconditions | Compare with Logistic Regression, Random Forest, XGBoost, MLP, LSTM, GRU and Bi-LSTM without attention; run ablations. **Preconditions:** Same processed data and splits. |
| Input and output | **Input:** Aggregated features for tabular models; sequences for recurrent models **Output:** Comparison and ablation tables with Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC. |
| Processing logic | Ablations: (a) without attention, (b) without static branch, (c) without sequential branch, (d) different cutoffs, (e) with and without sensitive attributes. Repeat with 3 seeds; report mean and standard deviation. |
| Validation and error handling | **Validation:** Identical splits for all models. **Errors:** – |
| Acceptance criteria | Tables generated automatically from experiment logs; no manually typed results. |

| FR-ACAD-007 | Risk Inference |
|---|---|
| Role · Priority · Depends on | Faculty, HOD, Student · Must · FR-ACAD-005, FR-ACAD-008 |
| Description and preconditions | Produce failure-risk predictions for imported or held-out records. **Preconditions:** Approved model version; records preprocessed with the same transformers and cutoff. |
| Input and output | **Input:** Record IDs or a dataset import ID (batch) **Output:** Probability, band, model version, cutoff. |
| Processing logic | Load model and transformers; predict probability; assign band: Low (below threshold × 0.6), Moderate, High (at or above threshold); store prediction with model version, cutoff and timestamp; trigger explanation job. |
| Validation and error handling | **Validation:** Feature schema matches the model's expected schema. **Errors:** Schema mismatch returns 422 and no prediction is stored. |
| Acceptance criteria | Batch inference on the OULAD test split completes and stores predictions for all records. |

| FR-ACAD-008 | Model Registry and Versioning |
|---|---|
| Role · Priority · Depends on | HOD, System · Must · FR-DATA-004 |
| Description and preconditions | Register trained artifacts with metadata; only approved versions serve predictions. **Preconditions:** Artifacts exported from the training notebooks. |
| Input and output | **Input:** Artifact files, model card JSON (task, architecture, dataset version, cutoff, hyperparameters, metrics, threshold, date) **Output:** Model version list with status (registered, active, retired). |
| Processing logic | Validate checksum and card fields; store in model_versions; HOD approves activation; previous version retained for rollback. |
| Validation and error handling | **Validation:** One active version per task. **Errors:** Missing card field returns 422. |
| Acceptance criteria | Every stored prediction references an existing model version. |

## 7.5 Module 5: Learning Engagement Forecasting

| FR-ENG-001 | GRU Engagement Forecasting |
|---|---|
| Role · Priority · Depends on | Faculty · Should · FR-DATA-005 |
| Description and preconditions | Forecast weekly online learning interactions (log-transformed total VLE clicks) for the next 1–4 weeks. Online clicks are not physical attendance. **Preconditions:** At least 4 weeks of activity history. |
| Input and output | **Input:** Weekly click sequence and activity-type mix up to the current week **Output:** Forecast series and chart. |
| Processing logic | GRU encoder with dense multi-step output; baseline = previous-week and moving-average forecasts; MAE and RMSE on test split. |
| Validation and error handling | **Validation:** Forecasts non-negative after inverse transform. **Errors:** Short history shows "not enough activity history". |
| Acceptance criteria | GRU and baseline errors reported side by side. |

| FR-ENG-002 | Engagement Decline Flag |
|---|---|
| Role · Priority · Depends on | Faculty · Should · FR-ENG-001 |
| Description and preconditions | Flag records whose forecast activity falls more than a configured percentage (default 50%) below the student's own recent average. **Preconditions:** Engagement forecast. |
| Input and output | **Input:** Forecast, recent average **Output:** Flag with explanation text. |
| Processing logic | Rule-based comparison. |
| Validation and error handling | **Validation:** Threshold 10–90%. **Errors:** – |
| Acceptance criteria | Flags appear in the faculty at-risk list as a separate column. |

## 7.6 Module 6: Explainable AI

Attention weights show where the model focused, but they are not on their own a faithful explanation of the prediction. EduPredict AI therefore uses attribution methods (SHAP, Gradient SHAP, Integrated Gradients) as the primary explanation and shows attention as supplementary information.

| FR-XAI-001 | Individual Prediction Explanation |
|---|---|
| Role · Priority · Depends on | Faculty, Student, HOD · Must · FR-ACAD-007 |
| Description and preconditions | Attribute each risk prediction to input features. **Preconditions:** Stored prediction. |
| Input and output | **Input:** Prediction ID **Output:** Top positive and negative contributors with signed values; stored in prediction_explanations. |
| Processing logic | Gradient SHAP and Integrated Gradients (Captum) for the hybrid model, with a baseline of training-set means (static) and zero activity (sequence); SHAP TreeExplainer for XGBoost; aggregate sequence attributions per feature and per week. |
| Validation and error handling | **Validation:** Attribution completeness check: sum of IG attributions ≈ model output difference from baseline (tolerance 5%). **Errors:** If the completeness check fails, the explanation is stored with a warning flag. |
| Acceptance criteria | Explanation view lists at least five contributors with direction. |

| FR-XAI-002 | Important Learning Periods |
|---|---|
| Role · Priority · Depends on | Faculty, Student · Must · FR-XAI-001 |
| Description and preconditions | Identify which weeks most influenced the prediction. **Preconditions:** Sequential attributions. |
| Input and output | **Input:** Week-level attributions, attention weights **Output:** Week importance chart and top three weeks. |
| Processing logic | Sum absolute attributions per week; rank weeks; report attention weights alongside. |
| Validation and error handling | **Validation:** Weeks after the cutoff never appear. **Errors:** – |
| Acceptance criteria | Chart shows weeks 1..cutoff with attribution and attention series. |

| FR-XAI-003 | Global Feature Importance |
|---|---|
| Role · Priority · Depends on | Faculty, HOD · Must · FR-XAI-001 |
| Description and preconditions | Summarize which features matter most across the test set. **Preconditions:** Explanations for a sample of at least 500 test records. |
| Input and output | **Input:** Stored attributions **Output:** Global importance chart and table per model version. |
| Processing logic | Mean absolute attribution per feature; beeswarm-style summary data. |
| Validation and error handling | **Validation:** – **Errors:** – |
| Acceptance criteria | Global importance available on the model detail screen. |

| FR-XAI-004 | Visual and Plain-Language Explanation |
|---|---|
| Role · Priority · Depends on | All academic roles · Must · FR-XAI-001 |
| Description and preconditions | Present explanations as charts and short template-based sentences. **Preconditions:** Explanation available. |
| Input and output | **Input:** Top contributors and weeks **Output:** Bar chart, week chart, summary text, disclaimer that the explanation describes the model, not a cause. |
| Processing logic | Template: "The main factors increasing risk were …; the main factors reducing risk were …; the most influential weeks were …". Student view uses simplified feature names. |
| Validation and error handling | **Validation:** Feature names come from a controlled dictionary. **Errors:** Missing explanation shows "explanation is being generated". |
| Acceptance criteria | Usability test participants can state the top factor after reading the view (UAT). |

| FR-XAI-005 | Explanation Quality Checks |
|---|---|
| Role · Priority · Depends on | System · Should · FR-XAI-001 |
| Description and preconditions | Evaluate explanation consistency, faithfulness and stability. **Preconditions:** Test-set explanations. |
| Input and output | **Input:** Attributions from two methods, perturbed inputs **Output:** Explanation quality report per model version. |
| Processing logic | Consistency: top-k feature agreement and rank correlation between Gradient SHAP and IG; faithfulness: deletion test (remove top-k features and measure change in probability against random removal); stability: attribution change under small input noise. |
| Validation and error handling | **Validation:** – **Errors:** – |
| Acceptance criteria | Report included in the evaluation document. |

## 7.7 Module 7: Counterfactual AI

| FR-CF-001 | Actionable and Immutable Feature Configuration |
|---|---|
| Role · Priority · Depends on | System, HOD · Must · FR-ACAD-005 |
| Description and preconditions | Define which features may change and within which bounds. **Preconditions:** Feature dictionary. |
| Input and output | **Input:** Feature list with type: actionable, immutable or historical **Output:** Versioned counterfactual configuration. |
| Processing logic | Immutable: gender, age band, region, disability, highest education, IMD band, prior attempts. Historical: all weeks and assessments before the cutoff. Actionable: planned future weekly activity, on-time submission of remaining assessments, study of specific resource types; each with permitted range and direction (increase only). |
| Validation and error handling | **Validation:** No historical or immutable feature is actionable. **Errors:** Invalid configuration rejected (422). |
| Acceptance criteria | Configuration file reviewed and stored with the model version. |

| FR-CF-002 | Counterfactual Generation |
|---|---|
| Role · Priority · Depends on | Student, Faculty · Must · FR-CF-001 |
| Description and preconditions | Generate up to three diverse scenarios that would move a High or Moderate risk prediction below the threshold. **Preconditions:** Prediction with risk at or above Moderate. |
| Input and output | **Input:** Prediction ID, desired outcome (below threshold) **Output:** Scenarios with changed features, original and new probability. |
| Processing logic | DiCE (genetic or random method) on a forward-looking surrogate input in which actionable future features are appended to the history; if DiCE fails, constrained gradient optimization with projection onto permitted ranges. Temporal constraint: changes apply only to weeks after the cutoff. |
| Validation and error handling | **Validation:** Generated within 60 s per request (proposed target). **Errors:** If no valid scenario exists, return "no feasible scenario within allowed changes" with the closest attempt. |
| Acceptance criteria | Every returned scenario changes only actionable features. |

| FR-CF-003 | Validity and Feasibility Checks |
|---|---|
| Role · Priority · Depends on | System · Must · FR-CF-002 |
| Description and preconditions | Verify each scenario before display. **Preconditions:** Generated scenario. |
| Input and output | **Input:** Scenario **Output:** Accepted or rejected scenario with check results. |
| Processing logic | Validity: model re-scores the scenario below threshold. Feasibility: values within permitted ranges and plausible totals (e.g., weekly activity not above the 95th percentile of passing students). Proximity and sparsity recorded (Section 17.6). |
| Validation and error handling | **Validation:** – **Errors:** Rejected scenarios are logged, not displayed. |
| Acceptance criteria | TC-15 confirms no displayed scenario modifies a past mark. |

| FR-CF-004 | Original and Alternative Comparison |
|---|---|
| Role · Priority · Depends on | Student, Faculty · Must · FR-CF-003 |
| Description and preconditions | Show what would change and the effect on predicted risk. **Preconditions:** Accepted scenarios. |
| Input and output | **Input:** Scenario IDs **Output:** Comparison view; scenario can be converted into a learning recommendation. |
| Processing logic | Render side-by-side table and plain-language advice ("Submit the remaining two assignments on time and keep at least N learning activities per week"). |
| Validation and error handling | **Validation:** – **Errors:** – |
| Acceptance criteria | View shows original probability, new probability and each changed feature with before and after values. |

## 7.8 Module 8: Technical Assessment Management

| FR-ASMT-001 | Subject and Topic Management |
|---|---|
| Role · Priority · Depends on | Faculty, HOD · Must · FR-AUTH-004 |
| Description and preconditions | Maintain technical subjects (Python, Data Structures, DBMS, Machine Learning, Deep Learning, Web Development) and their skill topics. **Preconditions:** – |
| Input and output | **Input:** Subject name, code; topic name, description, prerequisite topics **Output:** Subject–topic hierarchy. |
| Processing logic | Create, edit, archive; topics have unique names within a subject. |
| Validation and error handling | **Validation:** Unique codes; archived topics cannot receive new questions. **Errors:** Duplicate returns 409. |
| Acceptance criteria | Seed data contains six subjects with at least five topics each. |

| FR-ASMT-002 | Question Bank |
|---|---|
| Role · Priority · Depends on | Faculty · Must · FR-ASMT-001 |
| Description and preconditions | Manage multiple-choice questions with skill tags and difficulty levels; bulk CSV import supported. **Preconditions:** Topics exist. |
| Input and output | **Input:** Stem, 2–6 options, correct option(s), topic(s), difficulty (easy, medium, hard), explanation **Output:** Question list with filters. |
| Processing logic | Store question with version; edits to a used question create a new version so stored attempts remain valid. |
| Validation and error handling | **Validation:** Exactly one correct option for single-answer questions; at least one topic tag. **Errors:** Invalid CSV rows reported individually. |
| Acceptance criteria | Questions searchable by subject, topic and difficulty. |

| FR-ASMT-003 | Assessment Creation |
|---|---|
| Role · Priority · Depends on | Faculty · Must · FR-ASMT-002 |
| Description and preconditions | Create a quiz from selected or randomly drawn questions. **Preconditions:** Sufficient questions. |
| Input and output | **Input:** Title, subject, question selection or rules (topic and difficulty counts), time limit, attempts allowed, window, target students **Output:** Assessment in draft or published state. |
| Processing logic | Freeze question versions; publish to target students. |
| Validation and error handling | **Validation:** End time after start time; at least 5 questions. **Errors:** Not enough questions for rules returns 422. |
| Acceptance criteria | Published assessment appears for target students only. |

| FR-ASMT-004 | Student Quiz Attempt |
|---|---|
| Role · Priority · Depends on | Student · Must · FR-ASMT-003 |
| Description and preconditions | Students attempt published (optional) quizzes. **Preconditions:** Within window; attempts remaining. |
| Input and output | **Input:** Selected answers **Output:** Submission confirmation and result (if released). |
| Processing logic | Start attempt; autosave answers; submit on demand or at time limit. |
| Validation and error handling | **Validation:** Server-side time enforcement. **Errors:** Network loss: autosaved answers restored on reconnect. |
| Acceptance criteria | Submitted after time limit returns 409 and uses autosaved answers. |

| FR-ASMT-005 | Answer Evaluation and Interaction Logging |
|---|---|
| Role · Priority · Depends on | System · Must · FR-ASMT-004 |
| Description and preconditions | Score answers and record each question-level interaction for knowledge tracing. **Preconditions:** Submitted attempt. |
| Input and output | **Input:** Responses **Output:** Attempt score, per-topic correctness. |
| Processing logic | Compare with key; store student, question, topic(s), correctness (0/1), attempt order, sequence number, response time, timestamp. |
| Validation and error handling | **Validation:** One response per question per attempt. **Errors:** – |
| Acceptance criteria | Interaction records exportable in DKT format (student, skill, correct, order). |

| FR-ASMT-006 | Assessment Reports |
|---|---|
| Role · Priority · Depends on | Faculty, Student · Must · FR-ASMT-005 |
| Description and preconditions | Report results by student, question and topic. **Preconditions:** Submitted attempts. |
| Input and output | **Input:** Assessment ID **Output:** Charts and tables; student sees own topic breakdown. |
| Processing logic | Score distribution, item difficulty (proportion correct), topic accuracy. |
| Validation and error handling | **Validation:** – **Errors:** No attempts shows empty state. |
| Acceptance criteria | Topic accuracy matches stored responses. |

| FR-ASMT-007 | Practical Coding Assessment Score Entry |
|---|---|
| Role · Priority · Depends on | Faculty · Should · FR-ASMT-001 |
| Description and preconditions | Record practical coding assessment marks by topic (manual entry or CSV). **Preconditions:** Topics exist. |
| Input and output | **Input:** Student, topic, task title, marks obtained, maximum marks, date, evaluator **Output:** Coding scores per student and topic. |
| Processing logic | Store and normalize to 0–1. |
| Validation and error handling | **Validation:** 0 ≤ marks ≤ maximum. **Errors:** Invalid rows reported. |
| Acceptance criteria | Scores appear in skill profile evidence. |

| FR-ASMT-008 | Stored Assessment Record Import |
|---|---|
| Role · Priority · Depends on | Faculty · Must · FR-DATA-001 |
| Description and preconditions | Import historical question-level records from compatible sources for demonstrations and model development. **Preconditions:** Mapping to subjects, topics and registered students, or marked as research records. |
| Input and output | **Input:** CSV: student key, question key, topic, correctness, timestamp or order **Output:** Import report. |
| Processing logic | Validate and store; research records stay unlinked to students. |
| Validation and error handling | **Validation:** Correctness in {0,1}. **Errors:** Unmapped topics reported. |
| Acceptance criteria | Imported records usable by FR-DKT-001. |

## 7.9 Module 9: Deep Knowledge Tracing

An ordinary quiz score summarizes one attempt (for example 7/10). Knowledge tracing models the ordered sequence of a student's answers across many attempts and estimates, for each topic, the probability that the student will answer the next question on that topic correctly. It therefore reflects learning over time and transfer between related topics.

| FR-DKT-001 | DKT Sequence Preparation |
|---|---|
| Role · Priority · Depends on | System · Should · FR-ASMT-005 |
| Description and preconditions | Convert interactions into DKT input sequences. **Preconditions:** Interaction records (benchmark or application). |
| Input and output | **Input:** student, skill/topic ID, correct, order **Output:** Tensor datasets. |
| Processing logic | Sort by time; encode each step as one-hot (skill, correct) of size 2K; split long sequences into windows of 100–200 steps; grouped split by student. |
| Validation and error handling | **Validation:** No student in two splits. **Errors:** Sequences with fewer than 3 interactions excluded and counted. |
| Acceptance criteria | Sequence statistics reported. |

| FR-DKT-002 | DKT Training and Benchmark Evaluation |
|---|---|
| Role · Priority · Depends on | System · Should · FR-DKT-001 |
| Description and preconditions | Train an LSTM-based DKT model and evaluate on a public benchmark. **Preconditions:** Accessible benchmark (programming dataset if obtainable; otherwise ASSISTments). |
| Input and output | **Input:** Sequences **Output:** Model artifact; ROC-AUC, accuracy and BCE on test split. |
| Processing logic | LSTM (hidden 100–200), sigmoid output of size K; BCE loss on next-step correctness; early stopping. |
| Validation and error handling | **Validation:** – **Errors:** – |
| Acceptance criteria | Benchmark results documented with dataset version. |

| FR-DKT-003 | Domain Validation Gate |
|---|---|
| Role · Priority · Depends on | HOD, System · Should · FR-DKT-002 |
| Description and preconditions | Allow DKT estimates in the application only for a subject whose own data validates the model. **Preconditions:** Application interaction data for the subject. |
| Input and output | **Input:** Subject interaction data **Output:** Gate status per subject (validated or not validated). |
| Processing logic | Train or fine-tune on subject data; require a minimum data volume (proposed: at least 30 students and 1,000 interactions) and test ROC-AUC above the per-topic majority baseline. A mathematics-trained model is never applied to MCA programming topics without this validation. |
| Validation and error handling | **Validation:** – **Errors:** – |
| Acceptance criteria | Gate status visible on the model screen; non-validated subjects use the fallback. |

| FR-DKT-004 | Topic-Wise Knowledge Estimates and Fallback |
|---|---|
| Role · Priority · Depends on | Student, Faculty · Should · FR-DKT-003 |
| Description and preconditions | Provide topic-wise estimates for each student. **Preconditions:** Interactions exist. |
| Input and output | **Input:** Student ID, subject **Output:** Estimates with method label (DKT or smoothed accuracy), evidence count and date. |
| Processing logic | If validated: DKT probability per topic. Otherwise: smoothed topic accuracy (correct + 1) / (attempts + 2). Topics with fewer than 5 responses are labelled "insufficient evidence". |
| Validation and error handling | **Validation:** Values in 0–1. **Errors:** – |
| Acceptance criteria | Every estimate displays its method. |

## 7.10 Module 10: Dynamic Student Skill Profiling

| FR-SKILL-001 | Skill Profile Generation |
|---|---|
| Role · Priority · Depends on | System · Must · FR-ASMT-005 |
| Description and preconditions | Compute proficiency for each skill topic from all available evidence. **Preconditions:** At least one evidence item. |
| Input and output | **Input:** Topic estimates (FR-DKT-004), coding scores, verified projects and certifications tagged with topics **Output:** student_skills rows (topic, proficiency 0–1, level: Beginner < 0.4, Intermediate 0.4–0.7, Proficient > 0.7, evidence count, last evidence date). |
| Processing logic | Proficiency = weighted mean of available evidence (proposed: assessment estimate 0.6, coding score 0.4); projects and certifications are listed as supporting evidence and used separately in placement ranking. Recomputed when new evidence is stored. |
| Validation and error handling | **Validation:** Weights sum to 1 over available evidence types. **Errors:** – |
| Acceptance criteria | Profile updates after a new submitted attempt. |

| FR-SKILL-002 | Evidence Provenance |
|---|---|
| Role · Priority · Depends on | System · Must · FR-SKILL-001 |
| Description and preconditions | Record the source of every skill value. **Preconditions:** – |
| Input and output | **Input:** Evidence items **Output:** Evidence list per skill. |
| Processing logic | Store evidence type, source ID, date, verifier and contribution. |
| Validation and error handling | **Validation:** – **Errors:** – |
| Acceptance criteria | Clicking a skill shows all evidence with dates. |

| FR-SKILL-003 | Insufficient-Evidence Handling |
|---|---|
| Role · Priority · Depends on | System · Must · FR-SKILL-001 |
| Description and preconditions | Represent missing evidence as unknown, not zero. **Preconditions:** – |
| Input and output | **Input:** Evidence counts **Output:** Status per topic. |
| Processing logic | Topics with no evidence or below the minimum count have status "insufficient evidence" and a NULL proficiency. |
| Validation and error handling | **Validation:** No proficiency value of 0 is created from absence of evidence. **Errors:** – |
| Acceptance criteria | TC-18 passes. |

| FR-SKILL-004 | Project and Certification Verification |
|---|---|
| Role · Priority · Depends on | Student, Faculty · Should · FR-SKILL-002 |
| Description and preconditions | Students submit projects and certifications; faculty verify them. No resume is uploaded or parsed. **Preconditions:** – |
| Input and output | **Input:** Project: title, description, topics, repository or report link; Certification: name, issuer, date, credential ID or link **Output:** Verified evidence. |
| Processing logic | Status submitted → verified or rejected (with reason); only verified items count. |
| Validation and error handling | **Validation:** Topic tags required. **Errors:** Rejection requires a reason. |
| Acceptance criteria | Unverified items do not affect ranking. |

| FR-SKILL-005 | Profile Correction Request |
|---|---|
| Role · Priority · Depends on | Student, Faculty · Should · FR-SKILL-002 |
| Description and preconditions | Students request correction of inaccurate profile or record information. **Preconditions:** – |
| Input and output | **Input:** Item reference, description **Output:** Request history. |
| Processing logic | Route to assigned faculty; status open → resolved or declined; changes audited. |
| Validation and error handling | **Validation:** Description 10–1000 characters. **Errors:** – |
| Acceptance criteria | Student sees outcome and reason. |

## 7.11 Module 11: Skill Gap Analysis

Semantic similarity indicates how closely two skill descriptions are related; it does not show that the student is proficient. Proficiency comes only from evidence (Module 10).

| FR-GAP-001 | Occupational Knowledge Base Import |
|---|---|
| Role · Priority · Depends on | HOD · Must · FR-DATA-001 |
| Description and preconditions | Import a curated subset of ESCO (default) or O*NET occupations and skills relevant to computing roles. **Preconditions:** Downloaded official files. |
| Input and output | **Input:** Occupations, skills, occupation–skill relations (essential/optional) **Output:** career_roles and occupational_skills with embeddings. |
| Processing logic | Filter to ICT-related occupations; store; precompute Sentence-BERT embeddings of skill labels and descriptions. |
| Validation and error handling | **Validation:** Source version stored. **Errors:** – |
| Acceptance criteria | At least 20 computing roles available with skills. |

| FR-GAP-002 | Semantic Skill Matching |
|---|---|
| Role · Priority · Depends on | System · Must · FR-GAP-001, FR-SKILL-001 |
| Description and preconditions | Map student topics to required skills. **Preconditions:** Embeddings computed. |
| Input and output | **Input:** Student topic labels, required skill labels **Output:** Best-matching student topic per required skill with similarity. |
| Processing logic | Pretrained Sentence-BERT (all-MiniLM-L6-v2) embeddings; cosine similarity; a match is accepted at similarity ≥ 0.60 (configurable; calibrated on a small manually labelled mapping set). |
| Validation and error handling | **Validation:** Threshold 0.3–0.9. **Errors:** Model load failure returns 503. |
| Acceptance criteria | Manually labelled mapping set used to report matching precision. |

| FR-GAP-003 | Gap Classification |
|---|---|
| Role · Priority · Depends on | Student, HOD · Must · FR-GAP-002 |
| Description and preconditions | Classify each required skill for a student and role. **Preconditions:** Matches computed. |
| Input and output | **Input:** Matches, proficiency **Output:** Gap report and recommended improvement areas (missing and partial essential skills first). |
| Processing logic | Matching: matched topic proficiency ≥ 0.7; Partially demonstrated: 0.4–0.7; Missing: no semantic match or proficiency < 0.4; Insufficient evidence: matched topic without enough evidence. |
| Validation and error handling | **Validation:** – **Errors:** – |
| Acceptance criteria | Report shows all four categories with counts. |

## 7.12 Module 12: Career Recommendation

| FR-CAREER-001 | Career Compatibility |
|---|---|
| Role · Priority · Depends on | Student · Must · FR-GAP-003 |
| Description and preconditions | Rank career roles by compatibility with the evidenced skill profile. **Preconditions:** Skill profile and roles. |
| Input and output | **Input:** Student ID **Output:** Top 5 roles with compatibility score, required skills, demonstrated skills and missing skills. |
| Processing logic | Compatibility = Σ over essential skills (similarity-matched proficiency) ÷ number of essential skills, with optional skills weighted 0.5; scaled to 0–100. |
| Validation and error handling | **Validation:** Score labelled "profile–role compatibility", not likelihood of employment. **Errors:** Fewer than 3 evidenced topics shows "complete more assessments". |
| Acceptance criteria | Each role card lists required, demonstrated and missing skills. |

| FR-CAREER-002 | Skill Development Roadmap |
|---|---|
| Role · Priority · Depends on | Student · Should · FR-CAREER-001, FR-LREC-001 |
| Description and preconditions | Ordered plan to close gaps for a chosen role. **Preconditions:** Gap report. |
| Input and output | **Input:** Chosen role **Output:** Roadmap with milestones. |
| Processing logic | Order missing skills by essential flag, prerequisite order and gap size; attach resources and practice. |
| Validation and error handling | **Validation:** – **Errors:** – |
| Acceptance criteria | Roadmap regenerated after profile changes. |

## 7.13 Module 13: Intelligent Placement Recommendation

**Ranking formula.** For student s and job role r:

Score(s, r) = 0.45·T + 0.25·C + 0.15·P + 0.10·A + 0.05·V, with every component in 0–1 and the final score shown on a 0–100 scale.

| Component | Normalization |
|---|---|
| T: Role-specific technical knowledge (45%) | For each required skill j with importance w_j (mandatory = 2, preferred = 1): m_j = proficiency of the best semantically matched topic (similarity ≥ threshold), else 0. T = Σ w_j·m_j ÷ Σ w_j. |
| C: Practical coding assessment (25%) | Mean normalized coding score (marks ÷ maximum) over topics matched to the role's skills; if none matched, mean over all coding scores. |
| P: Relevant projects (15%) | For verified projects, relevance = maximum similarity between project topic tags and role skills; P = min(1, sum of the two highest relevance values ÷ 2). |
| A: Academic performance (10%) | Aggregate percentage ÷ 100 (or CGPA ÷ 10), a fixed scale independent of the cohort. |
| V: Verified certifications (5%) | min(1, number of verified certifications relevant to the role (similarity ≥ threshold) ÷ 2). |

**Rules.** Missing evidence contributes 0 to its component and is labelled "no evidence" in the explanation, which makes clear that the student was not assessed, not that the student lacks the skill. A student who does not demonstrate every mandatory skill remains eligible and may apply, but is placed in a separate "partial match" list and is not included in the Top 5. Ties are broken by T, then C, then A; if still tied at rank 5, the tie is disclosed with a link to the tied candidates. When fewer than five students qualify, only those are recommended and the shortfall is stated. Scores are compatibility indicators, not probabilities of receiving an offer. Recommendations are advisory and never prevent other eligible students from applying.

| FR-PLACE-001 | Company and Placement Drive Management |
|---|---|
| Role · Priority · Depends on | Placement Officer · Must · FR-AUTH-004 |
| Description and preconditions | Create and manage companies and drives. **Preconditions:** – |
| Input and output | **Input:** Company name, sector, website; drive title, date, application deadline, target batch, status **Output:** Drive record. |
| Processing logic | Store; status draft → open → ranking → shortlisted → closed. |
| Validation and error handling | **Validation:** Deadline before drive date; unique drive title per company. **Errors:** 409 on duplicates. |
| Acceptance criteria | Drive list filterable by status. |

| FR-PLACE-002 | Job Roles, Skill Requirements and Eligibility |
|---|---|
| Role · Priority · Depends on | Placement Officer · Must · FR-PLACE-001 |
| Description and preconditions | Add one or more job roles with skills and eligibility. **Preconditions:** Drive in draft or open state. |
| Input and output | **Input:** Role title, description, openings; required skills (from topic list or free text mapped by SBERT) with mandatory flag; minimum aggregate %, minimum 10th/12th %, maximum active backlogs, allowed batches **Output:** Role with requirements. |
| Processing logic | Store; free-text skills mapped to closest topic with similarity shown for confirmation. |
| Validation and error handling | **Validation:** At least one required skill; percentages 0–100; backlogs ≥ 0. **Errors:** Unmapped skill (similarity < threshold) flagged for officer confirmation. |
| Acceptance criteria | Role saved with requirements and eligibility. |

| FR-PLACE-003 | Eligibility Filtering |
|---|---|
| Role · Priority · Depends on | System · Must · FR-PLACE-002 |
| Description and preconditions | Determine eligible students with rule-based checks. **Preconditions:** Student academic summaries exist. |
| Input and output | **Input:** Eligibility criteria, student summaries **Output:** Eligible list and ineligible list with reasons. |
| Processing logic | Apply each criterion; record pass/fail reason per criterion. |
| Validation and error handling | **Validation:** Missing academic data marks student "eligibility unknown" (not ineligible) for officer review. **Errors:** – |
| Acceptance criteria | TC-20 verifies filtering against a fixture with known results. |

| FR-PLACE-004 | Ranking Weight Configuration |
|---|---|
| Role · Priority · Depends on | Placement Officer · Must · FR-PLACE-002 |
| Description and preconditions | Use baseline weights 45/25/15/10/5 or adjust them per role within permitted ranges. **Preconditions:** – |
| Input and output | **Input:** Five weights **Output:** Active weight set. |
| Processing logic | Validate; store weight set with role and reason; audit. |
| Validation and error handling | **Validation:** Each weight 0–60%; sum = 100%; T ≥ 25%. **Errors:** 422 with violated rule. |
| Acceptance criteria | Changing weights re-ranks and records the change in the audit log. |

| FR-PLACE-005 | Weighted Role-Specific Scoring |
|---|---|
| Role · Priority · Depends on | System · Must · FR-PLACE-003, FR-PLACE-004, FR-SKILL-001 |
| Description and preconditions | Compute component and total scores for every eligible student. **Preconditions:** Eligible list; skill profiles. |
| Input and output | **Input:** Profiles, coding scores, verified projects and certifications, academic summary, weights **Output:** Scores and component values per student. |
| Processing logic | Formula and rules above; deterministic computation; store snapshot of inputs. |
| Validation and error handling | **Validation:** Components in 0–1; total equals weighted sum (tolerance 1e-6). **Errors:** – |
| Acceptance criteria | TC-21 recomputes a fixture by hand and matches. |

| FR-PLACE-006 | Top 5 Recommendation |
|---|---|
| Role · Priority · Depends on | Placement Officer · Must · FR-PLACE-005 |
| Description and preconditions | Recommend up to five students per role. **Preconditions:** Scores computed. |
| Input and output | **Input:** Ranked list **Output:** Up to five recommendations, partial-match list, tie and shortfall notes. |
| Processing logic | Exclude partial matches (mandatory skill not demonstrated) from Top 5; apply tie rules; handle shortfall. |
| Validation and error handling | **Validation:** Count ≤ 5. **Errors:** No eligible students shows "no eligible students for this role". |
| Acceptance criteria | With 3 qualified students, exactly 3 are recommended with a shortfall note (TC-22). |

| FR-PLACE-007 | Ranking Explanation |
|---|---|
| Role · Priority · Depends on | Placement Officer, Student (own) · Must · FR-PLACE-005 |
| Description and preconditions | Explain each recommendation. **Preconditions:** Scores. |
| Input and output | **Input:** Recommendation ID **Output:** Explanation panel and stored ranking_contributions. |
| Processing logic | Show each component's raw value, weight and contribution; matched skills with similarity and proficiency; missing skills; evidence items; eligibility results. |
| Validation and error handling | **Validation:** Contributions sum to total. **Errors:** – |
| Acceptance criteria | Every recommended student has a complete explanation. |

| FR-PLACE-008 | Officer Review and Shortlist Approval |
|---|---|
| Role · Priority · Depends on | Placement Officer · Must · FR-PLACE-006 |
| Description and preconditions | Approve, remove or add students before finalizing. **Preconditions:** Recommendations generated. |
| Input and output | **Input:** Final list, reason for each change **Output:** Approved shortlist. |
| Processing logic | Changes require a reason; approval stores list, weights and score snapshot; status shortlisted. |
| Validation and error handling | **Validation:** Added students must be eligible. **Errors:** Approval without reason for changes returns 422. |
| Acceptance criteria | No shortlist is final without an explicit approval action (TC-23). |

| FR-PLACE-009 | Shortlist Export and Outcome Recording |
|---|---|
| Role · Priority · Depends on | Placement Officer · Should · FR-PLACE-008 |
| Description and preconditions | Export approved shortlists and record outcomes when available. **Preconditions:** Approved shortlist. |
| Input and output | **Input:** Format (CSV/PDF); outcome per student (selected, not selected, pending) **Output:** File; outcome records. |
| Processing logic | Generate file; store outcomes for later relevance labelling. |
| Validation and error handling | **Validation:** – **Errors:** – |
| Acceptance criteria | Exported file matches approved list. |

## 7.14 Module 14: Personalized Learning Recommendations

| FR-LREC-001 | Recommendation Generation |
|---|---|
| Role · Priority · Depends on | Student · Should · FR-XAI-001, FR-CF-003, FR-GAP-003 |
| Description and preconditions | Generate study topics, practice questions, resources and activities. **Preconditions:** At least one trigger (risk explanation, counterfactual, weak topic, skill gap). |
| Input and output | **Input:** Triggers, resource catalogue **Output:** Recommendation list with reason ("because …"). |
| Processing logic | Rule-based: map each trigger to topics; select resources and practice questions tagged with those topics; prioritize by risk band, essential-skill gaps and proficiency. |
| Validation and error handling | **Validation:** Each recommendation has a trigger reference. **Errors:** No triggers shows "no recommendations at present". |
| Acceptance criteria | Recommendations change after new evidence is added. |

| FR-LREC-002 | Personalized Learning Roadmap |
|---|---|
| Role · Priority · Depends on | Student · Should · FR-LREC-001 |
| Description and preconditions | Weekly plan combining academic and technical recommendations. **Preconditions:** Recommendations. |
| Input and output | **Input:** Recommendations, student-selected weekly hours **Output:** Roadmap with status (planned, in progress, done). |
| Processing logic | Allocate items to weeks by priority and prerequisite order. |
| Validation and error handling | **Validation:** Hours 1–40 per week. **Errors:** – |
| Acceptance criteria | Student can mark items done. |

| FR-LREC-003 | Learning Resource Catalogue |
|---|---|
| Role · Priority · Depends on | Faculty · Should · FR-ASMT-001 |
| Description and preconditions | Maintain resources tagged by topic. **Preconditions:** – |
| Input and output | **Input:** Title, type, URL, topic tags, level **Output:** Catalogue. |
| Processing logic | CRUD with tags. |
| Validation and error handling | **Validation:** Valid URL; at least one tag. **Errors:** – |
| Acceptance criteria | Seed catalogue has at least three resources per topic. |

## 7.15 Module 15: Faculty Intervention Management

| FR-INT-001 | Intervention Case Creation |
|---|---|
| Role · Priority · Depends on | Faculty · Should · FR-ACAD-007 |
| Description and preconditions | Open a case for a student after reviewing a prediction. **Preconditions:** Student assigned to faculty. |
| Input and output | **Input:** Student, linked prediction, concern, planned action **Output:** Case record. |
| Processing logic | Create case (status open). |
| Validation and error handling | **Validation:** One open case per student and course. **Errors:** 409 if a case is already open. |
| Acceptance criteria | Case visible to faculty and HOD. |

| FR-INT-002 | Remedial Activity Assignment |
|---|---|
| Role · Priority · Depends on | Faculty · Should · FR-INT-001 |
| Description and preconditions | Assign activities (worksheet, quiz, meeting, resource) with due dates. **Preconditions:** Open case. |
| Input and output | **Input:** Activity type, description, due date, linked resource or assessment **Output:** Activity list. |
| Processing logic | Store; show on student dashboard. |
| Validation and error handling | **Validation:** Due date in future. **Errors:** – |
| Acceptance criteria | Student sees assigned activities. |

| FR-INT-003 | Progress Review |
|---|---|
| Role · Priority · Depends on | Faculty · Should · FR-INT-002 |
| Description and preconditions | Review subsequent records stored after the case was opened. **Preconditions:** Case open. |
| Input and output | **Input:** Case ID **Output:** Progress timeline. |
| Processing logic | Show records, assessment results and predictions dated after case creation; faculty adds notes. |
| Validation and error handling | **Validation:** – **Errors:** – |
| Acceptance criteria | Timeline lists post-case records in date order. |

| FR-INT-004 | Case Closure |
|---|---|
| Role · Priority · Depends on | Faculty · Should · FR-INT-003 |
| Description and preconditions | Close a case with outcome. **Preconditions:** Case open. |
| Input and output | **Input:** Outcome (improved, no change, referred), note **Output:** Closed case. |
| Processing logic | Status closed; audit. |
| Validation and error handling | **Validation:** Note required. **Errors:** – |
| Acceptance criteria | Closed cases appear in HOD intervention summary. |

## 7.16 Module 16: Role-Based Dashboards and Reports

| FR-DASH-001 | Student Dashboard |
|---|---|
| Role · Priority · Depends on | Student · Must · FR-ACAD-007, FR-SKILL-001 |
| Description and preconditions | Personal overview. **Preconditions:** Logged in. |
| Input and output | **Input:** – **Output:** Cards: risk band per course, next score forecast, top skills, gaps count, pending activities, open drives; links to detail views. |
| Processing logic | Load own predictions, forecasts, explanations, skill profile, gaps, recommendations, eligible drives. |
| Validation and error handling | **Validation:** Only own data. **Errors:** Each card handles empty and error states independently. |
| Acceptance criteria | Dashboard loads within the target in Section 16. |

| FR-DASH-002 | Faculty Dashboard |
|---|---|
| Role · Priority · Depends on | Faculty · Must · FR-ACAD-007 |
| Description and preconditions | Course and student overview. **Preconditions:** Logged in. |
| Input and output | **Input:** Course filter **Output:** Cards: students by risk band, high-risk count, pending verifications, open cases; at-risk table (search, sort, filter by band and course) with explanation link. |
| Processing logic | Aggregate predictions for assigned students. |
| Validation and error handling | **Validation:** Assigned scope only. **Errors:** – |
| Acceptance criteria | At-risk table filters by band and course. |

| FR-DASH-003 | HOD Dashboard |
|---|---|
| Role · Priority · Depends on | HOD · Must · FR-ACAD-007, FR-GAP-003 |
| Description and preconditions | Department analytics. **Preconditions:** Logged in. |
| Input and output | **Input:** Batch, class, course filters **Output:** Charts (stacked bar of risk bands by class, heatmap of topic proficiency, intervention funnel); tables. |
| Processing logic | Aggregate risk distribution, class comparison, skill gaps, intervention status, placement readiness. |
| Validation and error handling | **Validation:** Department scope only; groups smaller than 5 students are not shown separately (privacy). **Errors:** – |
| Acceptance criteria | All charts update with filters. |

| FR-DASH-004 | Placement Officer Dashboard |
|---|---|
| Role · Priority · Depends on | Placement Officer · Must · FR-PLACE-001 |
| Description and preconditions | Drive overview. **Preconditions:** Logged in. |
| Input and output | **Input:** – **Output:** Cards: open drives, roles awaiting ranking, shortlists awaiting approval, approved this month; drive table. |
| Processing logic | Summaries of drives, roles, rankings pending approval. |
| Validation and error handling | **Validation:** – **Errors:** – |
| Acceptance criteria | Pending approvals link directly to the review screen. |

| FR-DASH-005 | Common Dashboard Behaviour |
|---|---|
| Role · Priority · Depends on | All · Must · – |
| Description and preconditions | Consistent search, filters, empty, loading and error states. **Preconditions:** – |
| Input and output | **Input:** – **Output:** – |
| Processing logic | Skeleton loaders; empty states with guidance; error states with retry; filters persisted in URL query. |
| Validation and error handling | **Validation:** – **Errors:** API errors displayed with a reference ID. |
| Acceptance criteria | UI tests verify the three states for every dashboard card. |

| FR-DASH-006 | Department Skill-Gap Analytics |
|---|---|
| Role · Priority · Depends on | HOD · Should · FR-GAP-003 |
| Description and preconditions | Most common gaps and readiness by target role. **Preconditions:** Gap reports. |
| Input and output | **Input:** Batch, role **Output:** Ranked gap table and chart; suggested workshop topics. |
| Processing logic | Count missing/partial skills; percentage of students with each gap. |
| Validation and error handling | **Validation:** – **Errors:** – |
| Acceptance criteria | Top 10 gaps displayed with percentages. |

| FR-RPT-001 | Report Export |
|---|---|
| Role · Priority · Depends on | Faculty, HOD, Placement Officer · Should · dashboards |
| Description and preconditions | Export reports as PDF and CSV. **Preconditions:** Data available. |
| Input and output | **Input:** Report type, filters **Output:** File download. |
| Processing logic | Server-side generation; includes generation date, filters, model versions. |
| Validation and error handling | **Validation:** Scope rules apply to report content. **Errors:** Generation failure returns 500 with reference ID. |
| Acceptance criteria | Exported values match screen values. |

| FR-ANOM-001 | Academic Anomaly Detection |
|---|---|
| Role · Priority · Depends on | Faculty · Could · FR-DATA-005 |
| Description and preconditions | Flag unusual performance or engagement with an Autoencoder. **Preconditions:** Model trained on training-split records of passing students. |
| Input and output | **Input:** Feature vector up to cutoff **Output:** Anomaly flag with top reconstruction-error features. |
| Processing logic | Reconstruction error; threshold = 95th percentile of validation error. |
| Validation and error handling | **Validation:** – **Errors:** – |
| Acceptance criteria | Flags shown as informational, never as a risk label. |

# 8. AI and Deep Learning Requirements

## 8.1 Model Specification

| ID | AI Module | Model | Dataset | Input Features | Target | Training | Output | Metrics | Priority |
|---|---|---|---|---|---|---|---|---|---|
| MR-01 | Score forecasting | LSTM | OULAD | Previous scores, delays, weekly activity, static | Next assessment score | Trained from scratch | Score 0–100 | MAE, RMSE | Must |
| MR-02 | Score forecasting | GRU | OULAD | Same as MR-01 | Next assessment score | Trained from scratch | Score 0–100 | MAE, RMSE | Must |
| MR-03 | Risk prediction | Hybrid Bi-LSTM + Temporal Attention + MLP | OULAD | Weekly sequences to cutoff; static features | Fail vs Pass/Distinction | Trained from scratch | P(Fail), band | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, calibration | Must |
| MR-04 | Risk baselines | LR, RF, XGBoost, MLP | OULAD | Aggregated features to cutoff | Same | Traditional ML / DL | P(Fail) | Same as MR-03 | Must |
| MR-05 | Risk baselines | LSTM, GRU, Bi-LSTM (no attention) | OULAD | Sequences + static | Same | Trained from scratch | P(Fail) | Same as MR-03 | Must |
| MR-06 | Engagement forecasting | GRU | OULAD | Weekly click sequences | Next 1–4 weeks of clicks | Trained from scratch | Click forecast | MAE, RMSE | Should |
| MR-07 | Knowledge tracing | LSTM-based DKT | Programming KT data or ASSISTments; app records | (skill, correct) sequences | Next-response correctness | Trained from scratch | P(correct) per topic | ROC-AUC, accuracy, BCE | Should |
| MR-08 | Semantic matching | Sentence-BERT (all-MiniLM-L6-v2) | ESCO / O*NET; topics; job skills | Skill text | – | Pretrained, no fine-tuning | 384-d embeddings, cosine similarity | Matching precision on labelled pairs | Must |
| MR-09 | Anomaly detection | Autoencoder | OULAD | Feature vector to cutoff | Reconstruction | Trained from scratch | Anomaly flag | Reconstruction error distribution | Could |
| MR-10 | Explanation | SHAP (TreeExplainer, KernelExplainer) | Model inputs | – | – | Explainability method | Attributions | Consistency, stability | Must |
| MR-11 | Explanation | Gradient SHAP, Integrated Gradients (Captum) | Model inputs | – | – | Explainability method | Attributions by feature and week | Faithfulness, completeness | Must |
| MR-12 | Counterfactuals | DiCE / constrained optimization | Model + constraints | Actionable features | Below threshold | Counterfactual optimization | Scenarios | Validity, proximity, sparsity, feasibility | Must |
| MR-13 | Eligibility filtering | Rule engine | Student summaries | Criteria | – | Rule-based (not AI) | Eligible list | Correctness tests | Must |
| MR-14 | Placement ranking | Weighted scoring | Profiles + job requirements | Five components | – | Weighted ranking (not trained) | Score and rank | Precision@5, Recall@5, NDCG@5 | Must |
| MR-15 | Skill profiling and recommendations | Weighted aggregation and rules | App records | Evidence | – | Rule-based (consumes AI outputs) | Profile, recommendations | Correctness tests | Must / Should |

## 8.2 Classification of Components

| Category | Components |
|---|---|
| Deep learning models trained from scratch | LSTM and GRU forecasters, hybrid Bi-LSTM + Attention + MLP, LSTM/GRU/Bi-LSTM baselines, GRU engagement model, LSTM-based DKT, Autoencoder (optional) |
| Traditional machine learning models | Logistic Regression, Random Forest, XGBoost (baselines and SHAP reference) |
| Pretrained models | Sentence-BERT (inference only) |
| Explainability methods | SHAP, Gradient SHAP, Integrated Gradients via Captum, attention visualization (supplementary) |
| Counterfactual optimization | DiCE; constrained gradient-based search as fallback |
| Rule-based algorithms | Eligibility filtering, gap classification thresholds, smoothed topic accuracy, learning recommendation rules, engagement decline flag |
| Weighted ranking algorithm | Placement score (45/25/15/10/5) with tie and shortfall rules |
| Non-AI software features | Authentication, RBAC, imports, question bank, quizzes, drives, approvals, interventions, dashboards, reports |

## 8.3 Training and Inference Rules

- All training runs in notebooks or scripts outside the application; the application only loads approved artifacts (no automatic retraining).
- Every run records dataset version, cutoff, split seed, hyperparameters, metrics and library versions in a model card.
- Inference uses the same transformers (scalers, encoders, vocabularies) saved with the model.
- Default hardware: Google Colab GPU for training; CPU inference in the application.

# 9. Dataset Requirements

## 9.1 Dataset Summary

| Dataset | Official source and link | License / conditions | Size | Format | Supports |
|---|---|---|---|---|---|
| OULAD | The Open University via UCI: https://archive.ics.uci.edu/dataset/349 and https://analyse.kmi.open.ac.uk/open-dataset | CC BY 4.0; cite Kuzilek et al. (2017) | 32,593 student–module records; 10,655,280 VLE interaction rows; 7 CSV files | CSV | MR-01 to MR-06, MR-09 to MR-12 |
| Programming KT (Luogu, Codeforces) | Used by Pan et al. (2024); platforms https://www.luogu.com.cn and https://codeforces.com | Processed datasets not released with the paper (its data statement directs requests to the authors); Codeforces API (https://codeforces.com/apiHelp) subject to its terms | Reported processed subsets: Luogu 2,081 students, 299,168 interactions; Codeforces 1,685 students, 630,724 interactions | Not available | MR-07 (only if obtained legitimately) |
| ASSISTments (alternative benchmark) | https://sites.google.com/site/assistmentsdata/ | Free for research with citation, per dataset page terms | Depends on release; recorded after download | CSV | MR-07 benchmark only |
| ESCO | European Commission: https://esco.ec.europa.eu/en/use-esco/download | Free reuse under the European Commission reuse policy, with attribution | Over 3,000 occupations and about 13,900 skills (verify for the downloaded version) | CSV / JSON | MR-08, FR-GAP, FR-CAREER |
| O*NET (alternative) | https://www.onetcenter.org/database.html | CC BY 4.0 | Approximately 900+ occupations (verify for the downloaded version) | Text / Excel | MR-08 (optional) |
| Stored technical assessment records | Created by the application or imported compatible records | Institutional authorization; anonymized | To be determined | PostgreSQL / CSV | FR-ASMT, MR-07 validation, FR-SKILL |
| Placement requirements and relevance labels | Placement Officer module; expert review | Institutional authorization | To be determined; synthetic demonstration records labelled as such | PostgreSQL / CSV | MR-14 evaluation |

## 9.2 OULAD File Structure and Relationships

| File | Rows | Key columns | Description |
|---|---|---|---|
| courses.csv | 22 | code_module, code_presentation, module_presentation_length | Seven modules and their presentations (e.g., 2013J, 2014B) |
| assessments.csv | 206 | id_assessment, code_module, code_presentation, assessment_type (TMA, CMA, Exam), date, weight | Assessment definitions with due day |
| vle.csv | 6,364 | id_site, code_module, code_presentation, activity_type, week_from, week_to | Online learning materials |
| studentInfo.csv | 32,593 | code_module, code_presentation, id_student, gender, region, highest_education, imd_band, age_band, num_of_prev_attempts, studied_credits, disability, final_result | Demographics and outcome per student–module presentation |
| studentRegistration.csv | 32,593 | code_module, code_presentation, id_student, date_registration, date_unregistration | Registration timing; withdrawal date |
| studentAssessment.csv | 173,912 | id_assessment, id_student, date_submitted, is_banked, score | Submissions and scores |
| studentVle.csv | 10,655,280 | code_module, code_presentation, id_student, id_site, date, sum_click | Daily clicks per material |

Relationships: courses (1) → (N) assessments, vle, studentInfo and studentRegistration by (code_module, code_presentation); studentInfo (1) → (N) studentAssessment through id_student and the module's assessments; studentInfo (1) → (N) studentVle by (code_module, code_presentation, id_student); vle (1) → (N) studentVle by id_site. Dates are days relative to the module start (negative values are before the start).

**Class labels:** Pass 12,361; Fail 7,052; Distinction 3,024; Withdrawn 10,156 (counted from the local copy of studentInfo.csv).

**Preprocessing requirements:** composite key construction; weekly aggregation of studentVle by activity group; exclusion of post-cutoff data; handling of missing scores and IMD band; label mapping (FR-ACAD-004); student-grouped splits.

**Limitations:** UK distance-learning population, not MCA students; clicks measure quantity, not quality, of engagement; no classroom attendance, SGPA, programming responses or placement records; results may not transfer to other institutions without validation.

## 9.3 Programming Knowledge Tracing Data

Pan et al. (2024) evaluated GPPKT on preprocessed Luogu and Codeforces subsets. The paper's data availability statement does not provide a download, so these subsets are treated as not publicly accessible. Options in order of preference: (1) obtain the processed data from the authors with permission; (2) collect public Codeforces submission data through its official API within its terms, mapping problem tags to skills; (3) use ASSISTments to develop and benchmark the DKT architecture only. Features: student, exercise, skill/concept, correctness, order. Labels: correct (1) or incorrect (0). Limitation: competitive-programming or mathematics data do not represent MCA course assessments; application deployment requires FR-DKT-003 validation.

## 9.4 ESCO or O*NET

Used as occupational knowledge bases for skill gap analysis and career matching; neither is a supervised student training dataset. Preprocessing: filter computing-related occupations; keep essential and optional skill relations; clean labels; compute embeddings. Limitation: occupational taxonomies are general and may not match local job descriptions exactly.

## 9.5 Stored Technical Assessment Records

Question-level interactions (student, question, topic tags, correctness, attempt order, response time, timestamp), attempt scores, practical coding scores and verified projects and certifications. Records come from the application or compatible imports under authorization, with anonymized identifiers for any research export.

## 9.6 Placement Requirements and Relevance Records

Company job roles, required skills (mandatory/preferred), eligibility rules and expert-reviewed student–role relevance labels on a 0–3 scale (0 not relevant to 3 highly relevant), assigned by at least two reviewers per pair with disagreements resolved by discussion. If real records are unavailable, clearly labelled synthetic demonstration records are used for functional testing only; ranking metrics computed on synthetic data are reported as demonstrations and are not claimed as real-world accuracy.

# 10. System Architecture

## 10.1 Architecture Overview

EduPredict AI uses a layered, modular architecture (Figure 3). The React.js client communicates with a FastAPI backend over HTTPS using JSON and JWT bearer tokens. The backend contains authentication, domain services, a model-serving layer and a data-access layer. PostgreSQL stores application data; versioned model artifacts are stored on the file system. Model development happens offline in notebooks and produces artifacts that are registered and approved before use. There is no real-time data collection or streaming infrastructure; data enters through authenticated batch imports and in-application assessments.

![Figure 3: System architecture](assets/fig_architecture.png)

## 10.2 Components and Communication

| Component | Responsibility | Communicates with |
|---|---|---|
| React.js frontend | Screens, charts (Recharts), forms, role-based routing, token handling | Backend REST API |
| Auth service | Login, tokens, password hashing, RBAC dependencies | Users and roles tables, audit log |
| Dataset management service | Uploads, validation, versioning, preprocessing jobs | File storage, dataset tables |
| Academic inference service | Forecasting, risk and engagement predictions | Model serving layer, prediction tables |
| Explainability engine | SHAP, Captum and DiCE jobs | Model serving layer, explanation and scenario tables |
| Skill assessment engine | Question bank, attempts, scoring, DKT or fallback estimates, skill profiles | Assessment and skill tables |
| Placement recommendation engine | Drives, eligibility, SBERT matching, weighted ranking, explanations, approvals | Skill, placement and SBERT embeddings |
| Reports and analytics | Aggregations, PDF/CSV export | All read models |
| Background task runner | Long jobs (validation, batch inference, explanations) via FastAPI background tasks or a simple job table polled by a worker process | Services and job status table |

## 10.3 Proposed Repository Structure

```
edupredict-ai/
  backend/app/        api/ (routers), core/ (config, security), models/ (SQLAlchemy),
                      schemas/ (Pydantic), services/ (dataset, academic, xai, assessment,
                      skills, placement, reports), ml/ (loaders, inference wrappers)
  backend/tests/
  frontend/src/       pages/ (by role), components/, api/, hooks/, charts/
  ml/notebooks/       01_eda, 02_preprocessing, 03_baselines, 04_hybrid, 05_xai,
                      06_counterfactuals, 07_dkt, 08_semantic_matching
  ml/artifacts/       <task>/<version>/ model files, transformers, model_card.json
  data/               raw/ (gitignored), processed/ (gitignored), schemas/
  docs/               PRD.md, API.md, evaluation/
```

# 11. Database Requirements

## 11.1 Design Principles

The schema is normalized to third normal form. All tables have surrogate integer or UUID primary keys, created_at and updated_at timestamps, and foreign keys with explicit ON DELETE behaviour (RESTRICT for records with history; CASCADE only for child detail rows). Public research records carry (import_id, external_subject_key) and a NULL student_id; application records carry student_id. A CHECK constraint enforces that exactly one form of identification is present. Records from different imports are never assumed to belong to the same student.

![Figure 4: Entity–relationship diagram](assets/fig_er_diagram.png)

## 11.2 Table Specifications

| Table | Purpose | Important columns | PK | FKs and relationships | Constraints |
|---|---|---|---|---|---|
| roles | Role catalogue | name | role_id | 1:N users | name in four roles |
| users | Login accounts | email, password_hash, status, must_change_pw, last_login | user_id | role_id → roles | unique email |
| departments | Organizational units | name, code | department_id | 1:N students, faculty, courses | unique code |
| students | Application students | register_no, batch, aggregate_pct, active_backlogs, cgpa | student_id | user_id → users; department_id | unique register_no; 0 ≤ pct ≤ 100 |
| faculty | Faculty members | designation | faculty_id | user_id → users; department_id | – |
| courses | Courses and faculty assignment | code, title, semester | course_id | department_id; faculty_id | unique (code, semester) |
| dataset_imports | Import versions | dataset_type, version, checksum, status, row_counts, schema_version | import_id | uploaded_by → users | status enum |
| academic_records | Course outcomes | course_ref, final_result, aggregate, cutoff_meta | record_id | student_id (nullable) → students; import_id | CHECK identification rule |
| assessment_records | Assessment scores | assessment_ref, type, due_day, submitted_day, score, weight | record_id | student_id (nullable); import_id; academic_record_id | 0 ≤ score ≤ 100 |
| learning_activity_records | Weekly activity aggregates | week, activity_type, clicks | activity_id | academic_record_id | clicks ≥ 0 |
| model_versions | Model registry | task, version, artifact_path, card_json, status, threshold | model_version_id | dataset import_id; approved_by | one active per task (partial unique index) |
| academic_predictions | Stored predictions | task, probability, band, predicted_score, cutoff_week | prediction_id | academic_record_id; model_version_id | 0 ≤ probability ≤ 1 |
| prediction_explanations | Attributions | method, feature_attributions (JSONB), week_attributions (JSONB), summary, quality_flags | explanation_id | prediction_id | method enum |
| counterfactual_scenarios | What-if scenarios | changes (JSONB), new_probability, valid, feasible, proximity, sparsity | scenario_id | prediction_id | – |
| technical_subjects | Subjects | code, name | subject_id | 1:N skill_topics | unique code |
| skill_topics | Topics / skills | name, description, prerequisite_ids, embedding | topic_id | subject_id | unique (subject, name) |
| questions | Question bank | stem, options (JSONB), answer, difficulty, version, status | question_id | created_by; topic links via question_topics | difficulty enum |
| question_topics | Question–topic tags | – | (question_id, topic_id) | questions; skill_topics | – |
| assessments | Quizzes | title, time_limit, attempts_allowed, start_at, end_at, status | assessment_id | subject_id; faculty_id | end_at > start_at |
| assessment_questions | Frozen question set | position, question_version | (assessment_id, question_id) | assessments; questions | – |
| assessment_attempts | Attempts | started_at, submitted_at, score | attempt_id | assessment_id; student_id | attempts ≤ allowed |
| student_responses | Interaction log | selected, correct, sequence_no, response_ms | response_id | attempt_id; question_id | correct in {0,1} |
| coding_scores | Practical coding marks | task_title, marks, max_marks, assessed_on | coding_score_id | student_id; topic_id; evaluator_id | 0 ≤ marks ≤ max |
| knowledge_estimates | Topic estimates | probability, method (dkt, smoothed), evidence_count, estimated_at | estimate_id | student_id; topic_id; model_version_id (nullable) | 0–1 |
| student_skills | Skill profile | proficiency (nullable), level, status, evidence_count, last_evidence_at | student_skill_id | student_id; topic_id | unique (student, topic) |
| skill_evidence | Provenance | evidence_type, source_id, contribution, evidence_date | evidence_id | student_skill_id | type enum |
| projects | Student projects | title, description, link, status, reject_reason | project_id | student_id; verified_by → faculty | status enum |
| project_topics | Project tags | – | (project_id, topic_id) | projects; skill_topics | – |
| certifications | Certifications | name, issuer, issued_on, credential_url, status | certification_id | student_id; verified_by | status enum |
| career_roles | Occupations | title, source (esco/onet), source_code, description | career_role_id | 1:N occupational_skills | unique (source, code) |
| occupational_skills | Role skills | label, relation (essential/optional), embedding | occ_skill_id | career_role_id | – |
| companies | Recruiters | name, sector, website | company_id | 1:N placement_drives | unique name |
| placement_drives | Drives | title, drive_date, deadline, target_batch, status | drive_id | company_id; created_by | deadline < drive_date |
| job_roles | Roles in a drive | title, description, openings | job_role_id | drive_id | openings ≥ 1 |
| job_skill_requirements | Required skills | skill_label, mapped_topic_id, similarity, mandatory | requirement_id | job_role_id; topic_id | – |
| eligibility_criteria | Rules | min_aggregate, min_10th, min_12th, max_backlogs, batches | criteria_id | job_role_id | ranges 0–100 |
| ranking_weights | Weight sets | w_t, w_c, w_p, w_a, w_v, reason, active | weight_set_id | job_role_id; set_by | sum = 1; each ≤ 0.6; w_t ≥ 0.25 |
| placement_recommendations | Ranked results | rank, total_score, list_type (top5, partial), tie_flag, run_id | rec_id | job_role_id; student_id; weight_set_id | – |
| ranking_contributions | Component details | component, raw_value, weight, contribution, details (JSONB) | contribution_id | rec_id | – |
| approved_shortlists | Final lists | approved_at, snapshot (JSONB) | shortlist_id | job_role_id; approved_by | one approved per role run |
| shortlist_members | Members and changes | change_type (kept, added, removed), reason | (shortlist_id, student_id) | approved_shortlists; students | reason required if changed |
| placement_outcomes | Outcomes | outcome, recorded_at | outcome_id | shortlist_id; student_id | enum |
| learning_resources | Resource catalogue | title, type, url, level | resource_id | topic tags via resource_topics | valid URL |
| learning_recommendations | Recommendations | item_type, reason, trigger_type, trigger_id, status, week | recommendation_id | student_id; resource_id | – |
| faculty_interventions | Cases and activities | concern, status, outcome, notes (JSONB), activities (child table intervention_activities) | intervention_id | student_id; faculty_id; prediction_id | one open per student/course |
| correction_requests | Profile corrections | item_ref, description, status, resolution | request_id | student_id; handled_by | – |
| audit_logs | Audit trail | action, entity, entity_id, outcome, ip, at | audit_id | user_id | append-only |

# 12. API Requirements

## 12.1 Conventions

Base path /api/v1. JSON bodies; JWT bearer token on all endpoints except login and refresh. Pagination with page and size (default 20, maximum 100). Errors use:

```
{ "error": { "code": "VALIDATION_ERROR", "message": "weights must sum to 100",
             "details": [{"field": "w_t", "issue": "..."}], "reference_id": "a1b2c3" } }
```

Common codes: 400 bad request, 401 unauthenticated, 403 forbidden, 404 not found, 409 conflict, 413 file too large, 422 validation error, 423 locked, 429 rate limited, 500 server error, 503 model unavailable.

## 12.2 Endpoint Catalogue

| Method | Path | Purpose | Roles | Key request | Response |
|---|---|---|---|---|---|
| POST | /auth/login | Login | Public | email, password | tokens, user |
| POST | /auth/refresh | New access token | Public (refresh token) | refresh_token | access_token |
| POST | /auth/logout | Revoke refresh token | All | refresh_token | 204 |
| POST | /auth/change-password | Change password | All | current, new | 204 |
| GET | /users | List users | HOD | role, status, q | paged users |
| POST | /users | Create user | HOD | user fields | user |
| POST | /users/import | Bulk create | HOD | CSV | import report |
| PATCH | /users/{id} | Update / deactivate | HOD | fields, status | user |
| POST | /users/{id}/reset-password | Reset | HOD | – | temporary password notice |
| POST | /datasets/imports | Upload dataset | Faculty, HOD | type, files | import_id, status |
| GET | /datasets/imports/{id} | Status and report | Faculty, HOD | – | status, quality report |
| POST | /datasets/imports/{id}/activate | Activate version | HOD | – | version |
| POST | /datasets/processed | Run preprocessing | HOD | import_id, cutoff_week, seed | job_id |
| GET | /models | List model versions | Faculty, HOD | task | versions |
| POST | /models/{id}/activate | Approve model | HOD | – | version |
| POST | /predictions/risk/batch | Batch risk inference | Faculty, HOD | import_id or record_ids | job_id |
| GET | /predictions/risk | List predictions | Faculty, HOD | course, band, page | paged predictions |
| GET | /students/{id}/predictions | Student predictions | Student (own), Faculty, HOD | – | risk and forecasts |
| GET | /predictions/{id}/forecast | Score forecast | Student (own), Faculty | – | forecast, trend |
| GET | /predictions/{id}/engagement | Engagement forecast | Faculty | horizon | series |
| GET | /predictions/{id}/explanation | Local explanation | Student (own), Faculty, HOD | method | attributions, weeks, summary |
| GET | /models/{id}/global-importance | Global importance | Faculty, HOD | – | ranked features |
| POST | /predictions/{id}/counterfactuals | Generate scenarios | Student (own), Faculty | max_scenarios | scenarios |
| GET | /predictions/{id}/counterfactuals | List scenarios | Student (own), Faculty | – | scenarios |
| GET/POST | /subjects, /subjects/{id}/topics | Subjects and topics | Faculty, HOD (write); all (read) | – | lists |
| GET/POST/PUT | /questions | Question bank | Faculty | filters / question | questions |
| POST | /questions/import | Bulk questions | Faculty | CSV | report |
| POST | /assessments | Create assessment | Faculty | assessment fields | assessment |
| POST | /assessments/{id}/publish | Publish | Faculty | – | status |
| POST | /assessments/{id}/attempts | Start attempt | Student | – | attempt, questions |
| PUT | /attempts/{id}/responses | Autosave answers | Student | responses | 204 |
| POST | /attempts/{id}/submit | Submit | Student | – | score, topic breakdown |
| GET | /assessments/{id}/report | Results report | Faculty | – | distributions |
| POST | /coding-scores | Enter coding scores | Faculty | rows | created |
| GET | /students/{id}/knowledge | Topic estimates | Student (own), Faculty | subject | estimates with method |
| GET | /students/{id}/skills | Skill profile | Student (own), Faculty, PO | – | skills with evidence |
| POST | /students/{id}/projects | Submit project | Student | project | project |
| POST | /students/{id}/certifications | Submit certification | Student | certification | certification |
| POST | /evidence/{type}/{id}/verify | Verify or reject | Faculty, HOD | decision, reason | item |
| POST | /correction-requests | Request correction | Student | item_ref, description | request |
| GET | /careers | Career roles | All | q | roles |
| GET | /students/{id}/skill-gaps | Gap report | Student (own), Faculty, HOD | career_role_id or job_role_id | categories |
| GET | /students/{id}/career-recommendations | Careers | Student (own), Faculty | top_k | roles |
| POST/GET | /companies | Companies | PO | company | company |
| POST/GET/PATCH | /drives | Drives | PO (write); Student (open drives) | drive | drive |
| POST | /drives/{id}/roles | Add job role | PO | role, skills, eligibility | role |
| PUT | /roles/{id}/weights | Configure weights | PO | weights, reason | weight set |
| POST | /roles/{id}/eligibility/run | Eligibility filter | PO | – | eligible, ineligible, unknown |
| POST | /roles/{id}/rankings | Generate ranking | PO | – | run_id, top5, partial, notes |
| GET | /rankings/{run_id}/students/{sid}/explanation | Ranking explanation | PO; Student (own) | – | contributions |
| POST | /roles/{id}/shortlist/approve | Approve shortlist | PO | members, changes with reasons | shortlist |
| GET | /roles/{id}/shortlist/export | Export | PO | format | file |
| POST | /shortlists/{id}/outcomes | Record outcomes | PO | outcomes | 204 |
| GET | /students/{id}/learning-recommendations | Recommendations | Student (own), Faculty | – | items with reasons |
| PATCH | /learning-recommendations/{id} | Update status | Student | status | item |
| POST/GET | /interventions | Cases | Faculty (write); HOD (read) | case | case |
| POST | /interventions/{id}/activities | Assign activity | Faculty | activity | activity |
| PATCH | /interventions/{id} | Notes or close | Faculty | notes, status, outcome | case |
| GET | /analytics/department | Department analytics | HOD | batch, class | aggregates |
| GET | /analytics/skill-gaps | Department gaps | HOD | batch, role | ranked gaps |
| GET | /analytics/placement-readiness | Readiness | HOD, PO | batch, role | aggregates |
| GET | /reports/{type} | Export report | Faculty, HOD, PO | filters, format | file |
| GET | /jobs/{id} | Background job status | Requesting user | – | status, progress, result link |

## 12.3 Representative Examples

**Risk prediction with explanation (GET /api/v1/predictions/8421/explanation)**

```
{ "prediction_id": 8421, "probability": 0.71, "band": "High", "threshold": 0.42,
  "cutoff_week": 12, "model_version": "risk-hybrid-1.2.0",
  "method": "integrated_gradients",
  "top_features": [
    {"feature": "weekly_activity_weeks_5_7", "direction": "increases_risk", "value": 0.18},
    {"feature": "late_submissions_count", "direction": "increases_risk", "value": 0.11},
    {"feature": "mean_assessment_score", "direction": "reduces_risk", "value": -0.07}],
  "important_weeks": [6, 5, 7],
  "summary": "Low activity in weeks 5-7 and late submissions increased predicted risk.",
  "note": "Explains the model's prediction; it does not establish cause." }
```

**Counterfactual generation (POST /api/v1/predictions/8421/counterfactuals)** request {"max_scenarios": 3}; response:

```
{ "original_probability": 0.71, "scenarios": [
   { "scenario_id": 77, "new_probability": 0.36, "valid": true, "feasible": true,
     "changes": [
       {"feature": "planned_weekly_activity", "from": 12, "to": 35},
       {"feature": "remaining_assessments_on_time", "from": 0, "to": 2}],
     "sparsity": 2 } ],
  "immutable_features_protected": true }
```

**Placement ranking (POST /api/v1/roles/31/rankings)** response:

```
{ "run_id": "r-2026-12-15-031", "eligible_count": 18, "weights":
  {"technical": 0.45, "coding": 0.25, "projects": 0.15, "academic": 0.10, "certifications": 0.05},
  "top5": [ {"rank": 1, "student_id": 1043, "score": 82.4,
     "contributions": {"technical": 37.8, "coding": 21.0, "projects": 13.5,
                       "academic": 7.6, "certifications": 2.5},
     "missing_skills": ["Docker"], "tie": false } ],
  "partial_match_count": 4, "shortfall": null,
  "notice": "Advisory ranking. Scores indicate profile-role compatibility, not offer probability." }
```

# 13. UI/UX Requirements

## 13.1 Design Principles

Modern, clean analytics design with a neutral background, one primary accent colour and accessible status colours that are never the only signal (icons and labels accompany colour). Layout: left navigation, top bar with user menu, responsive content grid (desktop ≥ 1280 px, tablet 768–1279 px, mobile < 768 px with collapsible navigation). Every AI output shows the model version, data cutoff, a short explanation and a "how to read this" tooltip. Common states: skeleton loaders while loading; empty states with a reason and a next action; error states with a message, retry button and reference ID; success toasts after saves. Accessibility target: WCAG 2.1 AA (contrast, keyboard navigation, labelled form controls, chart data available as tables).

## 13.2 Navigation Structures

| Role | Navigation menu |
|---|---|
| Student | Dashboard · My Academics (Predictions, Explanations, What-If) · Assessments · Skill Profile · Skill Gaps and Careers · Learning Plan · Placements · Requests · Account |
| Faculty | Dashboard · At-Risk Students · Imports · Assessments (Subjects, Question Bank, Assessments, Reports, Coding Scores) · Verifications · Interventions · Reports · Account |
| HOD | Dashboard · Department Analytics · Skill Gaps · Interventions · Placement Readiness · Datasets and Models · Users · Reports · Account |
| Placement Officer | Dashboard · Companies · Drives · Rankings and Approvals · Shortlists and Outcomes · Reports · Account |

## 13.3 Screen Inventory

| # | Screen | Roles | Purpose and main components | Inputs, buttons and actions | Specific states |
|---|---|---|---|---|---|
| S01 | Login | All | Brand, login form | Email, password; Login; Forgot password note | Locked-account message |
| S02 | Change password | All | Policy hints | Current, new, confirm; Save | Weak-password errors inline |
| S03 | Student dashboard | Student | Risk cards per course, forecast card, top skills, gap count, activities, open drives | Card links | Empty: "No predictions yet" |
| S04 | Prediction detail | Student, Faculty | Probability gauge, band, cutoff, forecast chart, trend | Course selector; View explanation; What-if | Model unavailable banner |
| S05 | Explanation view | Student, Faculty, HOD | Contribution bar chart, week chart, summary text, attention panel (collapsed) | Method toggle (IG / Gradient SHAP) | "Explanation being generated" |
| S06 | What-if scenarios | Student, Faculty | Original vs scenario table, probability change | Generate; Add to learning plan | "No feasible scenario" with closest attempt |
| S07 | Assessment list | Student | Available and completed quizzes | Start; View result | Empty: no published assessments |
| S08 | Quiz attempt | Student | Question panel, navigator, timer, autosave indicator | Select options; Next; Submit | Reconnect restore message |
| S09 | Assessment result | Student | Score, topic breakdown chart | Review answers (if allowed) | Result not released |
| S10 | Skill profile | Student, Faculty, PO | Topic table with level, method, evidence count; radar chart; evidence drawer | Add project; Add certification; Request correction | Insufficient-evidence badges |
| S11 | Skill gaps and careers | Student | Role selector, four-category gap table, career cards with compatibility | Choose role; Build roadmap | "Complete more assessments" |
| S12 | Learning plan | Student | Weekly roadmap, recommendations with reasons | Mark done; Change weekly hours | Empty: no recommendations |
| S13 | Placement opportunities | Student | Open drives, eligibility status per role, own ranking explanation if recommended | View details | Not eligible reasons listed |
| S14 | Faculty dashboard | Faculty | Risk band summary, at-risk table, pending verifications, open cases | Filters; Search; Open explanation; Open case | Empty course |
| S15 | Dataset import | Faculty, HOD | Type selector, file drop zone, history table | Upload; View report | Validation errors table |
| S16 | Import report | Faculty, HOD | Schema, missing values, duplicates, class distribution | Activate (HOD); Drop duplicates; Cancel | Rejected status reason |
| S17 | Subjects and topics | Faculty, HOD | Tree view | Add, edit, archive | Duplicate name error |
| S18 | Question bank | Faculty | Table with filters, editor modal | Add; Import CSV; Edit; Archive | Row-level import errors |
| S19 | Assessment builder | Faculty | Details form, question picker or rules | Save draft; Publish | Not enough questions |
| S20 | Assessment report | Faculty | Score histogram, item difficulty, topic accuracy | Export CSV | No attempts |
| S21 | Coding scores | Faculty | Entry grid, CSV import | Save; Import | Invalid marks |
| S22 | Verification queue | Faculty, HOD | Pending projects and certifications | Verify; Reject with reason | Empty queue |
| S23 | Interventions | Faculty, HOD | Case list, case detail with activities and progress timeline | Open case; Assign activity; Add note; Close | One-open-case conflict |
| S24 | HOD dashboard | HOD | Risk distribution by class, class comparison, topic heatmap, intervention funnel, readiness | Filters; Export | Small-group suppression note |
| S25 | Department skill gaps | HOD | Ranked gap table and chart, suggested workshops | Batch and role filters; Export | – |
| S26 | Datasets and models | HOD | Versions, model cards, metrics, DKT gate status | Activate model; Rollback | Activation confirmation |
| S27 | User management | HOD | User table | Create; Import; Deactivate; Reset password | Duplicate errors |
| S28 | Placement dashboard | PO | Drive status cards, pending approvals | Go to drive | – |
| S29 | Companies and drives | PO | Company list, drive form, status stepper | Create; Edit; Open drive | Deadline validation |
| S30 | Job role editor | PO | Skills with mandatory toggle and mapping similarity, eligibility form, weight sliders with sum indicator | Save; Reset to baseline weights | Weight-sum error |
| S31 | Ranking and review | PO | Eligible/ineligible/unknown tabs, Top 5 table, partial-match list, tie and shortfall notes, explanation drawer | Run eligibility; Generate ranking; Add/remove with reason; Approve | Shortfall banner |
| S32 | Shortlists and outcomes | PO | Approved lists, export, outcome entry | Export; Record outcomes | – |
| S33 | Reports | Faculty, HOD, PO | Report type list and filters | Generate PDF/CSV | Generation failure |
| S34 | Correction requests | Student, Faculty | Request list and detail | Submit; Resolve; Decline | – |

# 14. User Stories

| ID | User story | Acceptance criteria (Given–When–Then) |
|---|---|---|
| US-01 | As a student, I want to log in securely, so that only I can see my academic information. | Given an active account, when I enter correct credentials, then my student dashboard opens; when I enter wrong credentials five times, then the account is locked for 15 minutes. |
| US-02 | As a student, I want to see my predicted risk for each course, so that I can act before results are published. | Given an active risk model and my records, when I open the dashboard, then each course shows a band, probability and the data cutoff week. |
| US-03 | As a student, I want to know why I was predicted at risk, so that I understand what is affecting my performance. | Given a High risk prediction, when I open the explanation, then I see the top factors with direction and the most influential weeks in plain language. |
| US-04 | As a student, I want to explore what-if scenarios, so that I know which realistic changes could reduce my risk. | Given a Moderate or High risk prediction, when I request scenarios, then I receive up to three valid scenarios that change only future, actionable behaviour. |
| US-05 | As a student, I want to see my predicted next assessment score, so that I can prepare accordingly. | Given at least two scored assessments, when I open the prediction detail, then the forecast and trend are shown with the model version. |
| US-06 | As a student, I want to attempt technical quizzes, so that my skills are assessed objectively. | Given a published quiz within its window, when I submit answers, then my score and topic breakdown are stored and shown when released. |
| US-07 | As a student, I want to view topic-wise knowledge estimates, so that I know which topics need practice. | Given stored responses, when I open my skill profile, then each topic shows an estimate, the method used and the evidence count, or "insufficient evidence". |
| US-08 | As a student, I want to see missing skills for a target role, so that I can plan my preparation. | Given a selected career role, when I open skill gaps, then skills are grouped as matching, partial, missing and insufficient evidence. |
| US-09 | As a student, I want personalized learning recommendations, so that I study what matters most. | Given identified gaps or risk factors, when I open my learning plan, then each item shows the reason it was recommended. |
| US-10 | As a student, I want to request correction of wrong profile data, so that decisions about me are based on accurate information. | Given an inaccurate entry, when I submit a correction request, then it is routed to my faculty and I can track its status and outcome. |
| US-11 | As a student, I want to see open placement drives and my eligibility, so that I know where I can apply. | Given open drives, when I view placements, then each role shows whether I am eligible and the reason if not. |
| US-12 | As a faculty member, I want to import assessment and activity records, so that predictions use current data. | Given a correctly formatted file set, when I upload it, then I receive a validation report and the import can be activated. |
| US-13 | As a faculty member, I want a list of at-risk students with explanations, so that I can prioritize support. | Given predictions for my courses, when I filter by High risk, then I see a sorted list with a link to each explanation. |
| US-14 | As a faculty member, I want to create skill-tagged quizzes, so that assessments produce topic-level evidence. | Given a question bank, when I publish a quiz, then every question carries at least one topic tag and responses are logged per question. |
| US-15 | As a faculty member, I want to verify projects and certifications, so that only genuine evidence affects profiles and rankings. | Given a submitted project, when I verify or reject it with a reason, then only verified items count as evidence. |
| US-16 | As a faculty member, I want to open and track intervention cases, so that support is documented and followed up. | Given a High risk student, when I open a case and assign an activity, then the student sees the activity and later records appear in the case timeline. |
| US-17 | As a faculty member, I want to see topic-wise weaknesses of my class, so that I can adjust teaching. | Given completed assessments, when I open the assessment report, then topic accuracy and item difficulty are displayed. |
| US-18 | As an HOD, I want the department risk distribution by class, so that I can allocate support resources. | Given predictions, when I open the HOD dashboard, then risk bands are shown by class and course with filters. |
| US-19 | As an HOD, I want the most common skill gaps, so that I can plan workshops. | Given gap reports, when I select a batch and target role, then the top gaps with the percentage of affected students are listed. |
| US-20 | As an HOD, I want to approve model versions, so that only validated models produce predictions. | Given a registered model with a complete model card, when I activate it, then it serves new predictions and the previous version is retained. |
| US-21 | As an HOD, I want to manage department accounts, so that only authorized people access the system. | Given a deactivated account, when that user attempts to log in, then access is refused. |
| US-22 | As a placement officer, I want to create a drive with job roles and eligibility criteria, so that matching follows company requirements. | Given company details, when I save a role with required skills and criteria, then the role is stored and mapped skills show their similarity. |
| US-23 | As a placement officer, I want to see up to five recommended students per role, so that shortlisting is faster. | Given eligible students, when I generate rankings, then at most five qualified students are listed, with notes for ties and shortfalls. |
| US-24 | As a placement officer, I want to see why each student was ranked, so that I can justify the shortlist. | Given a recommendation, when I open its explanation, then component contributions summing to the score, matched skills, missing skills and evidence are shown. |
| US-25 | As a placement officer, I want to adjust ranking weights within limits, so that rankings reflect role priorities. | Given the weight editor, when weights do not sum to 100% or exceed limits, then saving is refused with the rule shown; valid changes are audited. |
| US-26 | As a placement officer, I want to approve or revise the shortlist, so that final decisions remain human. | Given recommendations, when I remove or add a student, then a reason is required and the approved list is stored with a snapshot. |
| US-27 | As a placement officer, I want to export approved shortlists, so that I can share them with companies. | Given an approved shortlist, when I export it, then the file matches the approved list. |
| US-28 | As a student, I want to see my own ranking explanation when recommended, so that the process is transparent to me. | Given I am in a Top 5 list, when I open the drive, then I can view my component contributions but not other students' data. |

# 15. End-to-End Workflows

## 15.1 Workflow A: Academic Intelligence

![Workflow A](assets/fig_workflow_a.png)

**Example:** Dr. Ravi imports OULAD-format files for the course "BBB-2014J" (used here as a demonstration course). The import report shows 0 missing columns and 1.2% missing scores. The HOD activates the version and runs preprocessing with cutoff week 12. Batch inference predicts a probability of 0.71 (High) for demonstration record R-17. Integrated Gradients shows low activity in weeks 5–7 and two late submissions as the main contributors. DiCE returns a valid scenario with on-time submission of the remaining two assessments and higher weekly activity (new probability 0.36). The scenario becomes a learning recommendation. (Values are illustrative and not experimental results.)

## 15.2 Workflow B: Skill Intelligence

![Workflow B](assets/fig_workflow_b.png)

**Example:** Fictional student Aisha completes two Python and one DBMS quiz (42 responses). DKT is not yet validated for DBMS, so smoothed topic accuracy is used: "SQL joins" 0.82 (11 responses), "Normalization" insufficient evidence (3 responses). For the role "Data Analyst", SQL is matching, Statistics is partial (0.55) and Power BI is missing. The learning plan prioritizes the Normalization practice set and a Statistics resource.

## 15.3 Workflow C: Placement Intelligence

![Workflow C](assets/fig_workflow_c.png)

**Example:** Mr. Arun creates a drive for the fictional company "Nimbus Analytics" with the role "Junior ML Engineer" (mandatory: Python, Machine Learning; preferred: SQL, Deep Learning; minimum aggregate 60%, no active backlogs). Of 46 final-year students, 18 are eligible. Four do not demonstrate Machine Learning and appear in the partial-match list. The ranking shows five students; student S-1043 scores 82.4 (technical 37.8, coding 21.0, projects 13.5, academic 7.6, certifications 2.5). Ranks 5 and 6 are tied after tie-breakers, so the tie is disclosed. Mr. Arun reviews both, keeps rank 5 with the reason "stronger coding evidence for role", approves and exports the list.

## 15.4 Workflow D: Faculty Intervention

![Workflow D](assets/fig_workflow_d.png)

**Example:** Dr. Ravi opens a case for a High risk student, records "low engagement after week 5", assigns a worksheet and a short quiz due in ten days, then reviews the quiz result and the next imported records. The predicted band changes to Moderate; he closes the case with outcome "improved".

## 15.5 Workflow E: Department Decision Support

![Workflow E](assets/fig_workflow_e.png)

**Example:** Dr. Meera filters the final-year batch for the role "Software Developer". The most common gaps are "Data Structures: Trees" (61% partial or missing) and "Web Development: REST APIs" (48%). She schedules two workshops and exports the department report.

# 16. Non-Functional Requirements

All values are proposed targets to be verified during testing on the development configuration (one CPU server or laptop, PostgreSQL, up to 500 students); they are not measured results.

| ID | Category | Requirement | Proposed target / verification |
|---|---|---|---|
| NFR-01 | Performance | Dashboard data endpoints respond quickly | p95 ≤ 2 s with 500 students and 50 concurrent users (load test) |
| NFR-02 | Performance | Single risk prediction with explanation | ≤ 5 s on CPU; counterfactuals ≤ 60 s |
| NFR-03 | Performance | Batch inference | 10,000 records ≤ 10 min as background job with progress |
| NFR-04 | Performance | Placement ranking for one role | ≤ 10 s for 500 eligible students |
| NFR-05 | Security | Password hashing | bcrypt cost ≥ 12; no plain-text passwords in logs or database |
| NFR-06 | Security | Authorization | Server-side RBAC and scope checks on every endpoint; permission test suite passes |
| NFR-07 | Security | Input validation | Pydantic schemas for all inputs; file type and size limits; parameterized queries |
| NFR-08 | Security | Configuration | Secrets in environment variables; .env excluded from version control; separate dev and demo configurations |
| NFR-09 | Security | Transport and sessions | HTTPS in deployment; access token 30 min; refresh token 8 h; idle logout 30 min |
| NFR-10 | Privacy | Data minimization and anonymization | Research exports use pseudonymous IDs; no personal data in model artifacts or logs |
| NFR-11 | Privacy | Restricted access | Students see only their own records; aggregates under 5 students suppressed |
| NFR-12 | Privacy | Profile correction | Correction requests answered with a recorded outcome |
| NFR-13 | Responsible AI | Human oversight | No automatic adverse action; placement shortlists require approval; predictions labelled advisory |
| NFR-14 | Reliability | Availability during demonstrations | Service restarts automatically; health endpoint; failed jobs retry once and are reported |
| NFR-15 | Data integrity | Constraints | Foreign keys, CHECK constraints and transactions for multi-table writes |
| NFR-16 | Reproducibility | Experiments | Fixed seeds, versioned datasets and configurations; results regenerated from logs |
| NFR-17 | Model versioning | Traceability | Every prediction and ranking references model, dataset and weight versions |
| NFR-18 | Maintainability | Code quality | Modular services; type hints; linting (ruff, ESLint); backend test coverage ≥ 70% for services |
| NFR-19 | Scalability | Growth | Stateless API instances; database indexes on foreign keys and filter columns; pagination everywhere |
| NFR-20 | Accessibility | Standards | WCAG 2.1 AA checks with an automated tool plus keyboard-only walkthrough |
| NFR-21 | Usability | Learnability | UAT participants complete core tasks without assistance; SUS questionnaire score reported |
| NFR-22 | Error handling | Consistency | Standard error format with reference ID; no stack traces exposed to clients |
| NFR-23 | Backup and recovery | Data protection | Daily pg_dump backup retained 7 days; restore tested once before final demonstration |
| NFR-24 | Auditability | Logging | Logins, permission failures, imports, model activation, weight changes, approvals and verifications logged with user and time |

# 17. Model Evaluation Requirements

## 17.1 Evaluation Protocol

- Student-grouped training, validation and test splits (FR-DATA-006); the test set is used once per final model.
- Prediction-time cutoffs at weeks 4, 8, 12, 16 and 20 to show how early prediction is possible.
- Class imbalance handled with class-weighted loss; threshold selected on validation data; SMOTE (if used) applied only to training data.
- Same splits, features and cutoffs for all baselines; three random seeds with mean and standard deviation.
- Leakage checks: automated test that no feature uses data after the cutoff and no student appears in two splits.
- Fairness analysis by gender, age band, disability and IMD band (recall and false positive rate per group) on OULAD, reported descriptively; institutional data used only with authorization.
- All results reported from experiment logs; no values are assumed in advance.

## 17.2 Academic Classification

Accuracy, Precision, Recall, F1-score (for the Fail class and weighted), ROC-AUC, PR-AUC, confusion matrix, and calibration (reliability diagram and Brier score). Recall of the Fail class is the primary operational metric; PR-AUC is the primary model-selection metric under class imbalance.

## 17.3 Academic Forecasting

MAE and RMSE on the 0–100 scale, compared with last-score and running-mean baselines.

## 17.4 Knowledge Tracing

ROC-AUC, accuracy and binary cross-entropy for next-response prediction on the benchmark test split and, if available, on validated application data.

## 17.5 Placement Recommendation

Precision@5, Recall@5 and NDCG@5 against expert relevance labels (Section 9.6), compared with simple baselines (academic score only; unweighted skill overlap). These metrics require suitable expert-reviewed labels; without them only functional correctness is tested.

## 17.6 Explainability and Counterfactuals

| Aspect | Metric |
|---|---|
| Explanation consistency | Top-5 feature agreement and Spearman rank correlation between Gradient SHAP and Integrated Gradients |
| Faithfulness | Deletion test: probability drop when top-k features are replaced by baseline values, compared with random features |
| Attribution stability | Mean change in attribution under small Gaussian noise on inputs |
| Counterfactual validity | Share of scenarios whose re-scored probability is below the threshold |
| Proximity | Mean normalized distance between original and counterfactual actionable features |
| Sparsity | Mean number of changed features |
| Feasibility | Share of scenarios within permitted ranges and plausibility bounds |

# 18. MVP Definition

## 18.1 MVP Scope (completed within 16 weeks)

1. OULAD preprocessing with grouped splits and cutoffs.
2. Hybrid academic risk prediction with baselines and ablation.
3. Academic assessment score forecasting (LSTM and GRU).
4. Explainable AI (Gradient SHAP, Integrated Gradients, SHAP for XGBoost).
5. Counterfactual academic recommendations (DiCE with constraints).
6. Technical assessment management and assessment-based skill profiling (smoothed topic accuracy where DKT is not validated).
7. Semantic skill matching with Sentence-BERT and a curated ESCO subset.
8. Placement eligibility filtering.
9. Top 5 role-specific ranking with tie and shortfall handling.
10. Explainable ranking and officer approval.
11. Four role-based dashboards with authentication and RBAC.

## 18.2 Research Workstream

LSTM-based DKT is developed and evaluated on a benchmark in parallel. Application integration of DKT estimates is enabled only after the domain validation gate (FR-DKT-003).

## 18.3 Postponable Modules

Engagement forecasting, learning roadmaps, intervention tracking, department skill-gap analytics, report export, Autoencoder anomaly detection, adaptive questions, learning-to-rank and email notifications can be postponed without affecting the primary research contribution.

# 19. Development Roadmap

![Figure 5: 16-week development roadmap](assets/fig_roadmap.png)

| Week | Phase | Development tasks | Research tasks | Deliverables | Dependencies | Testing | Completion criteria |
|---|---|---|---|---|---|---|---|
| 1 | P1 | Repository, project skeleton, CI lint | Re-read R1–R5; finalize metrics and protocol | PRD baseline, experiment plan | Proposal | – | Plan approved by guide |
| 2 | P2 | Data loaders, schema definitions | OULAD EDA, label distribution | EDA notebook | Week 1 | Schema tests | Seven files load and validate |
| 3 | P2, P3 | Weekly sequence builder, cutoff logic, grouped split | LR, RF, XGBoost baselines | Processed datasets v1 | Week 2 | Leakage tests TC-07, TC-08 | Baselines at all cutoffs |
| 4 | P3, P4 | MLP baseline; training utilities | LSTM, GRU baselines; forecasting dataset | Baseline report | Week 3 | Reproducibility check | Baseline table complete |
| 5 | P4, P10 | Database schema v1, auth module | Hybrid model implementation | Hybrid v0; DB migration | Week 4 | Auth tests TC-01–05 | Hybrid trains end to end |
| 6 | P4, P5 | Model registry and artifact export | Tuning, ablations, Bi-LSTM without attention | Hybrid v1, ablation table | Week 5 | Seed reruns | Model card produced |
| 7 | P5, P6 | Inference service, prediction API | IG, Gradient SHAP, SHAP; quality checks | Explanation module | Week 6 | TC-11–14 | Explanations stored for test set |
| 8 | P6, P7 | Counterfactual API; subjects, topics, question bank | DiCE constraints; DKT data acquisition | CF module; question bank | Week 7 | TC-15, TC-16 | Valid scenarios for sample cases |
| 9 | P7, P8, P11 | Assessments and attempts; frontend shell and login | DKT training on benchmark | Quiz flow; DKT benchmark report | Week 8 | TC-17, TC-27 | Quiz attempts logged |
| 10 | P8, P9, P11 | Skill profiles, ESCO import, SBERT matching | Matching threshold calibration | Skill and gap APIs | Week 9 | TC-18, TC-19 | Gap report works |
| 11 | P9, P11 | Drives, eligibility, ranking, explanations, approval | Relevance label protocol | Placement APIs | Week 10 | TC-20–26 | Ranking fixture passes |
| 12 | P10, P11 | Student and faculty dashboards; remaining APIs | Fairness analysis | Two dashboards | Week 11 | API tests | All Must APIs implemented |
| 13 | P11, P12 | HOD and placement dashboards; reports | Final evaluation runs | Four dashboards | Week 12 | UI state tests TC-29 | All screens reachable |
| 14 | P12 | Integration, bug fixing, seed demo data (labelled) | Evaluation write-up | Integrated build | Week 13 | Integration and permission suites | No critical defects |
| 15 | P12 | UAT, documentation, deployment guide | Results chapter | UAT report, user guide | Week 14 | UAT TC-31 | UAT tasks completed |
| 16 | Buffer | Contingency for data or model delays; final demo | Final review | Final release and report | Week 15 | Regression run | Success criteria met (Section 22) |

# 20. Testing Strategy

## 20.1 Test Levels

| Level | Scope and tools |
|---|---|
| Unit testing | pytest for services, preprocessing, scoring and rules; Vitest/React Testing Library for components |
| API testing | pytest with FastAPI TestClient; contract checks against Pydantic schemas |
| Integration testing | Import → preprocessing → inference → explanation; drive → ranking → approval, on a test database |
| Database testing | Migration tests, constraint violations, cascade behaviour |
| Authentication and permission testing | Role matrix tests for every endpoint group |
| Dataset validation testing | Fixture files with missing columns, wrong types, duplicates |
| Model inference testing | Golden-file tests with fixed inputs and saved outputs (tolerance 1e-4) |
| Explainability testing | Completeness, cutoff and dictionary checks |
| Counterfactual testing | Immutable and historical feature protection, validity re-scoring |
| Ranking correctness testing | Hand-computed fixtures for scores, ties, shortfalls and mandatory skills |
| User acceptance testing | Task-based sessions with at least two participants per role (students and staff volunteers) |

## 20.2 Test Cases

| ID | Module | Scenario | Input | Expected result | Priority |
|---|---|---|---|---|---|
| TC-01 | Auth | Valid login | Correct email and password | 200; tokens; role dashboard | High |
| TC-02 | Auth | Invalid login and lockout | Wrong password ×5 | 401 each; 423 on sixth; events logged | High |
| TC-03 | RBAC | Student reads another student's prediction | Student token, other ID | 403; audit entry | High |
| TC-04 | RBAC | Faculty calls ranking endpoint | Faculty token | 403 | High |
| TC-05 | Security | Password storage and token tampering | Inspect DB; altered JWT | bcrypt hash only; 401 | High |
| TC-06 | Data | Missing required column | studentInfo without final_result | Rejected; column named | High |
| TC-07 | Data | Post-cutoff leakage | Cutoff week 8 | No feature uses day > 56; test passes | High |
| TC-08 | Data | Grouped split overlap | Processed dataset | Zero shared id_student | High |
| TC-09 | Data | Duplicate detection | File with duplicate keys | Reported; approval blocked until resolved | Medium |
| TC-10 | Data | Mapping public records to students | Request linking OULAD key to student | 422 | High |
| TC-11 | Inference | Schema mismatch | Record missing a feature | 422; no prediction stored | High |
| TC-12 | Inference | Batch inference metadata | Test split | All predictions reference model version and cutoff | High |
| TC-13 | Forecast | Bounds and short history | One scored assessment; normal record | Message for short history; output in 0–100 | Medium |
| TC-14 | XAI | Completeness and cutoff | IG explanation | Sum within 5% of output difference; weeks ≤ cutoff | High |
| TC-15 | Counterfactual | Protected features | Generated scenarios | No immutable or historical feature changed | High |
| TC-16 | Counterfactual | Validity | Accepted scenario | Re-scored probability below threshold | High |
| TC-17 | Assessment | Submit after time limit | Late submit | 409; autosaved answers scored | Medium |
| TC-18 | Skill profile | No evidence | Topic without responses | Status insufficient evidence; proficiency NULL | High |
| TC-19 | Skill gap | Classification thresholds | Proficiency 0.75 / 0.5 / 0.2 / none | Matching / partial / missing / insufficient | High |
| TC-20 | Placement | Eligibility | Fixture of 10 students | Exactly the expected 6 eligible; reasons for 4 | High |
| TC-21 | Placement | Score computation | Fixture components | Matches hand calculation (±1e-6) | High |
| TC-22 | Placement | Shortfall | 3 qualified students | 3 recommended; shortfall note | High |
| TC-23 | Placement | Approval required | Remove student without reason; approve | 422 without reason; approval stores snapshot | High |
| TC-24 | Placement | Invalid weights | Sum 95% or one weight 70% | 422 with rule | High |
| TC-25 | Placement | Tie at rank 5 | Identical scores after tie-breakers | Tie disclosed; list capped at 5 | Medium |
| TC-26 | Placement | Mandatory skill missing | Student lacking mandatory skill | In partial list; still eligible; not in Top 5 | High |
| TC-27 | DKT | Validation gate | Subject not validated | Fallback estimates labelled "smoothed accuracy" | Medium |
| TC-28 | Models | One active version | Activate second version | Previous becomes inactive; predictions use new | Medium |
| TC-29 | UI | States | Empty, slow and failing API | Empty, skeleton and error states shown | Medium |
| TC-30 | Reports | Export consistency | Export shortlist and dashboard report | File values equal screen values | Medium |
| TC-31 | UAT | Faculty task | Find a High risk student and explain top factor | Completed without help | High |
| TC-32 | Interventions | Duplicate case | Second open case for same student/course | 409 | Low |
| TC-33 | Audit | Weight change | Change weights | Audit record with old and new values | Medium |
| TC-34 | Learning recommendations | Trigger reference | Student with gaps | Every item has a reason and trigger | Medium |
| TC-35 | Career | Compatibility display | Profile with two topics | "Complete more assessments"; scores labelled compatibility | Medium |
| TC-36 | Auth | Logout revocation | Refresh after logout | 401 | High |
| TC-37 | Users | Deactivated user | Login attempt | Refused | High |
| TC-38 | Data | Valid OULAD import | Seven valid files | Status validated; row counts match | High |
| TC-39 | Data | Version activation | Activate rejected version | 409 | Medium |
| TC-40 | Data | Reproducible preprocessing | Same version and seed twice | Identical checksums | High |
| TC-41 | Forecast | Input window | Forecast sample | Inputs end before target due date | High |
| TC-42 | Models | Comparison report | Experiment logs | Baseline and ablation tables generated automatically | High |
| TC-43 | Labels | Withdrawn handling | Full studentInfo | Withdrawn excluded and counted in model card | High |
| TC-44 | Training | Reproducibility | Rerun with same seed | Metrics differ by < 0.01 | Medium |
| TC-45 | XAI | Global importance and quality report | Test-set sample | Charts and quality metrics produced | Medium |
| TC-46 | XAI | Plain-language summary | High risk prediction | Summary names top factor and weeks | Medium |
| TC-47 | Counterfactual | Comparison view | Accepted scenario | Before/after values and probabilities shown | Medium |
| TC-48 | Assessment | Duplicate topic | Same topic name in subject | 409 | Low |
| TC-49 | Assessment | Invalid question | No correct option | 422 | Medium |
| TC-50 | Assessment | Targeted publishing | Quiz for batch A | Not visible to batch B | Medium |
| TC-51 | Assessment | Interaction logging | Submitted attempt | One response row per question with order and correctness | High |
| TC-52 | Assessment | Report accuracy | Known responses | Topic accuracy matches | Medium |
| TC-53 | Coding scores | Invalid marks | marks > max | 422 | Medium |
| TC-54 | Assessment import | Record import | Valid interaction CSV | Stored; usable for DKT export | Medium |
| TC-55 | DKT | Benchmark evaluation | Benchmark test split | AUC, accuracy and BCE reported | Medium |
| TC-56 | Skill profile | Update and provenance | New attempt submitted | Proficiency and evidence list updated | High |
| TC-57 | Evidence | Unverified items | Submitted project not verified | Not counted in profile or ranking | High |
| TC-58 | Corrections | Request lifecycle | Submit and resolve | Status and outcome visible to student | Medium |
| TC-59 | Knowledge base | ESCO import | Official subset | ≥ 20 computing roles with skills | High |
| TC-60 | Semantic matching | Threshold behaviour | Labelled mapping pairs | Precision reported; below-threshold pairs unmatched | High |
| TC-61 | Career | Roadmap | Chosen role | Ordered missing skills with resources | Low |
| TC-62 | Placement | Drive validation | Deadline after drive date | 422 | Medium |
| TC-63 | Placement | Role validation | Role without skills | 422 | Medium |
| TC-64 | Placement | Explanation sums | Any recommendation | Contributions sum to total | High |
| TC-65 | Learning plan | Roadmap and catalogue | Weekly hours 6 | Items allocated; resources tagged | Low |
| TC-66 | Interventions | Lifecycle | Open, assign, review, close | All states recorded; HOD sees closed case | Medium |
| TC-67 | HOD analytics | Filters | Batch and class filters | Charts update correctly | Medium |
| TC-68 | Privacy | Small groups | Class with 3 students | Not shown separately | Medium |
| TC-69 | HOD analytics | Department gaps | Gap reports | Top 10 gaps with percentages | Medium |
| TC-70 | Engagement | Forecast and flag | Record with 8 weeks history | Forecast, baseline errors and flag rule | Low |
| TC-71 | Anomaly | Autoencoder flag | Validation threshold | Flags informational only | Low |

# 21. Risks and Mitigation

| ID | Risk | Probability | Impact | Mitigation | Fallback |
|---|---|---|---|---|---|
| RISK-01 | Programming KT dataset unavailable | High | Medium | Request data from authors early (week 2); investigate Codeforces API | Benchmark DKT on ASSISTments; smoothed accuracy in application |
| RISK-02 | OULAD domain mismatch with MCA students | High | Medium | State scope clearly; app inference shown on OULAD-format demonstration records | Present the model as validated on OULAD only; recommend institutional validation as future work |
| RISK-03 | Insufficient relevance labels | High | Medium | Small expert labelling protocol (two reviewers) | Functional testing with labelled synthetic data; no accuracy claims |
| RISK-04 | Limited GPU resources | Medium | Medium | Colab sessions; small models; checkpointing | Reduce hidden sizes; sample sequences |
| RISK-05 | Overfitting | Medium | High | Dropout, early stopping, grouped validation, seeds | Simpler architecture with reported trade-off |
| RISK-06 | Class imbalance | High | Medium | Weighted loss, threshold tuning, PR-AUC | Focal loss or resampling on training data only |
| RISK-07 | Data leakage | Medium | High | Cutoff logic, automated leakage tests, grouped splits | Re-run experiments after fixing; document |
| RISK-08 | Unreliable counterfactuals | Medium | High | Constraints, validity and feasibility checks | Show only checked scenarios; otherwise "no feasible scenario" |
| RISK-09 | Missing assessment evidence | High | Medium | Insufficient-evidence status; reminders to faculty | Rank with "no evidence" labels; officer review |
| RISK-10 | Placement ranking bias | Medium | High | Fixed academic scale; verified evidence only; no sensitive attributes; audit of weight changes | Human approval required; group-level review of recommendations |
| RISK-11 | Excessive scope | High | High | MoSCoW; MVP first; weekly guide review | Drop Could and some Should items |
| RISK-12 | Integration complexity | Medium | Medium | API contracts early; integration tests from week 7 | Simplify background jobs to synchronous calls with limits |
| RISK-13 | Limited development time | High | High | 16-week plan with buffer; parallel research and development | Postpone items in Section 18.3 |

# 22. Product Success Criteria

The project is complete when all of the following are met:

1. Hybrid risk model, LSTM/GRU forecasters and all seven baselines are trained and evaluated with grouped splits at defined cutoffs, with results reported from logs (no accuracy level is guaranteed before experimentation).
2. Experiments are reproducible from versioned datasets, configurations and seeds.
3. The application performs dataset-based inference and stores predictions with model and cutoff versions.
4. Every displayed risk prediction has an explanation report; explanation quality metrics are reported.
5. Counterfactual scenarios shown to users pass validity and feasibility checks and never change immutable or historical features.
6. Assessment-based skill profiles with evidence provenance and insufficient-evidence handling are working.
7. Skill gap reports are produced for selected roles.
8. Role-specific placement recommendations (up to five) are produced with tie, shortfall and mandatory-skill handling.
9. Ranking contributions are transparent and sum to the displayed scores.
10. The four-role web application is functional end to end.
11. Authorization tests pass for every endpoint group.
12. All High-priority test cases pass and UAT is completed.
13. Documentation is delivered: PRD, API reference, model cards, evaluation report, user guide and project report.

# 23. Research Contribution

**Primary contribution.** Development and comparative evaluation of a temporal attention-based hybrid deep learning model (Bi-LSTM + Temporal Attention + MLP) for academic risk prediction on OULAD, evaluated at multiple prediction cutoffs with grouped splits, ablations and seven baselines, and integrated with attribution-based explanations and constrained, actionable counterfactual analysis.

**Supporting contributions.** (1) LSTM-based Deep Knowledge Tracing evaluated on a benchmark with an explicit domain validation gate; (2) assessment-based skill profiling with evidence provenance and insufficient-evidence handling; (3) transformer-based semantic matching between evidenced skills and occupational or job requirements; (4) an explainable, auditable weighted placement ranking with human approval.

| Type | Items |
|---|---|
| Original work in this project | Integration of risk prediction, explanation and constrained counterfactuals into one evaluated pipeline; multi-cutoff evaluation and ablation; explanation quality evaluation; assessment-evidence-based ranking design with tie, shortfall and mandatory-skill rules |
| Adaptations of existing research | Hybrid architecture from R1; Gradient SHAP and DiCE usage from R2 and R4; knowledge tracing from DKT and R3; embedding-based matching from R5, adapted from resumes to verified skill evidence |
| Normal software engineering | Authentication, RBAC, CRUD modules, dashboards, reports, database and API design |

# 24. Requirements Traceability Matrix

| Goal | Feature | Requirement | Role | AI model | Dataset | Test case | Priority |
|---|---|---|---|---|---|---|---|
| – | F-01 | FR-AUTH-001 | All | – | – | TC-01 | Must |
| – | F-01 | FR-AUTH-002 | All | – | – | TC-36 | Must |
| – | F-01 | FR-AUTH-003 | All | – | – | TC-05 | Must |
| – | F-02 | FR-AUTH-004 | All | – | – | TC-03, TC-04 | Must |
| – | F-02 | FR-AUTH-005 | HOD | – | – | TC-37 | Must |
| – | F-02 | FR-AUTH-006 | System | – | – | TC-02, TC-33 | Must |
| G1 | F-03 | FR-DATA-001 | Faculty, HOD | – | OULAD | TC-38 | Must |
| G1 | F-03 | FR-DATA-002 | System | – | OULAD | TC-06 | Must |
| G1 | F-03 | FR-DATA-003 | System | – | OULAD | TC-09 | Must |
| G1 | F-03 | FR-DATA-004 | HOD | – | All | TC-39 | Must |
| G1 | F-04 | FR-DATA-005 | System | – | OULAD | TC-40 | Must |
| G1 | F-04 | FR-DATA-006 | System | – | OULAD | TC-08 | Must |
| G1 | F-04 | FR-DATA-007 | HOD | – | OULAD | TC-07 | Must |
| G1 | F-04 | FR-DATA-008 | System | – | All | TC-10 | Must |
| G2 | F-06 | FR-ACAD-001 | System | MR-01, MR-02 | OULAD | TC-41 | Must |
| G2 | F-06 | FR-ACAD-002 | System | MR-01, MR-02 | OULAD | TC-42 | Must |
| G2 | F-06 | FR-ACAD-003 | Faculty, Student | MR-01, MR-02 | OULAD | TC-13 | Must |
| G1 | F-05 | FR-ACAD-004 | System | MR-03 | OULAD | TC-43 | Must |
| G1 | F-05 | FR-ACAD-005 | System | MR-03 | OULAD | TC-44 | Must |
| G1 | F-07 | FR-ACAD-006 | System | MR-03 to MR-05 | OULAD | TC-42 | Must |
| G1 | F-05 | FR-ACAD-007 | Faculty, HOD, Student | MR-03 | OULAD | TC-11, TC-12 | Must |
| G1 | F-07 | FR-ACAD-008 | HOD | All trained | – | TC-28 | Must |
| G3 | F-08 | FR-XAI-001 | Faculty, Student | MR-10, MR-11 | OULAD | TC-14 | Must |
| G3 | F-08 | FR-XAI-002 | Faculty, Student | MR-11 | OULAD | TC-14 | Must |
| G3 | F-08 | FR-XAI-003 | Faculty, HOD | MR-10, MR-11 | OULAD | TC-45 | Must |
| G3 | F-08 | FR-XAI-004 | All academic | MR-11 | OULAD | TC-46, TC-31 | Must |
| G3 | F-08 | FR-XAI-005 | System | MR-10, MR-11 | OULAD | TC-45 | Should |
| G4 | F-09 | FR-CF-001 | System | MR-12 | OULAD | TC-15 | Must |
| G4 | F-09 | FR-CF-002 | Student, Faculty | MR-12 | OULAD | TC-16 | Must |
| G4 | F-09 | FR-CF-003 | System | MR-12 | OULAD | TC-15, TC-16 | Must |
| G4 | F-09 | FR-CF-004 | Student, Faculty | MR-12 | OULAD | TC-47 | Must |
| G5 | F-10 | FR-ASMT-001 | Faculty | – | App records | TC-48 | Must |
| G5 | F-10 | FR-ASMT-002 | Faculty | – | App records | TC-49 | Must |
| G5 | F-10 | FR-ASMT-003 | Faculty | – | App records | TC-50 | Must |
| G5 | F-10 | FR-ASMT-004 | Student | – | App records | TC-17 | Must |
| G5 | F-10 | FR-ASMT-005 | System | – | App records | TC-51 | Must |
| G5 | F-10 | FR-ASMT-006 | Faculty, Student | – | App records | TC-52 | Must |
| G6 | F-30 | FR-ASMT-007 | Faculty | – | App records | TC-53 | Should |
| G5 | F-10 | FR-ASMT-008 | Faculty | – | Stored records | TC-54 | Must |
| G5 | F-24 | FR-DKT-001 | System | MR-07 | KT benchmark | TC-55 | Should |
| G5 | F-24 | FR-DKT-002 | System | MR-07 | KT benchmark | TC-55 | Should |
| G5 | F-25 | FR-DKT-003 | HOD | MR-07 | App records | TC-27 | Should |
| G5 | F-25 | FR-DKT-004 | Student, Faculty | MR-07 | App records | TC-27 | Should |
| G6 | F-11 | FR-SKILL-001 | System | MR-15 | App records | TC-56 | Must |
| G6 | F-11 | FR-SKILL-002 | System | – | App records | TC-56 | Must |
| G6 | F-11 | FR-SKILL-003 | System | – | App records | TC-18 | Must |
| G6 | F-31 | FR-SKILL-004 | Student, Faculty | – | App records | TC-57 | Should |
| G6 | F-33 | FR-SKILL-005 | Student, Faculty | – | App records | TC-58 | Should |
| G7 | F-12 | FR-GAP-001 | HOD | MR-08 | ESCO | TC-59 | Must |
| G7 | F-12 | FR-GAP-002 | System | MR-08 | ESCO, App | TC-60 | Must |
| G7 | F-12 | FR-GAP-003 | Student, HOD | MR-08 | ESCO, App | TC-19 | Must |
| G7 | F-13 | FR-CAREER-001 | Student | MR-08 | ESCO, App | TC-35 | Must |
| G8 | F-27 | FR-CAREER-002 | Student | MR-08 | ESCO, App | TC-61 | Should |
| G9 | F-14 | FR-PLACE-001 | PO | – | Placement records | TC-62 | Must |
| G9 | F-14 | FR-PLACE-002 | PO | MR-08 | Placement records | TC-63 | Must |
| G9 | F-15 | FR-PLACE-003 | System | MR-13 | Placement records | TC-20 | Must |
| G9 | F-16 | FR-PLACE-004 | PO | MR-14 | – | TC-24, TC-33 | Must |
| G9 | F-16 | FR-PLACE-005 | System | MR-08, MR-14 | App, Placement | TC-21 | Must |
| G9 | F-17 | FR-PLACE-006 | PO | MR-14 | App, Placement | TC-22, TC-25, TC-26 | Must |
| G9 | F-18 | FR-PLACE-007 | PO, Student | MR-14 | App, Placement | TC-64 | Must |
| G9 | F-19 | FR-PLACE-008 | PO | – | Placement records | TC-23 | Must |
| G9 | F-19 | FR-PLACE-009 | PO | – | Placement records | TC-30 | Should |
| G8 | F-27 | FR-LREC-001 | Student | MR-15 | App records | TC-34 | Should |
| G8 | F-27 | FR-LREC-002 | Student | MR-15 | App records | TC-65 | Should |
| G8 | F-27 | FR-LREC-003 | Faculty | – | App records | TC-65 | Should |
| G10 | F-28 | FR-INT-001 | Faculty | – | App records | TC-32 | Should |
| G10 | F-28 | FR-INT-002 to 004 | Faculty | – | App records | TC-66 | Should |
| G10 | F-20 | FR-DASH-001 | Student | Displays MR outputs | All | TC-03, TC-29 | Must |
| G10 | F-21 | FR-DASH-002 | Faculty | Displays MR outputs | All | TC-29, TC-31 | Must |
| G10 | F-22 | FR-DASH-003 | HOD | – | All | TC-67, TC-68 | Must |
| G10 | F-23 | FR-DASH-004 | PO | – | Placement records | TC-29 | Must |
| G10 | F-20–23 | FR-DASH-005 | All | – | – | TC-29 | Must |
| G10 | F-29 | FR-DASH-006 | HOD | MR-08 | App records | TC-69 | Should |
| G10 | F-32 | FR-RPT-001 | Faculty, HOD, PO | – | All | TC-30 | Should |
| G2 | F-26 | FR-ENG-001, FR-ENG-002 | Faculty | MR-06 | OULAD | TC-70 | Should |
| G1 | F-34 | FR-ANOM-001 | Faculty | MR-09 | OULAD | TC-71 | Could |

# 25. Glossary and References

## 25.1 Glossary

| Term | Meaning |
|---|---|
| Cutoff | Latest week whose data may be used for a prediction |
| DKT | Deep Knowledge Tracing: recurrent model estimating topic mastery from answer sequences |
| Counterfactual | Minimal, feasible change to inputs that would change a model's prediction |
| Integrated Gradients | Attribution method integrating gradients along a path from a baseline to the input |
| Gradient SHAP | Attribution method approximating SHAP values using gradients and random baselines |
| Sentence-BERT | Transformer model producing sentence embeddings for semantic similarity |
| NDCG@5 | Ranking quality metric rewarding relevant items near the top of a five-item list |
| Grouped split | Data split in which all records of one student fall in a single subset |

## 25.2 References

[1] A. Omarbekova et al., "A temporal attention-based hybrid deep learning model for student performance and academic risk prediction," Frontiers in Artificial Intelligence, vol. 9, art. no. 1811886, 2026, doi: 10.3389/frai.2026.1811886.

[2] Y. Lu, A. S. Rajendra, J. Zhang and T. Zhao, "Explainable machine learning for student performance prediction," AI in Education, vol. 2, no. 2, art. no. 17, 2026, doi: 10.3390/aieduc2020017.

[3] J. Pan, Z. Dong, L. Yan and X. Cai, "Knowledge graph and personalized answer sequences for programming knowledge tracing," Applied Sciences, vol. 14, no. 17, art. no. 7952, 2024, doi: 10.3390/app14177952.

[4] M. Afzaal, A. Zia, J. Nouri and U. Fors, "Informative feedback and explainable AI-based recommendations to support students' self-regulation," Technology, Knowledge and Learning, vol. 29, pp. 331–354, 2024, doi: 10.1007/s10758-023-09650-0.

[5] P. Skondras, P. Zervas and G. Tzimas, "Zero-shot resume–job matching with LLMs via structured prompting and semantic embeddings," Electronics, vol. 14, no. 24, art. no. 4960, 2025, doi: 10.3390/electronics14244960.

[6] J. Kuzilek, M. Hlosta and Z. Zdrahal, "Open University Learning Analytics dataset," Scientific Data, vol. 4, art. no. 170171, 2017, doi: 10.1038/sdata.2017.171.

[7] C. Piech et al., "Deep knowledge tracing," in Advances in Neural Information Processing Systems 28 (NeurIPS), 2015.

[8] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in Proc. EMNLP-IJCNLP, 2019, pp. 3982–3992.

[9] R. K. Mothilal, A. Sharma and C. Tan, "Explaining machine learning classifiers through diverse counterfactual explanations," in Proc. ACM FAT*, 2020, pp. 607–617, doi: 10.1145/3351095.3372850.

[10] M. Sundararajan, A. Taly and Q. Yan, "Axiomatic attribution for deep networks," in Proc. ICML, 2017, pp. 3319–3328.

# Appendix A: Verification Checklist

| Check | Status |
|---|---|
| Matches final project proposal (modules, datasets, weights, roles) | Yes |
| Matches dataset-based pipeline (offline training, batch inference) | Yes |
| Resume analysis excluded | Yes (Sections 1.5, 6, W-01) |
| Real-time student data collection excluded | Yes (Sections 1.5, 10.1) |
| Four user roles included | Yes (Section 5) |
| Must-have and optional features defined | Yes (Section 6) |
| AI and non-AI components identified | Yes (Section 8.2) |
| Datasets and limitations included | Yes (Section 9) |
| Functional and non-functional requirements | Yes (Sections 7, 16) |
| Acceptance criteria and test cases for every Must requirement | Yes (Sections 7, 20, 24) |
| Realistic MVP | Yes (Section 18) |
| Testing and evaluation requirements | Yes (Sections 17, 20) |
| No fabricated research findings | Yes; only values reported in R1–R5 and verified dataset counts are cited |

# Appendix B: Items Superseded from the Earlier Pipeline

The earlier pipeline (version 0.1) included real-time student data collection, resume PDF upload and NLP resume skill extraction, physical attendance forecasting, SGPA prediction, K-Means student profiling, an LLM + RAG academic assistant, continuous monitoring with periodic retraining, and additional UCI student datasets. These items are removed from this PRD in line with the final scope. The academic risk model changes from XGBoost/DNN to the hybrid Bi-LSTM + Temporal Attention + MLP architecture, with XGBoost retained as a baseline.
