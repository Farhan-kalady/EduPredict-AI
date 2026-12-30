# EduPredict AI

An Explainable Deep Learning-Based Student Academic Analytics, Skill Assessment and Intelligent Placement Recommendation System.

MCA main project. **Status: planning and design. No application code or experimental results have been published yet.**

## What it will do

- Predict early academic risk at OULAD course weeks 5, 10 and 15 with a Bi-LSTM + temporal attention + MLP model, compared with six baselines.
- Forecast the next assessment score (LSTM) and next-week online engagement (GRU).
- Explain predictions with SHAP and Integrated Gradients, and suggest what-if scenarios with DiCE.
- Build topic-wise skill profiles from faculty quizzes and verified evidence. Deep Knowledge Tracing is conditional on suitable data.
- Recommend up to five eligible students per placement role for HOD review.

Three roles: Student, Faculty and HOD.

## Architecture

![System architecture](docs/diagrams/architecture.png)

## Project pipeline

![Project pipeline](docs/diagrams/pipeline.png)

## Planned stack

PyTorch, Scikit-learn, XGBoost, Captum, SHAP, DiCE, Sentence Transformers, FastAPI, PostgreSQL and React.js.

## Documents

- [Product Requirements Document](docs/EduPredict_AI_PRD.md) (version 1.0, 15 December 2026)
- [Hybrid model diagram](docs/diagrams/hybrid_model.png)

## Dataset

The Open University Learning Analytics Dataset (OULAD) is not stored here because of its size. Download it from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/349) and place the CSV files in `Dataset/OULAD/`.

## Responsible use

Outputs are decision support for human review. OULAD does not represent MCA students, so no accuracy is claimed for them without local validation. Academic risk is never used in placement ranking.
