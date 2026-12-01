from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.database import get_db
from app.models.db_models import SurveyResponse as SurveyResponseDB
import numpy as np

router = APIRouter()


@router.get("/infrastructure")
async def get_infrastructure_analysis(db: Session = Depends(get_db)):
    """Get infrastructure analysis."""
    responses = db.query(SurveyResponseDB).all()

    if not responses:
        return {'data': [], 'summary': {}}

    college_data = {}
    for r in responses:
        college_name = r.college or 'Unknown'
        college_data.setdefault(college_name, []).append(float(r.infrastructure_score or 0.0))

    analysis = []
    for college_name, scores in college_data.items():
        analysis.append({
            'college_id': college_name,
            'average_score': round(float(np.mean(scores)), 2),
            'count': len(scores),
        })

    return {'data': analysis, 'summary': {'total_colleges': len(analysis)}}


@router.get("/satisfaction")
async def get_satisfaction_analysis(db: Session = Depends(get_db)):
    """Get satisfaction analysis."""
    responses = db.query(SurveyResponseDB).all()

    if not responses:
        return {'data': [], 'summary': {}}

    satisfaction_scores = [float(r.overall_satisfaction or 0.0) for r in responses]

    return {
        'data': satisfaction_scores,
        'summary': {
            'mean': round(float(np.mean(satisfaction_scores)), 2),
            'median': round(float(np.median(satisfaction_scores)), 2),
            'std': round(float(np.std(satisfaction_scores)), 2),
        }
    }


@router.get("/barriers")
async def get_barrier_analysis(db: Session = Depends(get_db)):
    """Get barrier analysis."""
    responses = db.query(SurveyResponseDB).all()

    if not responses:
        return {'data': [], 'summary': {}}

    barriers = {
        'financial': [float(r.financial_barrier or 0.0) for r in responses],
        'technical': [float(r.technical_barrier or 0.0) for r in responses],
        'training': [float(r.training_barrier or 0.0) for r in responses],
        'policy': [float(r.policy_barrier or 0.0) for r in responses],
    }

    summary = {}
    for key, values in barriers.items():
        summary[key] = {
            'mean': round(float(np.mean(values)), 2),
            'max': round(float(np.max(values)), 2),
            'critical_count': sum(1 for v in values if v >= 4),
        }

    return {'data': barriers, 'summary': summary}


@router.get("/correlation")
async def get_correlation_matrix(db: Session = Depends(get_db)):
    """Get correlation matrix from database responses."""
    responses = db.query(SurveyResponseDB).all()

    if len(responses) <= 1:
        return [[1.0] * 10 for _ in range(10)]

    features = [
        [
            float(r.hardware_quality or 0.0),
            float(r.software_availability or 0.0),
            float(r.internet_speed or 0.0),
            float(r.digital_collection or 0.0),
            float(r.overall_satisfaction or 0.0),
            float(r.service_efficiency or 0.0),
            float(r.financial_barrier or 0.0),
            float(r.technical_barrier or 0.0),
            float(r.training_barrier or 0.0),
            float(r.policy_barrier or 0.0),
        ]
        for r in responses
    ]

    matrix = np.corrcoef(np.array(features, dtype=float).T)
    matrix = np.nan_to_num(matrix, nan=0.0)
    return np.round(matrix, 4).tolist()


@router.get("/hypothesis-tests")
async def get_hypothesis_tests():
    """Get hypothesis test results."""
    # Placeholder for hypothesis testing
    return {
        'tests': [
            {
                'name': 'Infrastructure vs Satisfaction',
                'p_value': 0.05,
                'significant': True,
                'conclusion': 'There is a significant positive correlation',
            }
        ]
    }
