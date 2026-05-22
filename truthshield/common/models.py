from sqlalchemy import Column, Integer, String, Text, DateTime
from sqlalchemy.ext.declarative import declarative_base
import datetime

Base = declarative_base()

class AnalysisResult(Base):
    __tablename__ = "analysis_results"
    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(String(128), unique=True, index=True, nullable=False)
    filename = Column(String(512))
    media_type = Column(String(50))
    result_json = Column(Text)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
