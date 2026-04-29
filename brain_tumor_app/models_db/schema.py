"""
Database schema — User, Patient, Analysis, Report tables.
"""
from datetime import datetime
from flask_login import UserMixin
from database.db import db


class User(UserMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="doctor")  # doctor / admin
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_login = db.Column(db.DateTime, nullable=True)
    is_active_user = db.Column(db.Boolean, default=True)

    # Relationships
    patients = db.relationship("Patient", backref="doctor", lazy=True)
    analyses = db.relationship("Analysis", backref="doctor", lazy=True)
    reports = db.relationship("Report", backref="doctor", lazy=True)

    @property
    def is_active(self):
        return self.is_active_user


class Patient(db.Model):
    __tablename__ = "patients"

    id = db.Column(db.Integer, primary_key=True)
    doctor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    name = db.Column(db.String(120), nullable=False)
    age = db.Column(db.Integer, nullable=True)
    gender = db.Column(db.String(10), nullable=True)
    patient_id_code = db.Column(db.String(50), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    notes = db.Column(db.Text, nullable=True)

    # Relationships
    analyses = db.relationship("Analysis", backref="patient", lazy=True)


class Analysis(db.Model):
    __tablename__ = "analyses"

    id = db.Column(db.Integer, primary_key=True)
    doctor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    patient_id = db.Column(db.Integer, db.ForeignKey("patients.id"), nullable=False)

    # Image paths
    original_image_path = db.Column(db.String(256), nullable=True)
    mask_image_path = db.Column(db.String(256), nullable=True)
    overlay_image_path = db.Column(db.String(256), nullable=True)

    # CV Agent outputs
    tumor_detected = db.Column(db.Boolean, nullable=True)
    tumor_area_pixels = db.Column(db.Integer, nullable=True)
    tumor_area_percent = db.Column(db.Float, nullable=True)
    confidence_score = db.Column(db.Float, nullable=True)

    # Risk Agent outputs
    severity_level = db.Column(db.String(20), nullable=True)  # Low / Medium / High
    risk_summary = db.Column(db.Text, nullable=True)

    # Clinical Reasoning Agent outputs
    clinical_reasoning = db.Column(db.Text, nullable=True)

    # Referral Agent outputs
    referral_specialist = db.Column(db.String(100), nullable=True)
    recommended_tests = db.Column(db.Text, nullable=True)
    urgency_level = db.Column(db.String(30), nullable=True)  # Immediate / Moderate / Routine
    treatment_suggestions = db.Column(db.Text, nullable=True)

    # Status & meta
    status = db.Column(db.String(20), default="pending")  # pending / complete / failed
    current_step = db.Column(db.String(50), nullable=True)
    error_message = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    processing_time_seconds = db.Column(db.Float, nullable=True)

    # Relationships
    reports = db.relationship("Report", backref="analysis", lazy=True)


class Report(db.Model):
    __tablename__ = "reports"

    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey("analyses.id"), nullable=False)
    doctor_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    report_path = db.Column(db.String(256), nullable=False)
    generated_at = db.Column(db.DateTime, default=datetime.utcnow)
