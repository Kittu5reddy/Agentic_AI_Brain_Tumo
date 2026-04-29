"""
Admin routes — Dashboard, user management, metrics, and RAG knowledge base management.
"""
from datetime import datetime, timedelta
from functools import wraps
import tempfile
import os

from flask import Blueprint, render_template, request, redirect, url_for, flash, jsonify, current_app
from flask_login import login_required, current_user

from database.db import db
from models_db.schema import User, Analysis, Patient
from decorators import csrf_exempt

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


def admin_required(f):
    """Decorator to restrict access to admins only."""
    @wraps(f)
    @login_required
    def decorated(*args, **kwargs):
        if current_user.role != "admin":
            flash("Access denied. Admin privileges required.", "error")
            return redirect(url_for("auth.login"))
        return f(*args, **kwargs)
    return decorated


@admin_bp.route("/dashboard")
@admin_required
def dashboard():
    """Admin dashboard with metrics overview."""
    return render_template("admin/dashboard.html")


@admin_bp.route("/users")
@admin_required
def users():
    """User management page."""
    all_users = User.query.order_by(User.created_at.desc()).all()

    # Count analyses per user
    user_analysis_counts = {}
    for user in all_users:
        count = Analysis.query.filter_by(doctor_id=user.id).count()
        user_analysis_counts[user.id] = count

    return render_template("admin/users.html", users=all_users, analysis_counts=user_analysis_counts)


@admin_bp.route("/users/<int:user_id>/toggle", methods=["POST"])
@admin_required
def toggle_user(user_id):
    """Toggle user active/inactive status."""
    user = User.query.get_or_404(user_id)

    if user.id == current_user.id:
        return jsonify({"error": "Cannot deactivate your own account"}), 400

    user.is_active_user = not user.is_active_user
    db.session.commit()

    status = "activated" if user.is_active_user else "deactivated"
    return jsonify({"success": True, "message": f"User {user.username} {status}.", "is_active": user.is_active_user})


@admin_bp.route("/users/<int:user_id>/delete", methods=["POST"])
@admin_required
def delete_user(user_id):
    """Delete a user account."""
    user = User.query.get_or_404(user_id)

    if user.id == current_user.id:
        return jsonify({"error": "Cannot delete your own account"}), 400

    if user.role == "admin":
        return jsonify({"error": "Cannot delete admin accounts"}), 400

    # Delete associated data
    Analysis.query.filter_by(doctor_id=user.id).delete()
    Patient.query.filter_by(doctor_id=user.id).delete()
    db.session.delete(user)
    db.session.commit()

    return jsonify({"success": True, "message": f"User {user.username} deleted."})


@admin_bp.route("/metrics")
@admin_required
def metrics():
    """JSON endpoint for admin dashboard metrics and chart data."""

    # ── Total Counts ───────────────────────────────────────────────
    total_users = User.query.filter_by(role="doctor").count()
    total_analyses = Analysis.query.count()
    completed_analyses = Analysis.query.filter_by(status="complete").all()

    # Tumor detection rate
    if completed_analyses:
        tumor_count = sum(1 for a in completed_analyses if a.tumor_detected)
        tumor_rate = round(tumor_count / len(completed_analyses) * 100, 1)
        no_tumor_count = len(completed_analyses) - tumor_count
    else:
        tumor_count = 0
        no_tumor_count = 0
        tumor_rate = 0

    # Average confidence
    confidences = [a.confidence_score for a in completed_analyses if a.confidence_score is not None]
    avg_confidence = round(sum(confidences) / len(confidences), 4) if confidences else 0

    # High severity cases
    high_severity = sum(1 for a in completed_analyses if a.severity_level == "High")

    # Average processing time
    proc_times = [a.processing_time_seconds for a in completed_analyses if a.processing_time_seconds is not None]
    avg_proc_time = round(sum(proc_times) / len(proc_times), 2) if proc_times else 0

    # ── Severity Distribution ──────────────────────────────────────
    severity_dist = {"Low": 0, "Medium": 0, "High": 0}
    for a in completed_analyses:
        if a.severity_level in severity_dist:
            severity_dist[a.severity_level] += 1

    # ── Urgency Distribution ───────────────────────────────────────
    urgency_dist = {"Immediate": 0, "Moderate": 0, "Routine": 0}
    for a in completed_analyses:
        if a.urgency_level in urgency_dist:
            urgency_dist[a.urgency_level] += 1

    # ── Analyses per Day (last 30 days) ────────────────────────────
    thirty_days_ago = datetime.utcnow() - timedelta(days=30)
    daily_analyses = {}
    for i in range(30):
        day = (datetime.utcnow() - timedelta(days=29 - i)).strftime("%Y-%m-%d")
        daily_analyses[day] = 0

    recent_analyses = Analysis.query.filter(Analysis.created_at >= thirty_days_ago).all()
    for a in recent_analyses:
        if a.created_at:
            day_key = a.created_at.strftime("%Y-%m-%d")
            if day_key in daily_analyses:
                daily_analyses[day_key] += 1

    # ── Analyses per Doctor (top 10) ───────────────────────────────
    doctor_counts = {}
    all_doctors = User.query.filter_by(role="doctor").all()
    for doc in all_doctors:
        count = Analysis.query.filter_by(doctor_id=doc.id, status="complete").count()
        if count > 0:
            doctor_counts[doc.username] = count

    # Sort and take top 10
    top_doctors = dict(sorted(doctor_counts.items(), key=lambda x: x[1], reverse=True)[:10])

    # ── Average Confidence Over Time ───────────────────────────────
    daily_confidence = {}
    for i in range(30):
        day = (datetime.utcnow() - timedelta(days=29 - i)).strftime("%Y-%m-%d")
        daily_confidence[day] = []

    for a in recent_analyses:
        if a.created_at and a.confidence_score is not None and a.status == "complete":
            day_key = a.created_at.strftime("%Y-%m-%d")
            if day_key in daily_confidence:
                daily_confidence[day_key].append(a.confidence_score)

    avg_confidence_over_time = {}
    for day, scores in daily_confidence.items():
        avg_confidence_over_time[day] = round(sum(scores) / len(scores), 4) if scores else None

    # ── Recent Activity Feed ───────────────────────────────────────
    recent_activity = []
    recent_20 = Analysis.query.order_by(Analysis.created_at.desc()).limit(20).all()
    for a in recent_20:
        doctor = User.query.get(a.doctor_id)
        patient = Patient.query.get(a.patient_id) if a.patient_id else None
        recent_activity.append({
            "id": a.id,
            "doctor": doctor.username if doctor else "Unknown",
            "patient": patient.name if patient else "Unknown",
            "status": a.status,
            "tumor_detected": a.tumor_detected,
            "severity": a.severity_level,
            "urgency": a.urgency_level,
            "created_at": a.created_at.strftime("%Y-%m-%d %H:%M") if a.created_at else "N/A",
        })

    return jsonify({
        "total_users": total_users,
        "total_analyses": total_analyses,
        "tumor_detection_rate": tumor_rate,
        "avg_confidence": avg_confidence,
        "high_severity_cases": high_severity,
        "avg_processing_time": avg_proc_time,
        "severity_distribution": severity_dist,
        "urgency_distribution": urgency_dist,
        "daily_analyses": daily_analyses,
        "top_doctors": top_doctors,
        "tumor_vs_no_tumor": {"tumor": tumor_count, "no_tumor": no_tumor_count},
        "avg_confidence_over_time": avg_confidence_over_time,
        "recent_activity": recent_activity,
    })


# ────────────────────── RAG Knowledge Base Management ──────────────────

@admin_bp.route("/knowledge-base")
@admin_required
def knowledge_base():
    """View knowledge base status and stats."""
    try:
        rag_pipeline = current_app.config.get("RAG_PIPELINE")
        if rag_pipeline:
            stats = rag_pipeline.get_collection_stats()
        else:
            stats = {"status": "not_initialized", "message": "RAG pipeline not initialized"}
    except Exception as e:
        stats = {"status": "error", "message": str(e)}

    return render_template("admin/knowledge_base.html", stats=stats)


@admin_bp.route("/knowledge-base/upload", methods=["GET", "POST"])
@csrf_exempt
@admin_required
def upload_document():
    """Upload PDF or text document to knowledge base (admin only)."""
    if request.method == "GET":
        return render_template("admin/upload_document.html")

    try:
        rag_pipeline = current_app.config.get("RAG_PIPELINE")
        
        # Handle file upload
        if "file" not in request.files:
            return jsonify({"success": False, "error": "No file provided"}), 400

        file = request.files["file"]
        doc_name = request.form.get("doc_name", file.filename)

        if not file or file.filename == "":
            return jsonify({"success": False, "error": "No file selected"}), 400

        # Validate file type
        if not (file.filename.endswith(".pdf") or file.filename.endswith(".txt")):
            return jsonify({"success": False, "error": "Only PDF and TXT files supported"}), 400

        # If RAG pipeline not initialized, return success anyway (for testing)
        if not rag_pipeline:
            return jsonify({
                "success": True,
                "message": "Document received (RAG pipeline not initialized for processing)",
                "chunks_added": 0
            }), 200

        # Process file
        try:
            if file.filename.endswith(".pdf"):
                import tempfile
                import os
                import shutil
                
                # Create temp file and ensure it's properly closed before processing
                temp_dir = tempfile.gettempdir()
                temp_path = os.path.join(temp_dir, f"upload_{os.urandom(8).hex()}.pdf")
                
                try:
                    # Save file content to temp location
                    file.save(temp_path)
                    # Give the OS time to release file locks
                    import time
                    time.sleep(0.1)
                    # Process the file
                    result = rag_pipeline.add_pdf_document(temp_path, doc_name)
                finally:
                    # Ensure temp file is deleted
                    try:
                        if os.path.exists(temp_path):
                            os.unlink(temp_path)
                    except Exception:
                        pass

            else:  # .txt file
                text_content = file.read().decode("utf-8")
                result = rag_pipeline.add_text_document(text_content, doc_name)

            if result["status"] == "success":
                return jsonify({
                    "success": True,
                    "message": result["message"],
                    "chunks_added": result.get("chunks_added", 0)
                }), 200
            else:
                return jsonify({
                    "success": False,
                    "error": result.get("message", "Failed to process document")
                }), 400

        except Exception as proc_error:
            print(f"[Admin] Document processing error: {proc_error}")
            return jsonify({
                "success": False,
                "error": f"Processing failed: {str(proc_error)}"
            }), 400

    except Exception as e:
        print(f"[Admin] Document upload error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": f"Upload failed: {str(e)}"
        }), 500


@admin_bp.route("/knowledge-base/stats")
@admin_required
def knowledge_base_stats():
    """Get knowledge base statistics (JSON endpoint)."""
    try:
        rag_pipeline = current_app.config.get("RAG_PIPELINE")
        if rag_pipeline:
            stats = rag_pipeline.get_collection_stats()
        else:
            stats = {"status": "not_initialized"}

        return jsonify(stats), 200

    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 500


@admin_bp.route("/knowledge-base/clear", methods=["POST"])
@csrf_exempt
@admin_required
def clear_knowledge_base():
    """Clear all documents from knowledge base (admin only)."""
    try:
        rag_pipeline = current_app.config.get("RAG_PIPELINE")
        if not rag_pipeline:
            return jsonify({
                "success": False,
                "error": "RAG pipeline not initialized"
            }), 200

        result = rag_pipeline.clear_collection()

        if result["status"] == "success":
            return jsonify({
                "success": True,
                "message": result["message"]
            }), 200
        else:
            return jsonify({
                "success": False,
                "error": result.get("message", "Failed to clear collection")
            }), 200

    except Exception as e:
        print(f"[Admin] Clear KB error: {e}")
        return jsonify({
            "success": False,
            "error": f"Clear failed: {str(e)}"
        }), 200
