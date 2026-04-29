"""
Doctor routes — MRI upload, analysis pipeline, results, reports.
"""
import os
import json
import time
import threading
import numpy as np
from datetime import datetime, timedelta
from functools import wraps

from flask import (
    Blueprint, render_template, request, redirect, url_for, flash,
    jsonify, current_app, send_file,
)
from flask_login import login_required, current_user

from database.db import db
from models_db.schema import Patient, Analysis, Report
from decorators import csrf_exempt

doctor_bp = Blueprint("doctor", __name__, url_prefix="/doctor")


def doctor_required(f):
    """Decorator to restrict access to doctors and admins."""
    @wraps(f)
    @login_required
    def decorated(*args, **kwargs):
        if current_user.role not in ("doctor", "admin"):
            flash("Access denied. Doctor privileges required.", "error")
            return redirect(url_for("auth.login"))
        return f(*args, **kwargs)
    return decorated


def _run_pipeline(app, analysis_id):
    """
    Run the full agent pipeline in a background thread.
    CV → Reasoning (with RAG context) → Risk → Referral
    """
    with app.app_context():
        analysis = Analysis.query.get(analysis_id)
        if not analysis:
            return

        start_time = time.time()

        try:
            model_path = app.config["MODEL_PATH"]
            upload_folder = app.config["UPLOAD_FOLDER"]
            api_key = app.config["OPENAI_API_KEY"]
            base_path = os.path.dirname(os.path.abspath(__file__))
            base_path = os.path.dirname(base_path)  # Go up from routes/

            # ── Step 1: CV Agent ───────────────────────────────────
            analysis.current_step = "cv"
            db.session.commit()

            from agents.cv_agent import run_inference
            cv_results = run_inference(
                file_path=os.path.join(upload_folder, os.path.basename(analysis.original_image_path)),
                model_path=model_path,
                upload_folder=upload_folder,
                analysis_id=analysis.id,
            )

            # Update analysis with CV results
            analysis.original_image_path = cv_results["original_image_path"]
            analysis.mask_image_path = cv_results["mask_image_path"]
            analysis.overlay_image_path = cv_results["overlay_image_path"]
            analysis.tumor_detected = cv_results["tumor_detected"]
            analysis.tumor_area_pixels = cv_results["tumor_area_pixels"]
            analysis.tumor_area_percent = cv_results["tumor_area_percent"]
            analysis.confidence_score = cv_results["confidence_score"]
            db.session.commit()

            # ── Step 2: Reasoning Agent (with RAG context) ──────────
            analysis.current_step = "reasoning"
            db.session.commit()

            from agents.reasoning_agent import generate_clinical_reasoning

            # Retrieve medical knowledge context from RAG (if available)
            rag_context = ""
            try:
                rag_pipeline = app.config.get("RAG_PIPELINE")
                if rag_pipeline:
                    # Build comprehensive query from CV results for better RAG retrieval
                    area_percent = cv_results.get('tumor_area_percent', 0)
                    confidence = cv_results.get('confidence_score', 0)
                    
                    # Create context-rich query instead of just area
                    if area_percent > 10:
                        size_descriptor = "large tumor"
                    elif area_percent > 5:
                        size_descriptor = "moderate tumor"
                    else:
                        size_descriptor = "small tumor"
                    
                    query = f"brain tumor {size_descriptor} classification diagnosis imaging characteristics high confidence"
                    print(f"[Pipeline] Step 2 (Reasoning): Retrieving RAG context for query: '{query}'")
                    rag_context = rag_pipeline.retrieve_context(query, num_results=3)
                    if rag_context:
                        print(f"[Pipeline] ✅ RAG context retrieved: {len(rag_context)} chars")
                    else:
                        print(f"[Pipeline] ⚠️  No RAG context retrieved")
            except Exception as e:
                # RAG retrieval failed, continue without context
                print(f"[RAG] Retrieval error (continuing without context): {e}")
                rag_context = ""

            # Generate reasoning with optional RAG context
            print(f"[Pipeline] Generating clinical reasoning with RAG context {'(RAG active)' if rag_context else '(no RAG context)'}")
            reasoning_results = generate_clinical_reasoning(cv_results, api_key, rag_context=rag_context)

            analysis.clinical_reasoning = json.dumps(reasoning_results)
            db.session.commit()

            # ── Step 3: Risk Agent ─────────────────────────────────
            analysis.current_step = "risk"
            db.session.commit()

            from agents.risk_agent import assess_risk
            risk_results = assess_risk(cv_results, reasoning_results, api_key)

            analysis.severity_level = risk_results["severity_level"]
            analysis.risk_summary = risk_results["risk_summary"]
            db.session.commit()

            # ── Step 4: Referral Agent ─────────────────────────────
            analysis.current_step = "referral"
            db.session.commit()

            from agents.referral_agent import generate_referral
            referral_results = generate_referral(cv_results, reasoning_results, risk_results, api_key)

            analysis.referral_specialist = referral_results["recommended_specialist"]
            analysis.recommended_tests = json.dumps(referral_results["recommended_tests"])
            analysis.treatment_suggestions = json.dumps(referral_results["treatment_suggestions"])
            analysis.urgency_level = referral_results["urgency_level"]

            # Record processing time
            analysis.processing_time_seconds = round(time.time() - start_time, 2)
            analysis.status = "complete"
            analysis.current_step = "complete"
            db.session.commit()

            print(f"[Pipeline] Analysis {analysis_id} completed in {analysis.processing_time_seconds}s")

        except Exception as e:
            print(f"[Pipeline] Error for analysis {analysis_id}: {e}")
            import traceback
            traceback.print_exc()
            analysis.status = "failed"
            analysis.error_message = str(e)
            analysis.current_step = "failed"
            db.session.commit()


@doctor_bp.route("/dashboard")
@doctor_required
def dashboard():
    """Doctor dashboard — stats and recent analyses."""
    if current_user.role == "admin":
        analyses = Analysis.query.order_by(Analysis.created_at.desc()).all()
    else:
        analyses = Analysis.query.filter_by(doctor_id=current_user.id).order_by(Analysis.created_at.desc()).all()

    total = len(analyses)
    completed = [a for a in analyses if a.status == "complete"]
    tumor_count = sum(1 for a in completed if a.tumor_detected)
    tumor_rate = round((tumor_count / len(completed) * 100), 1) if completed else 0
    avg_conf = round(sum(a.confidence_score or 0 for a in completed) / len(completed), 4) if completed else 0

    week_ago = datetime.utcnow() - timedelta(days=7)
    recent_count = sum(1 for a in analyses if a.created_at and a.created_at >= week_ago)

    stats = {
        "total": total,
        "tumor_rate": tumor_rate,
        "avg_confidence": avg_conf,
        "recent_count": recent_count,
    }

    recent_analyses = analyses[:10]

    return render_template("doctor/dashboard.html", stats=stats, analyses=recent_analyses)


@doctor_bp.route("/new")
@doctor_required
def new_analysis():
    """New analysis form page."""
    return render_template("doctor/new_analysis.html")


@doctor_bp.route("/upload", methods=["POST"])
@csrf_exempt
@doctor_required
def upload():
    """Handle MRI file upload and start analysis pipeline."""
    # Check file
    if "mri_file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["mri_file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    # Validate file extension
    from utils.image_utils import allowed_file, validate_file_type
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Only JPG, PNG, and DICOM files are allowed."}), 400

    # Save file
    upload_folder = current_app.config["UPLOAD_FOLDER"]
    os.makedirs(upload_folder, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ext = file.filename.rsplit(".", 1)[1].lower()
    safe_filename = f"mri_{current_user.id}_{timestamp}.{ext}"
    file_path = os.path.join(upload_folder, safe_filename)
    file.save(file_path)

    # Validate magic bytes
    try:
        validate_file_type(file_path)
    except ValueError as e:
        os.remove(file_path)
        return jsonify({"error": str(e)}), 400

    # Create patient record
    patient_name = request.form.get("patient_name", "Unknown Patient").strip()
    patient_age = request.form.get("patient_age", type=int)
    patient_gender = request.form.get("patient_gender", "").strip()
    patient_id_code = request.form.get("patient_id_code", "").strip()
    patient_notes = request.form.get("patient_notes", "").strip()

    patient = Patient(
        doctor_id=current_user.id,
        name=patient_name,
        age=patient_age,
        gender=patient_gender,
        patient_id_code=patient_id_code,
        notes=patient_notes,
    )
    db.session.add(patient)
    db.session.flush()  # Get patient.id

    # Create analysis record
    analysis = Analysis(
        doctor_id=current_user.id,
        patient_id=patient.id,
        original_image_path=safe_filename,
        status="pending",
        current_step="queued",
    )
    db.session.add(analysis)
    db.session.commit()

    # Start background pipeline
    app = current_app._get_current_object()
    thread = threading.Thread(target=_run_pipeline, args=(app, analysis.id))
    thread.daemon = True
    thread.start()

    return jsonify({
        "analysis_id": analysis.id,
        "status": "pending",
        "message": "Analysis started. Pipeline is running.",
    })


@doctor_bp.route("/preview_instant", methods=["POST"])
@csrf_exempt
@doctor_required
def preview_instant():
    """Extract a quick preview image from an uploaded H5 or DICOM file without creating an analysis."""
    if "mri_file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
        
    file = request.files["mri_file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
        
    ext = file.filename.rsplit(".", 1)[-1].lower()
    
    import tempfile
    import time
    from utils.image_utils import validate_file_type
    
    # Create temp file with proper cleanup
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, f"preview_{os.urandom(8).hex()}.{ext}")
    
    try:
        # Save file to temp location
        file.save(temp_path)
        time.sleep(0.1)  # Allow OS to release file locks
        
        # Validate file type
        try:
            validate_file_type(temp_path)
        except Exception as e:
            print(f"[Preview] Validation error: {e}")
            # Continue anyway - validation might not be critical for preview
            
        img_array = None
        
        # Retry logic for file access
        max_retries = 3
        for attempt in range(max_retries):
            try:
                if ext == 'h5':
                    from utils.image_utils import extract_h5_image
                    img_array = extract_h5_image(temp_path)
                    
                elif ext in ('dcm', 'dicom'):
                    import pydicom
                    
                    # Read file into memory to avoid locking
                    with open(temp_path, 'rb') as f:
                        dicom_bytes = f.read()
                    
                    from io import BytesIO
                    ds = pydicom.dcmread(BytesIO(dicom_bytes))
                    pixel_array = ds.pixel_array.astype(np.float32)
                    
                    # Handle 3D arrays (take first slice)
                    if pixel_array.ndim == 3:
                        pixel_array = pixel_array[:, :, 0]
                    
                    # Normalize to 0-255
                    min_val = np.min(pixel_array)
                    max_val = np.max(pixel_array)
                    if max_val > min_val:
                        img_array = ((pixel_array - min_val) / (max_val - min_val)) * 255
                    else:
                        img_array = np.zeros_like(pixel_array) + 128
                    img_array = img_array.astype(np.uint8)
                
                break  # Success, exit retry loop
                
            except (IOError, OSError) as e:
                if attempt < max_retries - 1:
                    time.sleep(0.5)  # Wait before retry
                    continue
                else:
                    raise
                
        if img_array is None:
            return jsonify({"error": "Could not extract image from file"}), 400
            
        # Convert to PNG and return
        from PIL import Image
        from io import BytesIO
        
        img = Image.fromarray(img_array)
        img_io = BytesIO()
        img.save(img_io, 'PNG')
        img_io.seek(0)
        
        response = send_file(img_io, mimetype='image/png', as_attachment=False)
        return response
        
    except Exception as e:
        print(f"[Preview] Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Failed to generate preview: {str(e)[:100]}"}), 500
        
    finally:
        # Clean up temp file
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except Exception:
            pass


@doctor_bp.route("/preview/<int:analysis_id>", methods=["GET"])
@doctor_required
def get_preview(analysis_id):
    """Get a PNG preview of the uploaded file (for H5 files)."""
    analysis = Analysis.query.get_or_404(analysis_id)
    
    if analysis.doctor_id != current_user.id and current_user.role != "admin":
        return jsonify({"error": "Access denied"}), 403
    
    upload_folder = current_app.config["UPLOAD_FOLDER"]
    analysis_dir = os.path.join(upload_folder, f"analysis_{analysis_id}")
    
    # Try to find the raw input file
    raw_input_h5 = os.path.join(analysis_dir, "raw_input.h5")
    raw_input_dcm = os.path.join(analysis_dir, "raw_input.dcm")
    
    file_path = None
    if os.path.exists(raw_input_h5):
        file_path = raw_input_h5
    elif os.path.exists(raw_input_dcm):
        file_path = raw_input_dcm
    
    if not file_path:
        return jsonify({"error": "Raw input file not found"}), 404
    
    # Extract image from H5/DICOM
    try:
        if file_path.lower().endswith('.h5'):
            from utils.image_utils import extract_h5_image
            img_array = extract_h5_image(file_path)
        elif file_path.lower().endswith('.dcm'):
            import pydicom
            ds = pydicom.dcmread(file_path)
            pixel_array = ds.pixel_array.astype(np.float32)
            if pixel_array.ndim == 3:
                pixel_array = pixel_array[:, :, 0]
            
            # Normalize to 0-255
            min_val = np.min(pixel_array)
            max_val = np.max(pixel_array)
            if max_val > min_val:
                img_array = ((pixel_array - min_val) / (max_val - min_val)) * 255
            else:
                img_array = np.zeros_like(pixel_array) + 128
            img_array = img_array.astype(np.uint8)
        else:
            return jsonify({"error": "Unsupported file format"}), 400
            
        if img_array is None:
            return jsonify({"error": "Could not extract image"}), 400
        
        # Convert to PIL Image
        from PIL import Image
        import io
        
        img = Image.fromarray(img_array)
        img_io = io.BytesIO()
        img.save(img_io, 'PNG')
        img_io.seek(0)
        
        return send_file(img_io, mimetype='image/png', as_attachment=False)
    
    except Exception as e:
        print(f"[Preview] Error: {e}")
        return jsonify({"error": str(e)}), 500


@doctor_bp.route("/analyze/<int:analysis_id>")
@doctor_required
def analyze_status(analysis_id):
    """Poll endpoint for analysis status."""
    analysis = Analysis.query.get_or_404(analysis_id)

    # Security: only allow own analyses (or admin)
    if analysis.doctor_id != current_user.id and current_user.role != "admin":
        return jsonify({"error": "Access denied"}), 403

    steps_complete = []
    step_order = ["cv", "reasoning", "risk", "referral", "complete"]
    current_step = analysis.current_step or "queued"

    if current_step == "complete":
        steps_complete = ["cv", "reasoning", "risk", "referral"]
    elif current_step == "failed":
        steps_complete = []
    else:
        idx = step_order.index(current_step) if current_step in step_order else 0
        steps_complete = step_order[:idx]

    return jsonify({
        "status": analysis.status,
        "current_step": current_step,
        "steps_complete": steps_complete,
        "error_message": analysis.error_message,
    })


@doctor_bp.route("/result/<int:analysis_id>")
@doctor_required
def result(analysis_id):
    """Render analysis result page."""
    analysis = Analysis.query.get_or_404(analysis_id)

    if analysis.doctor_id != current_user.id and current_user.role != "admin":
        flash("Access denied.", "error")
        return redirect(url_for("doctor.dashboard"))

    patient = Patient.query.get(analysis.patient_id)

    # Parse JSON fields
    reasoning = {}
    if analysis.clinical_reasoning:
        try:
            reasoning = json.loads(analysis.clinical_reasoning)
        except (json.JSONDecodeError, TypeError):
            reasoning = {"clinical_interpretation": analysis.clinical_reasoning}

    tests = []
    if analysis.recommended_tests:
        try:
            tests = json.loads(analysis.recommended_tests)
        except (json.JSONDecodeError, TypeError):
            tests = [analysis.recommended_tests]

    treatments = []
    if analysis.treatment_suggestions:
        try:
            treatments = json.loads(analysis.treatment_suggestions)
        except (json.JSONDecodeError, TypeError):
            treatments = [analysis.treatment_suggestions]

    return render_template(
        "doctor/result.html",
        analysis=analysis,
        patient=patient,
        reasoning=reasoning,
        tests=tests,
        treatments=treatments,
    )


@doctor_bp.route("/history")
@doctor_required
def history():
    """Paginated list of doctor's analyses."""
    page = request.args.get("page", 1, type=int)
    per_page = 15

    if current_user.role == "admin":
        pagination = Analysis.query.order_by(Analysis.created_at.desc())\
            .paginate(page=page, per_page=per_page, error_out=False)
    else:
        pagination = Analysis.query.filter_by(doctor_id=current_user.id)\
            .order_by(Analysis.created_at.desc())\
            .paginate(page=page, per_page=per_page, error_out=False)

    # Preload patients for display
    patient_ids = [a.patient_id for a in pagination.items]
    patients = {p.id: p for p in Patient.query.filter(Patient.id.in_(patient_ids)).all()}

    return render_template(
        "doctor/history.html",
        analyses=pagination.items,
        patients=patients,
        pagination=pagination,
    )


@doctor_bp.route("/report/<int:analysis_id>")
@doctor_required
def report(analysis_id):
    """Generate and download PDF report."""
    analysis = Analysis.query.get_or_404(analysis_id)

    if analysis.doctor_id != current_user.id and current_user.role != "admin":
        flash("Access denied.", "error")
        return redirect(url_for("doctor.dashboard"))

    if analysis.status != "complete":
        flash("Analysis is not yet complete.", "error")
        return redirect(url_for("doctor.dashboard"))

    patient = Patient.query.get(analysis.patient_id)
    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    from utils.pdf_generator import generate_pdf_report

    report_dir = os.path.join(base_path, "static", "reports")
    pdf_path = generate_pdf_report(analysis, patient, current_user, base_path, report_dir)

    # Save report record
    rel_path = os.path.relpath(pdf_path, os.path.join(base_path, "static"))
    report_record = Report(
        analysis_id=analysis.id,
        doctor_id=current_user.id,
        report_path=rel_path,
    )
    db.session.add(report_record)
    db.session.commit()

    return send_file(pdf_path, as_attachment=True, download_name=os.path.basename(pdf_path))
