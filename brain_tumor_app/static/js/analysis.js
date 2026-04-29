/**
 * Analysis.js — MRI upload with drag-and-drop, live preview, and polling
 */
(function() {
    'use strict';

    // DOM references
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const previewCard = document.getElementById('preview-card');
    const previewImage = document.getElementById('preview-image');
    const previewFilename = document.getElementById('preview-filename');
    const previewSize = document.getElementById('preview-size');
    const previewFormat = document.getElementById('preview-format');
    const dicomNotice = document.getElementById('dicom-notice');
    const clearFileBtn = document.getElementById('clear-file');
    const startBtn = document.getElementById('start-analysis-btn');
    const uploadSection = document.getElementById('upload-section');
    const progressSection = document.getElementById('progress-section');
    const progressStatus = document.getElementById('progress-status');
    const progressError = document.getElementById('progress-error');
    const errorMessage = document.getElementById('error-message');
    const retryBtn = document.getElementById('retry-btn');

    let selectedFile = null;
    let pollingInterval = null;

    // ── Drag & Drop ──────────────────────────────────────────
    if (dropZone) {
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, e => {
                e.preventDefault();
                e.stopPropagation();
            });
        });

        ['dragenter', 'dragover'].forEach(eventName => {
            dropZone.addEventListener(eventName, () => dropZone.classList.add('drag-over'));
        });

        ['dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, () => dropZone.classList.remove('drag-over'));
        });

        dropZone.addEventListener('drop', e => {
            const files = e.dataTransfer.files;
            if (files.length > 0) handleFile(files[0]);
        });

        dropZone.addEventListener('click', e => {
            if (e.target.tagName !== 'LABEL' && e.target.tagName !== 'INPUT') {
                fileInput.click();
            }
        });
    }

    // File input change
    if (fileInput) {
        fileInput.addEventListener('change', e => {
            if (e.target.files.length > 0) handleFile(e.target.files[0]);
        });
    }

    // Clear file
    if (clearFileBtn) {
        clearFileBtn.addEventListener('click', () => {
            clearFile();
        });
    }

    // ── File Handler ─────────────────────────────────────────
    function handleFile(file) {
        const allowedExtensions = ['jpg', 'jpeg', 'png', 'dcm', 'dicom', 'h5'];
        const ext = file.name.split('.').pop().toLowerCase();

        if (!allowedExtensions.includes(ext)) {
            alert('Invalid file type. Please upload JPG, PNG, DICOM, or H5 files only.');
            return;
        }

        if (file.size > 50 * 1024 * 1024) {
            alert('File too large. Maximum size is 50MB.');
            return;
        }

        selectedFile = file;
        showPreview(file);
        updateStartButton();
    }

    function showPreview(file) {
        const ext = file.name.split('.').pop().toLowerCase();
        const isDicom = ['dcm', 'dicom'].includes(ext);
        const isH5 = ext === 'h5';

        previewFilename.textContent = file.name;
        previewSize.textContent = formatFileSize(file.size);
        previewFormat.textContent = isDicom ? 'DICOM' : (isH5 ? 'HDF5' : ext.toUpperCase());

        if (isDicom || isH5) {
            previewImage.classList.add('hidden');
            dicomNotice.innerHTML = `
                <div class="spinner" style="width: 20px; height: 20px; margin: 0 auto 10px; border-width: 2px;"></div>
                <p>Generating preview...</p>
            `;
            dicomNotice.classList.remove('hidden');

            const formData = new FormData();
            formData.append('mri_file', file);

            // Get CSRF token from meta tag or hidden input
            let csrfToken = document.querySelector('meta[name="csrf-token"]')?.content;
            if (!csrfToken) {
                const csrfInput = document.querySelector('input[name="csrf_token"]');
                csrfToken = csrfInput ? csrfInput.value : null;
            }

            const headers = {};
            if (csrfToken) {
                headers['X-CSRFToken'] = csrfToken;
            }

            fetch('/doctor/preview_instant', {
                method: 'POST',
                body: formData,
                headers: headers
            })
            .then(res => {
                if (!res.ok) {
                    // Try to parse error message
                    return res.json().then(data => {
                        throw new Error(data.error || `HTTP ${res.status}`);
                    }).catch(() => {
                        throw new Error(`Preview failed (HTTP ${res.status})`);
                    });
                }
                return res.blob();
            })
            .then(blob => {
                const imageUrl = URL.createObjectURL(blob);
                previewImage.src = imageUrl;
                previewImage.classList.remove('hidden');
                dicomNotice.classList.add('hidden');
            })
            .catch(err => {
                console.error('Preview error:', err);
                dicomNotice.innerHTML = `
                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>
                    <p>${ext.toUpperCase()} file — preview will generate after upload</p>
                `;
            });
        } else {
            // Show image preview
            const reader = new FileReader();
            reader.onload = e => {
                previewImage.src = e.target.result;
                previewImage.classList.remove('hidden');
            };
            reader.readAsDataURL(file);
            dicomNotice.classList.add('hidden');
        }

        dropZone.classList.add('hidden');
        previewCard.classList.remove('hidden');
    }

    function clearFile() {
        selectedFile = null;
        fileInput.value = '';
        previewImage.src = '';
        dropZone.classList.remove('hidden');
        previewCard.classList.add('hidden');
        updateStartButton();
    }

    function updateStartButton() {
        const patientName = document.getElementById('patient-name').value.trim();
        startBtn.disabled = !(selectedFile && patientName);
    }

    // Listen to patient name input
    const patientNameInput = document.getElementById('patient-name');
    if (patientNameInput) {
        patientNameInput.addEventListener('input', updateStartButton);
    }

    // ── Start Analysis ───────────────────────────────────────
    if (startBtn) {
        startBtn.addEventListener('click', async () => {
            if (!selectedFile) return;

            const patientName = document.getElementById('patient-name').value.trim();
            if (!patientName) {
                alert('Please enter the patient name.');
                return;
            }

            // Build form data
            const formData = new FormData();
            formData.append('mri_file', selectedFile);
            formData.append('patient_name', patientName);
            formData.append('patient_age', document.getElementById('patient-age').value || '');
            formData.append('patient_gender', document.getElementById('patient-gender').value || '');
            formData.append('patient_id_code', document.getElementById('patient-id').value || '');
            formData.append('patient_notes', document.getElementById('patient-notes').value || '');

            // Show loading state
            startBtn.disabled = true;
            startBtn.innerHTML = '<div class="spinner"></div><span>Uploading...</span>';

            // Get CSRF token from meta tag or hidden input
            let csrfToken = document.querySelector('meta[name="csrf-token"]')?.content;
            if (!csrfToken) {
                const csrfInput = document.querySelector('input[name="csrf_token"]');
                csrfToken = csrfInput ? csrfInput.value : null;
            }

            const headers = {};
            if (csrfToken) {
                headers['X-CSRFToken'] = csrfToken;
            }

            try {
                const response = await fetch('/doctor/upload', {
                    method: 'POST',
                    body: formData,
                    headers: headers,
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.error || 'Upload failed');
                }

            // Load preview for H5/DICOM files
            const ext = selectedFile.name.split('.').pop().toLowerCase();
            if (['h5', 'dcm', 'dicom'].includes(ext)) {
                loadPreviewImage(data.analysis_id);
            }

                startPolling(data.analysis_id);

            } catch (err) {
                alert('Error: ' + err.message);
                startBtn.disabled = false;
                startBtn.innerHTML = `
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polygon points="10,8 16,12 10,16"/></svg>
                    <span>Start Analysis</span>
                `;
            }
        });
    }

    // ── Progress Section ─────────────────────────────────────
    function showProgressSection() {
        uploadSection.classList.add('hidden');
        progressSection.classList.remove('hidden');
        progressError.classList.add('hidden');
        progressStatus.classList.remove('hidden');
    }

    function startPolling(analysisId) {
        pollingInterval = setInterval(async () => {
            try {
                const response = await fetch(`/doctor/analyze/${analysisId}`);
                const data = await response.json();

                updateProgress(data);

                if (data.status === 'complete') {
                    clearInterval(pollingInterval);
                    // Brief delay to show final state, then redirect
                    setTimeout(() => {
                        window.location.href = `/doctor/result/${analysisId}`;
                    }, 1000);
                }

                if (data.status === 'failed') {
                    clearInterval(pollingInterval);
                    showError(data.error_message || 'Analysis failed. Please try again.');
                }

            } catch (err) {
                console.error('Polling error:', err);
            }
        }, 2000);
    }

    function updateProgress(data) {
        const steps = ['cv', 'reasoning', 'risk', 'referral'];
        const stepsComplete = data.steps_complete || [];
        const currentStep = data.current_step;

        steps.forEach(step => {
            const el = document.getElementById(`step-${step}`);
            if (!el) return;

            el.classList.remove('complete', 'active');

            if (stepsComplete.includes(step)) {
                el.classList.add('complete');
            } else if (currentStep === step) {
                el.classList.add('active');
            }
        });

        // Update status text
        const statusTexts = {
            'queued': 'Initializing pipeline...',
            'cv': 'Running CV Agent — Segmenting tumor regions...',
            'reasoning': 'Running Reasoning Agent — Generating clinical insights...',
            'risk': 'Running Risk Agent — Assessing severity level...',
            'referral': 'Running Referral Agent — Preparing recommendations...',
            'complete': 'Analysis complete! Redirecting...',
        };

        const statusSpan = progressStatus.querySelector('span');
        if (statusSpan && statusTexts[currentStep]) {
            statusSpan.textContent = statusTexts[currentStep];
        }

        if (data.status === 'complete') {
            progressStatus.querySelector('.spinner').style.borderTopColor = 'var(--green)';
            if (statusSpan) statusSpan.textContent = 'Analysis complete! Redirecting...';
        }
    }

    function showError(message) {
        progressStatus.classList.add('hidden');
        progressError.classList.remove('hidden');
        errorMessage.textContent = message;
    }

    // Retry button
    if (retryBtn) {
        retryBtn.addEventListener('click', () => {
            window.location.reload();
        });
    }

    // ── Load Preview Image ────────────────────────────────────
    async function loadPreviewImage(analysisId) {
        try {
            const response = await fetch(`/doctor/preview/${analysisId}`);
            if (response.ok) {
                const blob = await response.blob();
                const imageUrl = URL.createObjectURL(blob);
                
                // Find the preview image in the progress section and update it
                // For now, we'll update the one in the upload section if visible
                setTimeout(() => {
                    const previewImg = document.getElementById('preview-image');
                    if (previewImg) {
                        previewImg.src = imageUrl;
                        previewImg.classList.remove('hidden');
                        document.getElementById('dicom-notice').classList.add('hidden');
                    }
                }, 500);
            }
        } catch (err) {
            console.error('Error loading preview:', err);
        }
    }

    // ── Utilities ────────────────────────────────────────────
    function formatFileSize(bytes) {
        if (bytes < 1024) return bytes + ' B';
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
        return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
    }

})();
