/**
 * Admin.js — Chart.js graphs + metrics loading
 */
(function() {
    'use strict';

    // Chart.js defaults for dark theme
    Chart.defaults.color = '#9ca3af';
    Chart.defaults.borderColor = 'rgba(255, 255, 255, 0.06)';
    Chart.defaults.font.family = "'Inter', sans-serif";

    // Color palette
    const colors = {
        cyan: '#06b6d4',
        cyanAlpha: 'rgba(6, 182, 212, 0.2)',
        purple: '#8b5cf6',
        purpleAlpha: 'rgba(139, 92, 246, 0.2)',
        green: '#10b981',
        greenAlpha: 'rgba(16, 185, 129, 0.2)',
        red: '#ef4444',
        redAlpha: 'rgba(239, 68, 68, 0.2)',
        yellow: '#f59e0b',
        yellowAlpha: 'rgba(245, 158, 11, 0.2)',
        orange: '#f97316',
        orangeAlpha: 'rgba(249, 115, 22, 0.2)',
    };

    // Fetch metrics and build charts
    fetchMetrics();

    async function fetchMetrics() {
        try {
            const response = await fetch('/admin/metrics');
            const data = await response.json();
            updateMetricCards(data);
            buildCharts(data);
            buildActivityFeed(data.recent_activity);
        } catch (err) {
            console.error('Failed to fetch metrics:', err);
        }
    }

    function updateMetricCards(data) {
        animateValue('metric-total-users', data.total_users);
        animateValue('metric-total-analyses', data.total_analyses);
        animateValue('metric-tumor-rate', data.tumor_detection_rate + '%');
        animateValue('metric-avg-confidence', data.avg_confidence.toFixed(4));
        animateValue('metric-high-severity', data.high_severity_cases);
        animateValue('metric-avg-time', data.avg_processing_time.toFixed(1) + 's');
    }

    function animateValue(elementId, value) {
        const el = document.getElementById(elementId);
        if (el) {
            el.style.opacity = '0';
            el.style.transform = 'translateY(10px)';
            setTimeout(() => {
                el.textContent = value;
                el.style.transition = 'all 0.5s ease';
                el.style.opacity = '1';
                el.style.transform = 'translateY(0)';
            }, 200);
        }
    }

    function buildCharts(data) {
        // 1. Line chart: Analyses per day (last 30 days)
        const dailyLabels = Object.keys(data.daily_analyses).map(d => d.substring(5)); // MM-DD
        const dailyValues = Object.values(data.daily_analyses);

        new Chart(document.getElementById('chart-daily-analyses'), {
            type: 'line',
            data: {
                labels: dailyLabels,
                datasets: [{
                    label: 'Analyses',
                    data: dailyValues,
                    borderColor: colors.cyan,
                    backgroundColor: colors.cyanAlpha,
                    borderWidth: 2,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 3,
                    pointBackgroundColor: colors.cyan,
                    pointBorderColor: colors.cyan,
                    pointHoverRadius: 6,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        ticks: { stepSize: 1 },
                        grid: { color: 'rgba(255,255,255,0.04)' },
                    },
                    x: {
                        grid: { display: false },
                        ticks: { maxTicksLimit: 10 },
                    },
                },
            },
        });

        // 2. Doughnut chart: Severity distribution
        new Chart(document.getElementById('chart-severity'), {
            type: 'doughnut',
            data: {
                labels: ['Low', 'Medium', 'High'],
                datasets: [{
                    data: [
                        data.severity_distribution.Low,
                        data.severity_distribution.Medium,
                        data.severity_distribution.High,
                    ],
                    backgroundColor: [colors.green, colors.yellow, colors.red],
                    borderColor: ['transparent', 'transparent', 'transparent'],
                    borderWidth: 0,
                    hoverOffset: 8,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: '65%',
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: { padding: 16, usePointStyle: true, pointStyle: 'circle' },
                    },
                },
            },
        });

        // 3. Doughnut chart: Tumor detected vs not
        new Chart(document.getElementById('chart-tumor-detection'), {
            type: 'doughnut',
            data: {
                labels: ['Tumor Detected', 'No Tumor'],
                datasets: [{
                    data: [data.tumor_vs_no_tumor.tumor, data.tumor_vs_no_tumor.no_tumor],
                    backgroundColor: [colors.red, colors.green],
                    borderWidth: 0,
                    hoverOffset: 8,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: '65%',
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: { padding: 16, usePointStyle: true, pointStyle: 'circle' },
                    },
                },
            },
        });

        // 4. Bar chart: Analyses per doctor (top 10)
        const doctorLabels = Object.keys(data.top_doctors);
        const doctorValues = Object.values(data.top_doctors);

        new Chart(document.getElementById('chart-doctors'), {
            type: 'bar',
            data: {
                labels: doctorLabels,
                datasets: [{
                    label: 'Analyses',
                    data: doctorValues,
                    backgroundColor: colors.purpleAlpha,
                    borderColor: colors.purple,
                    borderWidth: 1,
                    borderRadius: 6,
                    barThickness: 40,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        ticks: { stepSize: 1 },
                        grid: { color: 'rgba(255,255,255,0.04)' },
                    },
                    x: {
                        grid: { display: false },
                    },
                },
            },
        });

        // 5. Bar chart: Urgency distribution
        new Chart(document.getElementById('chart-urgency'), {
            type: 'bar',
            data: {
                labels: ['Immediate', 'Moderate', 'Routine'],
                datasets: [{
                    label: 'Count',
                    data: [
                        data.urgency_distribution.Immediate,
                        data.urgency_distribution.Moderate,
                        data.urgency_distribution.Routine,
                    ],
                    backgroundColor: [colors.redAlpha, colors.yellowAlpha, colors.cyanAlpha],
                    borderColor: [colors.red, colors.yellow, colors.cyan],
                    borderWidth: 1,
                    borderRadius: 6,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        ticks: { stepSize: 1 },
                        grid: { color: 'rgba(255,255,255,0.04)' },
                    },
                    x: {
                        grid: { display: false },
                    },
                },
            },
        });

        // 6. Line chart: Avg confidence over time
        const confLabels = Object.keys(data.avg_confidence_over_time).map(d => d.substring(5));
        const confValues = Object.values(data.avg_confidence_over_time).map(v => v || null);

        new Chart(document.getElementById('chart-confidence-time'), {
            type: 'line',
            data: {
                labels: confLabels,
                datasets: [{
                    label: 'Avg Confidence',
                    data: confValues,
                    borderColor: colors.purple,
                    backgroundColor: colors.purpleAlpha,
                    borderWidth: 2,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 3,
                    pointBackgroundColor: colors.purple,
                    spanGaps: true,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                },
                scales: {
                    y: {
                        min: 0,
                        max: 1,
                        grid: { color: 'rgba(255,255,255,0.04)' },
                    },
                    x: {
                        grid: { display: false },
                        ticks: { maxTicksLimit: 10 },
                    },
                },
            },
        });
    }

    // ── Activity Feed ────────────────────────────────────────
    function buildActivityFeed(activities) {
        const container = document.getElementById('activity-feed');
        if (!container) return;

        if (!activities || activities.length === 0) {
            container.innerHTML = '<div class="loading-state"><span>No recent activity</span></div>';
            return;
        }

        container.innerHTML = activities.map((a, i) => {
            const dotClass = a.status === 'complete'
                ? (a.tumor_detected ? 'tumor' : 'clear')
                : 'pending';

            const severityBadge = a.severity
                ? `<span class="badge badge-${a.severity === 'High' ? 'red' : (a.severity === 'Medium' ? 'yellow' : 'green')}">${a.severity}</span>`
                : '';

            const statusBadge = `<span class="badge badge-${a.status === 'complete' ? 'green' : (a.status === 'pending' ? 'yellow' : 'red')}">${a.status}</span>`;

            return `
                <div class="activity-item" style="animation-delay: ${i * 0.05}s">
                    <div class="activity-dot ${dotClass}"></div>
                    <div class="activity-info">
                        <div class="activity-main">
                            <span class="activity-doctor">${a.doctor}</span> analyzed
                            <span class="activity-patient">${a.patient}</span>
                        </div>
                        <div class="activity-badges">
                            ${statusBadge}
                            ${severityBadge}
                        </div>
                    </div>
                    <span class="activity-time">${a.created_at}</span>
                </div>
            `;
        }).join('');
    }

})();
