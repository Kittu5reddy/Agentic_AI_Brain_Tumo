/**
 * Dashboard.js — Doctor dashboard interactions
 */
(function() {
    'use strict';

    // Animate stat values on load
    document.querySelectorAll('.stat-value').forEach(el => {
        el.style.opacity = '0';
        el.style.transform = 'translateY(10px)';
        setTimeout(() => {
            el.style.transition = 'all 0.5s ease';
            el.style.opacity = '1';
            el.style.transform = 'translateY(0)';
        }, 200);
    });

    // Add hover effect to table rows
    document.querySelectorAll('.data-table tbody tr').forEach(row => {
        row.style.cursor = 'default';
    });

})();
