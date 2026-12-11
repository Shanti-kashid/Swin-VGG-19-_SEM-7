/* ==========================================
   Main JavaScript — Swin Transformer App
   ========================================== */

document.addEventListener('DOMContentLoaded', function() {
    // Mobile sidebar toggle
    const sidebarToggle = document.getElementById('sidebarToggle');
    const sidebar = document.getElementById('sidebar');
    const overlay = document.getElementById('sidebarOverlay');

    if (sidebarToggle) {
        sidebarToggle.addEventListener('click', function() {
            sidebar.classList.toggle('show');
            overlay.classList.toggle('show');
        });
    }

    if (overlay) {
        overlay.addEventListener('click', function() {
            sidebar.classList.remove('show');
            overlay.classList.remove('show');
        });
    }
});

/* ==========================================
   Loading Overlay
   ========================================== */

function showLoading(msg) {
    let overlay = document.getElementById('loadingOverlay');
    if (!overlay) {
        overlay = document.createElement('div');
        overlay.id = 'loadingOverlay';
        overlay.className = 'loading-overlay';
        overlay.innerHTML = `
            <div class="loading-spinner mb-3"></div>
            <p class="fw-bold text-secondary" id="loadingMsg">${msg || 'Processing...'}</p>
        `;
        document.body.appendChild(overlay);
    } else {
        const m = document.getElementById('loadingMsg');
        if (m) m.textContent = msg || 'Processing...';
    }
    overlay.classList.add('show');
}

function hideLoading() {
    const overlay = document.getElementById('loadingOverlay');
    if (overlay) overlay.classList.remove('show');
}

/* ==========================================
   Chart Helpers
   ========================================== */

function createBarChart(canvasId, labels, datasets, options) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return null;

    return new Chart(ctx, {
        type: 'bar',
        data: { labels: labels, datasets: datasets },
        options: Object.assign({
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'top' }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    title: { display: true, text: 'Score (%)' }
                }
            }
        }, options || {})
    });
}

function createLineChart(canvasId, labels, datasets, options) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return null;

    return new Chart(ctx, {
        type: 'line',
        data: { labels: labels, datasets: datasets },
        options: Object.assign({
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            plugins: { legend: { position: 'top' } }
        }, options || {})
    });
}

function createDoughnutChart(canvasId, labels, data, colors) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return null;

    return new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: data,
                backgroundColor: colors || [
                    '#243B64', '#3D5184', '#0DD79A', '#f39c12',
                    '#e74c3c', '#3498db', '#9b59b6', '#1abc9c'
                ],
                borderWidth: 2,
                borderColor: '#fff'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { padding: 12, font: { size: 11 } }
                }
            }
        }
    });
}

/* ==========================================
   Confusion Matrix Heatmap (Canvas)
   ========================================== */

function drawConfusionMatrix(canvasId, labels, matrix) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const n = labels.length;
    const cellSize = Math.min(50, (canvas.width - 100) / n);
    const offsetX = 80;
    const offsetY = 40;

    canvas.width = offsetX + n * cellSize + 20;
    canvas.height = offsetY + n * cellSize + 60;

    const maxVal = Math.max(...matrix.flat());

    ctx.font = '11px Segoe UI, sans-serif';
    ctx.textAlign = 'center';

    for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
            const val = matrix[i][j];
            const intensity = maxVal > 0 ? val / maxVal : 0;
            const r = Math.round(255 - intensity * 200);
            const g = Math.round(255 - intensity * 130);
            const b = 255;

            ctx.fillStyle = `rgb(${r},${g},${b})`;
            ctx.fillRect(offsetX + j * cellSize, offsetY + i * cellSize, cellSize - 1, cellSize - 1);

            ctx.fillStyle = intensity > 0.6 ? '#fff' : '#333';
            ctx.fillText(val, offsetX + j * cellSize + cellSize / 2, offsetY + i * cellSize + cellSize / 2 + 4);
        }
    }

    // Labels
    ctx.fillStyle = '#243B64';
    ctx.font = '10px Segoe UI, sans-serif';
    ctx.textAlign = 'right';
    for (let i = 0; i < n; i++) {
        ctx.fillText(labels[i], offsetX - 5, offsetY + i * cellSize + cellSize / 2 + 4);
    }

    ctx.textAlign = 'center';
    for (let j = 0; j < n; j++) {
        ctx.save();
        ctx.translate(offsetX + j * cellSize + cellSize / 2, offsetY + n * cellSize + 8);
        ctx.rotate(-Math.PI / 4);
        ctx.fillText(labels[j], 0, 0);
        ctx.restore();
    }
}

