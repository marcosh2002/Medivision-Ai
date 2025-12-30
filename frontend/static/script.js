// Global Variables
let riskChart = null;
let confidenceChart = null;
let predictionHistory = [];
let historyIndex = 0;

// CLEAR BUTTON - Attach event listener immediately
window.addEventListener('DOMContentLoaded', function() {
    const clearBtn = document.getElementById('clearBtn');
    if (clearBtn) {
        clearBtn.addEventListener('click', function(e) {
            e.preventDefault();
            e.stopPropagation();
            clearForm();
            console.log('✅ Clear button clicked - form reset with default values');
        });
    }
});

// Loading Indicator
function showLoading(element, show = true) {
    if (show) {
        element.innerHTML = '<div class="loading-spinner"><i class="fas fa-spinner fa-spin"></i> Processing...</div>';
        element.style.display = 'block';
    } else {
        element.innerHTML = '';
        element.style.display = 'none';
    }
}

// Notification System
function showNotification(message, type = 'info') {
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.innerHTML = `
        <div class="notification-content">
            <span>${message}</span>
            <button class="notification-close">&times;</button>
        </div>
    `;
    
    document.body.appendChild(notification);
    
    notification.querySelector('.notification-close').addEventListener('click', () => {
        notification.remove();
    });
    
    setTimeout(() => {
        notification.remove();
    }, 5000);
}

// Navigation
document.querySelectorAll('.nav-link').forEach(link => {
    link.addEventListener('click', (e) => {
        e.preventDefault();
        const sectionName = link.getAttribute('data-section');
        openSection(sectionName);
    });
});

function openSection(sectionName) {
    // Hide all sections
    document.querySelectorAll('.section').forEach(section => {
        section.classList.remove('active');
    });

    // Remove active class from all nav links
    document.querySelectorAll('.nav-link').forEach(link => {
        link.classList.remove('active');
    });

    // Show selected section
    const section = document.getElementById(sectionName);
    if (section) {
        section.classList.add('active');
    }

    // Update nav link
    const activeLink = document.querySelector(`[data-section="${sectionName}"]`);
    if (activeLink) {
        activeLink.classList.add('active');
    }

    // Initialize charts if on dashboard
    if (sectionName === 'dashboard') {
        setTimeout(() => {
            initializeCharts();
        }, 100);
    }
}

function scrollToSection(sectionName) {
    openSection(sectionName);
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

// Form Validation & Hints with Enhanced Feedback
const inputFields = {
    glucose: { min: 70, max: 140, ideal: 'Normal (70-100)' },
    blood_pressure: { min: 60, max: 80, ideal: 'Normal (≤80)' },
    bmi: { min: 18.5, max: 24.9, ideal: 'Healthy (18.5-24.9)' }
};

Object.keys(inputFields).forEach(fieldId => {
    const input = document.getElementById(fieldId);
    if (input) {
        input.addEventListener('input', () => {
            const value = parseFloat(input.value);
            const config = inputFields[fieldId];
            const hintElement = document.getElementById(fieldId + 'Hint');
            
            if (hintElement) {
                if (isNaN(value)) {
                    hintElement.textContent = '';
                } else if (value < config.min) {
                    hintElement.innerHTML = '⚠️ Low - Below healthy range';
                    hintElement.style.color = '#FFA500';
                } else if (value > config.max) {
                    hintElement.innerHTML = '⚠️ High - Above healthy range';
                    hintElement.style.color = '#FF6B6B';
                } else {
                    hintElement.innerHTML = '✓ ' + config.ideal;
                    hintElement.style.color = '#10AC84';
                }
            }
        });
    }
});

// Clear Form Function
function clearForm() {
    // Clear all fields to empty
    document.getElementById('pregnancies').value = '';
    document.getElementById('glucose').value = '';
    document.getElementById('blood_pressure').value = '';
    document.getElementById('skin_thickness').value = '';
    document.getElementById('insulin').value = '';
    document.getElementById('bmi').value = '';
    document.getElementById('diabetes_pedigree').value = '';
    document.getElementById('age').value = '';
    
    // Hide result
    document.getElementById('resultContainer').classList.add('hidden');
    
    // Clear hints
    document.querySelectorAll('.input-hint').forEach(hint => hint.innerHTML = '');
}

// Prediction Form
document.getElementById('predictionForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const predictBtn = document.getElementById('predictBtn');
    const originalText = predictBtn.innerHTML;
    predictBtn.disabled = true;
    predictBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';

    const data = {
        pregnancies: parseFloat(document.getElementById('pregnancies').value),
        glucose: parseFloat(document.getElementById('glucose').value),
        blood_pressure: parseFloat(document.getElementById('blood_pressure').value),
        skin_thickness: parseFloat(document.getElementById('skin_thickness').value),
        insulin: parseFloat(document.getElementById('insulin').value),
        bmi: parseFloat(document.getElementById('bmi').value),
        diabetes_pedigree: parseFloat(document.getElementById('diabetes_pedigree').value),
        age: parseFloat(document.getElementById('age').value)
    };

    // Validate inputs
    if (Object.values(data).some(val => isNaN(val) || val < 0)) {
        showNotification('Please enter valid positive numbers', 'error');
        predictBtn.disabled = false;
        predictBtn.innerHTML = originalText;
        return;
    }

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            throw new Error('Prediction failed');
        }

        const result = await response.json();
        showNotification('Prediction completed successfully!', 'success');
        
        // Add to history
        result.timestamp = new Date();
        predictionHistory.unshift(result);
        historyIndex++;
        
        // Update counter
        document.getElementById('predictionCount').textContent = historyIndex;
        
        displayResult(result);
        updateDashboard();

    } catch (error) {
        showNotification('Error: ' + error.message, 'error');
    } finally {
        predictBtn.disabled = false;
        predictBtn.innerHTML = originalText;
    }
});

// Display Prediction Result
function displayResult(result) {
    const resultContainer = document.getElementById('resultContainer');
    const resultBox = document.getElementById('resultBox');

    const isHighRisk = result.prediction === 1;
    const riskClass = isHighRisk ? 'high-risk' : 'low-risk';
    const riskIcon = isHighRisk ? '🔴' : '🟢';
    const riskLevel = isHighRisk ? 'HIGH RISK' : 'LOW RISK';
    const riskColor = isHighRisk ? '#FF6B6B' : '#10AC84';
    const recommendation = isHighRisk 
        ? '⚠️ High risk detected. Please consult with a healthcare professional immediately.'
        : '✅ Low risk detected. Continue healthy lifestyle habits.';

    resultBox.className = `result-box ${riskClass}`;

    resultBox.innerHTML = `
        <h3>${riskIcon} ${riskLevel}</h3>
        <div class="result-metric">
            <span>Risk Classification:</span>
            <span style="color: ${riskColor}; font-size: 1.2em;">${riskLevel}</span>
        </div>
        <div class="result-metric">
            <span>Confidence Score:</span>
            <span>${(result.confidence * 100).toFixed(1)}%</span>
        </div>
        <div class="result-metric">
            <span>Non-Diabetic Probability:</span>
            <span>${(result.probability_non_diabetic * 100).toFixed(1)}%</span>
        </div>
        <div class="result-metric">
            <span>Diabetic Probability:</span>
            <span>${(result.probability_diabetic * 100).toFixed(1)}%</span>
        </div>
        <div class="result-metric">
            <span>Prediction Time:</span>
            <span>${new Date(result.timestamp).toLocaleTimeString()}</span>
        </div>
        <div style="margin-top: 20px; padding: 15px; border-radius: 10px; background: rgba(0,0,0,0.05); border-left: 4px solid ${riskColor};">
            <p style="color: ${riskColor}; font-weight: bold; margin: 0;">
                ${recommendation}
            </p>
        </div>
    `;

    resultContainer.classList.remove('hidden');
    resultContainer.scrollIntoView({ behavior: 'smooth' });
}

// Dashboard Management
function updateDashboard() {
    const highRiskCount = predictionHistory.filter(p => p.prediction === 1).length;
    const lowRiskCount = predictionHistory.filter(p => p.prediction === 0).length;
    const avgConfidence = predictionHistory.length > 0
        ? (predictionHistory.reduce((sum, p) => sum + p.confidence, 0) / predictionHistory.length * 100).toFixed(1)
        : 0;

    document.getElementById('totalPredictions').textContent = predictionHistory.length;
    document.getElementById('highRiskCount').textContent = highRiskCount;
    document.getElementById('lowRiskCount').textContent = lowRiskCount;
    document.getElementById('avgConfidence').textContent = avgConfidence + '%';

    updateHistoryTable();
    updateCharts();
}

function updateHistoryTable() {
    const historyDiv = document.getElementById('historyTable');

    if (predictionHistory.length === 0) {
        historyDiv.innerHTML = '<p style="text-align: center; color: #999;">No predictions yet.</p>';
        return;
    }

    let html = '<table style="width: 100%; border-collapse: collapse;">';
    html += '<thead><tr style="background: #2E86DE; color: white;">';
    html += '<th style="padding: 12px; text-align: left;">ID</th>';
    html += '<th style="padding: 12px; text-align: center;">Prediction</th>';
    html += '<th style="padding: 12px; text-align: center;">Risk Level</th>';
    html += '<th style="padding: 12px; text-align: center;">Confidence</th>';
    html += '<th style="padding: 12px; text-align: left;">Time</th>';
    html += '</tr></thead><tbody>';

    predictionHistory.slice(0, 10).forEach((pred, idx) => {
        const bgColor = pred.prediction === 1 ? '#ffebee' : '#e8f5e9';
        html += `<tr style="background: ${bgColor}; border-bottom: 1px solid #ddd;">`;
        html += `<td style="padding: 12px;">#${historyIndex - idx}</td>`;
        html += `<td style="padding: 12px; text-align: center;">${pred.prediction === 1 ? '⚠️ Positive' : '✅ Negative'}</td>`;
        html += `<td style="padding: 12px; text-align: center; font-weight: bold;">${pred.risk_level}</td>`;
        html += `<td style="padding: 12px; text-align: center;">${(pred.confidence * 100).toFixed(1)}%</td>`;
        html += `<td style="padding: 12px;">${new Date(pred.timestamp).toLocaleTimeString()}</td>`;
        html += '</tr>';
    });

    html += '</tbody></table>';
    historyDiv.innerHTML = html;
}

function initializeCharts() {
    if (predictionHistory.length === 0) return;

    const riskCounts = {
        high: predictionHistory.filter(p => p.prediction === 1).length,
        low: predictionHistory.filter(p => p.prediction === 0).length
    };

    // Risk Distribution Chart
    const riskCtx = document.getElementById('riskChart');
    if (riskCtx) {
        if (riskChart) riskChart.destroy();
        riskChart = new Chart(riskCtx, {
            type: 'doughnut',
            data: {
                labels: ['High Risk', 'Low Risk'],
                datasets: [{
                    data: [riskCounts.high, riskCounts.low],
                    backgroundColor: ['#FF6B6B', '#10AC84'],
                    borderColor: ['#FF5252', '#00A677'],
                    borderWidth: 2
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: { font: { size: 12 } }
                    }
                }
            }
        });
    }

    // Confidence Trend Chart
    const confCtx = document.getElementById('confidenceChart');
    if (confCtx) {
        if (confidenceChart) confidenceChart.destroy();
        const confidences = predictionHistory.slice(0, 10).reverse().map(p => (p.confidence * 100).toFixed(1));
        
        confidenceChart = new Chart(confCtx, {
            type: 'line',
            data: {
                labels: Array.from({length: confidences.length}, (_, i) => `Pred ${i + 1}`),
                datasets: [{
                    label: 'Confidence %',
                    data: confidences,
                    borderColor: '#2E86DE',
                    backgroundColor: 'rgba(46, 134, 222, 0.1)',
                    tension: 0.4,
                    fill: true,
                    pointBackgroundColor: '#2E86DE',
                    pointBorderColor: '#fff',
                    pointBorderWidth: 2
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: {
                        labels: { font: { size: 12 } }
                    }
                },
                scales: {
                    y: {
                        min: 0,
                        max: 100
                    }
                }
            }
        });
    }
}

function updateCharts() {
    const riskCounts = {
        high: predictionHistory.filter(p => p.prediction === 1).length,
        low: predictionHistory.filter(p => p.prediction === 0).length
    };

    if (riskChart) {
        riskChart.data.datasets[0].data = [riskCounts.high, riskCounts.low];
        riskChart.update();
    }

    if (confidenceChart) {
        const confidences = predictionHistory.slice(0, 10).reverse().map(p => (p.confidence * 100).toFixed(1));
        confidenceChart.data.labels = Array.from({length: confidences.length}, (_, i) => `Pred ${i + 1}`);
        confidenceChart.data.datasets[0].data = confidences;
        confidenceChart.update();
    }
}

document.getElementById('clearHistoryBtn')?.addEventListener('click', () => {
    if (confirm('Clear all prediction history?')) {
        predictionHistory = [];
        historyIndex = 0;
        document.getElementById('predictionCount').textContent = '0';
        updateDashboard();
    }
});

// Batch Upload
const uploadArea = document.getElementById('uploadArea');
const csvFile = document.getElementById('csvFile');

if (uploadArea && csvFile) {
    uploadArea.addEventListener('click', () => csvFile.click());

    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.style.backgroundColor = 'rgba(46, 134, 222, 0.15)';
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.style.backgroundColor = 'transparent';
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.style.backgroundColor = 'transparent';
        if (e.dataTransfer.files.length > 0) {
            handleFileUpload(e.dataTransfer.files[0]);
        }
    });

    csvFile.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });
}

function handleFileUpload(file) {
    if (!file.name.endsWith('.csv')) {
        alert('Please upload a CSV file');
        return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
        const csv = e.target.result;
        const lines = csv.split('\n').filter(line => line.trim());

        const patients = [];
        for (let i = 1; i < lines.length; i++) {
            const values = lines[i].split(',').map(v => {
                const num = parseFloat(v.trim());
                return isNaN(num) ? 0 : num;
            });
            if (values.length === 8 && values.some(v => v !== 0)) {
                patients.push({
                    pregnancies: values[0],
                    glucose: values[1],
                    blood_pressure: values[2],
                    skin_thickness: values[3],
                    insulin: values[4],
                    bmi: values[5],
                    diabetes_pedigree: values[6],
                    age: values[7]
                });
            }
        }

        if (patients.length > 0) {
            uploadBatch(patients);
        } else {
            alert('No valid patient data found in CSV');
        }
    };
    reader.readAsText(file);
}

async function uploadBatch(patients) {
    try {
        const response = await fetch('/api/batch-predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ patients })
        });

        if (!response.ok) {
            throw new Error('Batch prediction failed');
        }

        const results = await response.json();
        displayBatchResults(results);

    } catch (error) {
        alert('Error: ' + error.message);
    }
}

function displayBatchResults(results) {
    const batchResultsDiv = document.getElementById('batchResults');
    const batchTableDiv = document.getElementById('batchTable');

    const highRisk = results.predictions.filter(p => p.prediction === 1).length;
    const lowRisk = results.predictions.filter(p => p.prediction === 0).length;

    // Update stats
    document.getElementById('batchTotal').textContent = results.total_patients;
    document.getElementById('batchHighRisk').textContent = highRisk;
    document.getElementById('batchLowRisk').textContent = lowRisk;

    // Create table
    let html = '<table style="width: 100%; border-collapse: collapse;">';
    html += '<thead><tr style="background: #2E86DE; color: white;">';
    html += '<th style="padding: 10px; text-align: left;">Patient ID</th>';
    html += '<th style="padding: 10px; text-align: center;">Prediction</th>';
    html += '<th style="padding: 10px; text-align: center;">Risk Level</th>';
    html += '<th style="padding: 10px; text-align: center;">Confidence</th>';
    html += '</tr></thead><tbody>';

    results.predictions.forEach(pred => {
        const bgColor = pred.prediction === 1 ? '#ffebee' : '#e8f5e9';
        html += `<tr style="background: ${bgColor}; border-bottom: 1px solid #ddd;">`;
        html += `<td style="padding: 10px;">Patient ${pred.patient_id + 1}</td>`;
        html += `<td style="padding: 10px; text-align: center;">${pred.prediction === 1 ? '⚠️ Positive' : '✅ Negative'}</td>`;
        html += `<td style="padding: 10px; text-align: center; font-weight: bold;">${pred.risk_level}</td>`;
        html += `<td style="padding: 10px; text-align: center;">${(pred.confidence * 100).toFixed(2)}%</td>`;
        html += '</tr>';
    });

    html += '</tbody></table>';
    batchTableDiv.innerHTML = html;
    batchResultsDiv.classList.remove('hidden');
}

document.getElementById('downloadBatchBtn')?.addEventListener('click', () => {
    alert('Download feature coming soon!');
});

// Health Check on Page Load
document.addEventListener('DOMContentLoaded', () => {
    fetch('/api/health')
        .then(response => response.json())
        .then(data => {
            console.log('API Status:', data.status);
            console.log('Model Loaded:', data.model_loaded);
        })
        .catch(error => {
            console.warn('Cannot connect to API:', error);
        });
});
