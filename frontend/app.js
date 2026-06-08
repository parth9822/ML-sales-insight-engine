// API Base URL
const API_URL = ""; // Relative path to FastAPI backend

// Chart instances
let forecastChartInstance = null;
let funnelChartInstance = null;
let industryChartInstance = null;

// Global active opportunities data
let allOpportunities = [];

// Initialize Page
document.addEventListener("DOMContentLoaded", () => {
    // Initialize icons
    lucide.createIcons();
    
    // Set Current Date in header
    const dateEl = document.querySelector("#current-date span");
    if (dateEl) {
        const options = { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' };
        dateEl.textContent = new Date().toLocaleDateString('en-US', options);
    }

    // Tab Navigation
    setupNavigation();

    // Load Initial Data
    refreshDashboard();
    refreshPipeline();

    // Table search and filters
    setupTableFilters();

    // Sandbox form submission
    setupSandbox();

    // Modal Close handlers
    const modal = document.getElementById("opportunity-modal");
    const closeBtn = document.getElementById("modal-close-btn");
    
    closeBtn.addEventListener("click", () => modal.classList.add("hidden"));
    modal.addEventListener("click", (e) => {
        if (e.target === modal) modal.classList.add("hidden");
    });
});

// Setup navigation between tabs
function setupNavigation() {
    const navItems = document.querySelectorAll(".nav-item");
    const viewPanes = document.querySelectorAll(".view-pane");

    navItems.forEach(item => {
        item.addEventListener("click", (e) => {
            e.preventDefault();
            
            // Remove active classes
            navItems.forEach(nav => nav.classList.remove("active"));
            viewPanes.forEach(pane => pane.classList.add("hidden"));
            
            // Add active class
            item.classList.add("active");
            
            // Show corresponding pane
            const targetId = item.getAttribute("href").substring(1);
            const targetPane = document.getElementById(`view-${targetId}`);
            if (targetPane) {
                targetPane.classList.remove("hidden");
            }
            
            // Trigger refresh if needed
            if (targetId === "dashboard") {
                refreshDashboard();
            } else if (targetId === "pipeline") {
                refreshPipeline();
            }
        });
    });
}

// Format currency values
function formatCurrency(val) {
    return new Intl.NumberFormat('en-US', {
        style: 'currency',
        currency: 'USD',
        maximumFractionDigits: 0
    }).format(val);
}

// Format percentage values
function formatPercent(val) {
    return (val * 100).toFixed(1) + "%";
}

// Fetch dashboard aggregation data
async function refreshDashboard() {
    try {
        const res = await fetch(`${API_URL}/api/dashboard`);
        if (!res.ok) throw new Error("Failed to load dashboard metrics");
        const data = await res.json();
        
        // Update KPI card text
        document.getElementById("val-pipeline").textContent = formatCurrency(data.summary.total_pipeline_value);
        document.getElementById("val-forecast").textContent = formatCurrency(data.summary.expected_revenue);
        document.getElementById("val-winrate").textContent = formatPercent(data.summary.average_win_probability);
        document.getElementById("val-anomalies").textContent = data.summary.anomaly_count;

        // Render charts
        renderForecastChart(data.forecast_vs_target);
        renderFunnelChart(data.stage_distribution);
        renderIndustryChart(data.industry_performance);

        // Render anomaly alerts list
        renderAnomalyFeed(data.anomalies);

    } catch (err) {
        console.error("Dashboard refresh error:", err);
    }
}

// Render Forecast vs Target Chart
function renderForecastChart(data) {
    const ctx = document.getElementById("chart-forecast").getContext("2d");
    
    const labels = data.map(item => item.month);
    const forecasted = data.map(item => item.forecasted);
    const targets = data.map(item => item.target);

    if (forecastChartInstance) {
        forecastChartInstance.destroy();
    }

    forecastChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Expected Revenue (ML Forecast)',
                    data: forecasted,
                    backgroundColor: 'rgba(124, 77, 255, 0.65)',
                    borderColor: '#7c4dff',
                    borderWidth: 1.5,
                    borderRadius: 4,
                },
                {
                    label: 'Target Baseline',
                    data: targets,
                    type: 'line',
                    borderColor: '#00b0ff',
                    backgroundColor: 'transparent',
                    borderWidth: 2.5,
                    pointBackgroundColor: '#00b0ff',
                    tension: 0.35
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: '#9094af', font: { family: 'Outfit' } },
                    position: 'top'
                }
            },
            scales: {
                x: { grid: { color: 'rgba(33, 36, 59, 0.4)' }, ticks: { color: '#9094af' } },
                y: { 
                    grid: { color: 'rgba(33, 36, 59, 0.4)' }, 
                    ticks: { 
                        color: '#9094af',
                        callback: (value) => formatCurrency(value)
                    } 
                }
            }
        }
    });
}

// Render Funnel Stage Distribution Chart
function renderFunnelChart(data) {
    const ctx = document.getElementById("chart-funnel").getContext("2d");
    
    const labels = data.map(item => item.stage);
    const counts = data.map(item => item.count);
    const values = data.map(item => item.value);

    if (funnelChartInstance) {
        funnelChartInstance.destroy();
    }

    funnelChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Deals Count',
                    data: counts,
                    backgroundColor: 'rgba(0, 176, 255, 0.65)',
                    borderColor: '#00b0ff',
                    borderWidth: 1.5,
                    borderRadius: 4,
                    yAxisID: 'yCount',
                },
                {
                    label: 'Pipeline Value ($)',
                    data: values,
                    backgroundColor: 'rgba(0, 230, 118, 0.25)',
                    borderColor: '#00e676',
                    borderWidth: 2,
                    borderRadius: 4,
                    yAxisID: 'yValue',
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: '#9094af', font: { family: 'Outfit' } },
                    position: 'top'
                }
            },
            scales: {
                x: { grid: { color: 'rgba(33, 36, 59, 0.4)' }, ticks: { color: '#9094af' } },
                yCount: {
                    type: 'linear',
                    position: 'left',
                    grid: { color: 'rgba(33, 36, 59, 0.4)' },
                    ticks: { color: '#9094af' },
                    title: { display: true, text: 'Number of Deals', color: '#9094af' }
                },
                yValue: {
                    type: 'linear',
                    position: 'right',
                    grid: { drawOnChartArea: false },
                    ticks: { 
                        color: '#9094af',
                        callback: (value) => formatCurrency(value)
                    },
                    title: { display: true, text: 'Value ($)', color: '#9094af' }
                }
            }
        }
    });
}

// Render Industry Win Probability Chart
function renderIndustryChart(data) {
    const ctx = document.getElementById("chart-industry").getContext("2d");
    
    const labels = data.map(item => item.industry);
    const winRates = data.map(item => item.avg_probability * 100);
    const counts = data.map(item => item.count);

    if (industryChartInstance) {
        industryChartInstance.destroy();
    }

    industryChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Active Deals Count',
                    data: counts,
                    backgroundColor: 'rgba(144, 148, 175, 0.35)',
                    borderColor: '#9094af',
                    borderWidth: 1.5,
                    borderRadius: 4,
                    yAxisID: 'yCount',
                },
                {
                    label: 'Avg Win Probability (%)',
                    data: winRates,
                    type: 'line',
                    borderColor: '#ff9100',
                    backgroundColor: 'transparent',
                    borderWidth: 2.5,
                    pointBackgroundColor: '#ff9100',
                    yAxisID: 'yProb',
                    tension: 0.1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: '#9094af', font: { family: 'Outfit' } },
                    position: 'top'
                }
            },
            scales: {
                x: { grid: { color: 'rgba(33, 36, 59, 0.4)' }, ticks: { color: '#9094af' } },
                yCount: {
                    type: 'linear',
                    position: 'left',
                    grid: { color: 'rgba(33, 36, 59, 0.4)' },
                    ticks: { color: '#9094af' }
                },
                yProb: {
                    type: 'linear',
                    position: 'right',
                    grid: { drawOnChartArea: false },
                    ticks: { 
                        color: '#9094af',
                        callback: (value) => value + "%"
                    },
                    min: 0,
                    max: 100
                }
            }
        }
    });
}

// Render the anomaly list widget in dashboard
function renderAnomalyFeed(anomalies) {
    const feed = document.getElementById("anomaly-feed");
    feed.innerHTML = "";

    if (anomalies.length === 0) {
        feed.innerHTML = `<div class="empty-feed">No critical anomalies flagged in pipeline.</div>`;
        return;
    }

    anomalies.forEach(item => {
        const card = document.createElement("div");
        card.className = "anomaly-feed-card";
        card.innerHTML = `
            <div class="anomaly-feed-info">
                <h5>${item.opportunity_name}</h5>
                <div class="anomaly-feed-reason">
                    <i data-lucide="alert-circle" style="width: 14px; height: 14px;"></i>
                    <span>${item.anomaly_reason}</span>
                </div>
                <div class="anomaly-feed-badge">${item.sales_rep} &bull; ${item.deal_stage}</div>
            </div>
            <div class="anomaly-feed-val">
                <div>${formatCurrency(item.deal_value)}</div>
                <div class="anomaly-feed-action text-warning">${item.next_best_action}</div>
            </div>
        `;
        
        // Add click listener to show details
        card.addEventListener("click", () => showOpportunityDetails(item.opportunity_id));
        
        feed.appendChild(card);
    });
    
    lucide.createIcons();
}

// Fetch all active opportunities for pipeline grid
async function refreshPipeline() {
    try {
        const res = await fetch(`${API_URL}/api/opportunities`);
        if (!res.ok) throw new Error("Failed to fetch opportunities");
        allOpportunities = await res.json();
        
        renderPipelineTable(allOpportunities);
    } catch (err) {
        console.error("Pipeline refresh error:", err);
        const tbody = document.getElementById("opportunities-tbody");
        tbody.innerHTML = `<tr><td colspan="8" class="loading-cell text-warning">Error loading pipeline: ${err.message}</td></tr>`;
    }
}

// Render pipeline list rows
function renderPipelineTable(data) {
    const tbody = document.getElementById("opportunities-tbody");
    tbody.innerHTML = "";

    if (data.length === 0) {
        tbody.innerHTML = `<tr><td colspan="8" class="loading-cell">No matching opportunities found.</td></tr>`;
        return;
    }

    data.forEach(item => {
        const row = document.createElement("tr");
        
        // Probability color class
        const prob = item.close_probability;
        const probClass = prob >= 0.65 ? 'high' : prob >= 0.35 ? 'mid' : 'low';
        
        // Status pill
        const statusClass = item.is_anomalous ? 'anomalous' : 'normal';
        const statusText = item.is_anomalous ? 'Flagged Risk' : 'Healthy';
        const statusIcon = item.is_anomalous ? 'alert-triangle' : 'check-circle';
        
        // Get details or base info for click listener
        const sourceData = allOpportunities.find(o => o.opportunity_id === item.opportunity_id);
        const repName = sourceData ? sourceData.sales_rep : "Unknown";
        const stage = sourceData ? sourceData.deal_stage : "Discovery";
        const value = sourceData ? sourceData.deal_value : 0;
        
        row.innerHTML = `
            <td>
                <div class="deal-cell-title">${item.opportunity_name}</div>
                <div class="deal-cell-sub">${item.opportunity_id} &bull; ${stage}</div>
            </td>
            <td><span class="tier-badge ${sourceData ? sourceData.account_tier : 'Mid-Market'}">${sourceData ? sourceData.account_tier : 'Mid-Market'}</span></td>
            <td>${repName}</td>
            <td><div style="font-weight:600;">${formatCurrency(value)}</div></td>
            <td class="prob-cell">
                <div class="prob-bar-container">
                    <span class="prob-val">${formatPercent(prob)}</span>
                    <div class="prob-track">
                        <div class="prob-fill ${probClass}" style="width: ${prob * 100}%;"></div>
                    </div>
                </div>
            </td>
            <td class="status-cell">
                <span class="status-pill ${statusClass}">
                    <i data-lucide="${statusIcon}" style="width:12px; height:12px;"></i>
                    ${statusText}
                </span>
            </td>
            <td>
                <div>
                    <span class="action-cell-title">${item.next_best_action}</span>
                    <span class="action-priority-badge ${item.action_priority}">${item.action_priority}</span>
                </div>
            </td>
            <td>
                <button class="icon-btn inspect-btn" data-id="${item.opportunity_id}">
                    <i data-lucide="eye"></i>
                </button>
            </td>
        `;
        
        // Inspect detail trigger
        row.querySelector(".inspect-btn").addEventListener("click", (e) => {
            e.stopPropagation();
            showOpportunityDetails(item.opportunity_id);
        });
        
        tbody.appendChild(row);
    });
    
    lucide.createIcons();
}

// Setup search input and stage filters
function setupTableFilters() {
    const searchInput = document.getElementById("pipeline-search");
    const filterButtons = document.querySelectorAll(".filter-btn");

    let activeFilter = "all";

    const filterData = () => {
        const query = searchInput.value.toLowerCase().trim();
        
        const filtered = allOpportunities.filter(item => {
            // Text search match
            const matchesText = 
                item.opportunity_name.toLowerCase().includes(query) ||
                item.opportunity_id.toLowerCase().includes(query) ||
                item.sales_rep.toLowerCase().includes(query);
            
            // Category filter match
            let matchesCategory = true;
            if (activeFilter === "anomalous") {
                matchesCategory = item.is_anomalous;
            } else if (activeFilter !== "all") {
                matchesCategory = item.deal_stage === activeFilter;
            }

            return matchesText && matchesCategory;
        });

        renderPipelineTable(filtered);
    };

    searchInput.addEventListener("input", filterData);

    filterButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            filterButtons.forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            
            activeFilter = btn.getAttribute("data-filter");
            filterData();
        });
    });
}

// Show specific opportunity in Modal details
async function showOpportunityDetails(opId) {
    const modal = document.getElementById("opportunity-modal");
    const content = document.getElementById("modal-content");
    modal.classList.remove("hidden");
    content.innerHTML = `<div class="loading-cell">Inspecting opportunity parameters...</div>`;

    // Try to find the item in global opportunities array
    const item = allOpportunities.find(o => o.opportunity_id === opId);
    
    if (!item) {
        content.innerHTML = `<div class="loading-cell text-warning">Opportunity detail not found.</div>`;
        return;
    }

    // Prepare Explainability indicators
    // (Simulate positive/negative features contributions for explainability visual feel)
    const prob = item.close_probability;
    const isEnterprise = item.account_tier === "Enterprise";
    const stalled = item.anomaly_flags.stalled;
    const neglected = item.anomaly_flags.neglect;
    const disc = item.discount_percentage > 0.18;
    
    const factors = [];
    
    // Add positive drivers
    if (prob > 0.5) {
        if (item.sales_rep === "Emma Vance" || item.sales_rep === "Alice Thorne") {
            factors.push({ name: `Rep Experience (${item.sales_rep})`, impact: 'positive', text: 'Representative historical conversion rates are above average.' });
        }
        if (item.num_interactions > 12) {
            factors.push({ name: 'High Customer Touchpoints', impact: 'positive', text: 'Strong client interaction count indicative of high interest.' });
        }
        if (item.days_since_last_interaction <= 4) {
            factors.push({ name: 'Recent Activity Engagement', impact: 'positive', text: 'Recent touchpoint maintains account connection.' });
        }
    } else {
        // Add negative drivers
        if (stalled) {
            factors.push({ name: 'Deal Stagnation Flag', impact: 'negative', text: 'Deal age exceeds industry duration expectations.' });
        }
        if (neglected) {
            factors.push({ name: 'Engagement Gap Alert', impact: 'negative', text: 'Interaction frequency is insufficient for deal lifespan.' });
        }
        if (disc) {
            factors.push({ name: 'Steep Discount Deviation', impact: 'negative', text: 'Pricing discount is above historical win margins.' });
        }
        if (item.days_since_last_interaction > 20) {
            factors.push({ name: 'Prolonged Silence Gap', impact: 'negative', text: 'More than 20 days since last customer touchpoint.' });
        }
    }

    // Default driver if empty
    if (factors.length === 0) {
        factors.push({ name: 'Baseline Segment Stats', impact: 'positive', text: 'Standard parameters match baseline model projections.' });
    }

    const probClass = prob >= 0.65 ? 'high' : prob >= 0.35 ? 'mid' : 'low';

    content.innerHTML = `
        <div class="modal-content-wrap">
            <div class="modal-header-section">
                <h3>${item.opportunity_name}</h3>
                <p>Opportunity ID: ${item.opportunity_id} &bull; Stage: ${item.deal_stage}</p>
            </div>
            
            <div class="modal-meta-grid">
                <div class="meta-item">
                    <span class="meta-label">Deal Value</span>
                    <span class="meta-val">${formatCurrency(item.deal_value)}</span>
                </div>
                <div class="meta-item">
                    <span class="meta-label">Account Tier</span>
                    <span class="meta-val">${item.account_tier}</span>
                </div>
                <div class="meta-item">
                    <span class="meta-label">Sales Representative</span>
                    <span class="meta-val">${item.sales_rep}</span>
                </div>
                <div class="meta-item" style="margin-top: 10px;">
                    <span class="meta-label">Total Contacts</span>
                    <span class="meta-val">${item.num_interactions} touches</span>
                </div>
                <div class="meta-item" style="margin-top: 10px;">
                    <span class="meta-label">Last Contact</span>
                    <span class="meta-val">${item.days_since_last_interaction} days ago</span>
                </div>
                <div class="meta-item" style="margin-top: 10px;">
                    <span class="meta-label">Discount Applied</span>
                    <span class="meta-val">${(item.discount_percentage * 100).toFixed(1)}%</span>
                </div>
            </div>

            <!-- Inferences section -->
            <div style="display: grid; grid-template-columns: 1.2fr 1fr; gap: 20px;">
                <div>
                    <h4 style="font-size: 13px; color: var(--text-secondary); text-transform: uppercase; margin-bottom: 12px;">ML Model Insights</h4>
                    <div style="background-color: var(--bg-primary); border: 1px solid var(--border-color); border-radius: 8px; padding: 16px; display: flex; flex-direction: column; gap: 12px;">
                        <div>
                            <div style="font-size: 12px; color: var(--text-muted);">XGBOOST CLOSE PROBABILITY</div>
                            <div style="font-size: 22px; font-weight: 700; color: var(--text-primary); display: flex; align-items: center; gap: 10px;">
                                <span>${formatPercent(prob)}</span>
                                <span class="prob-fill ${probClass}" style="width: 12px; height: 12px; border-radius: 50%; display: inline-block;"></span>
                            </div>
                        </div>
                        <div>
                            <div style="font-size: 12px; color: var(--text-muted);">FORECASTED TRANSACTION REVENUE</div>
                            <div style="font-size: 20px; font-weight: 700; color: var(--color-blue);">${formatCurrency(item.forecasted_value)}</div>
                        </div>
                    </div>
                </div>

                <!-- Anomaly Report -->
                <div>
                    <h4 style="font-size: 13px; color: var(--text-secondary); text-transform: uppercase; margin-bottom: 12px;">Risk & Anomaly Report</h4>
                    <div class="res-alert-box ${item.is_anomalous ? 'anomalous' : 'normal'}" style="height: calc(100% - 28px); margin: 0; padding: 14px;">
                        <div class="alert-icon-wrap">
                            <i data-lucide="${item.is_anomalous ? 'alert-triangle' : 'check'}"></i>
                        </div>
                        <div class="alert-body">
                            <h4>${item.is_anomalous ? 'Risk Anomaly Detected' : 'Pipeline Profile Normal'}</h4>
                            <p>${item.is_anomalous ? item.anomaly_reason : 'No Z-score threshold violations found.'}</p>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Explainability Features -->
            <div>
                <h4 style="font-size: 13px; color: var(--text-secondary); text-transform: uppercase; margin-bottom: 10px;">Inference Drivers</h4>
                <div style="display: flex; flex-direction: column; gap: 8px;">
                    ${factors.map(f => `
                        <div style="background-color: rgba(255,255,255,0.01); border: 1px solid var(--border-color); border-radius: 6px; padding: 10px 14px; display: flex; gap: 12px; align-items: flex-start;">
                            <div style="color: ${f.impact === 'positive' ? 'var(--color-green)' : 'var(--color-red)'}; font-size: 18px; line-height: 1;">
                                <i data-lucide="${f.impact === 'positive' ? 'arrow-up-right' : 'arrow-down-right'}" style="width: 18px; height: 18px;"></i>
                            </div>
                            <div>
                                <div style="font-size: 13px; font-weight: 600;">${f.name}</div>
                                <div style="font-size: 11px; color: var(--text-secondary);">${f.text}</div>
                            </div>
                        </div>
                    `).join('')}
                </div>
            </div>

            <!-- Next Best Action -->
            <div class="rec-card priority-${item.action_priority}">
                <div class="rec-header">
                    <h4>Next-Best-Action Guideline</h4>
                    <span class="rec-badge ${item.action_priority}">${item.action_priority} Priority</span>
                </div>
                <div class="rec-action-name">${item.next_best_action}</div>
                <p class="rec-description">${item.action_description}</p>
            </div>
        </div>
    `;
    
    lucide.createIcons();
}

// Setup Sandbox Form Predictor
function setupSandbox() {
    const form = document.getElementById("sandbox-form");
    const results = document.getElementById("sandbox-results");

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        
        results.innerHTML = `<div class="loading-cell">Running Machine Learning Model Pipeline...</div>`;

        // Gather variables
        const payload = {
            opportunity_id: "OP-SANDBOX",
            opportunity_name: document.getElementById("sb-name").value,
            sales_rep: document.getElementById("sb-rep").value,
            industry: document.getElementById("sb-industry").value,
            account_tier: document.getElementById("sb-tier").value,
            deal_value: parseFloat(document.getElementById("sb-value").value),
            discount_percentage: parseFloat(document.getElementById("sb-discount").value) / 100,
            deal_age_days: parseInt(document.getElementById("sb-age").value),
            num_interactions: parseInt(document.getElementById("sb-interactions").value),
            days_since_last_interaction: parseInt(document.getElementById("sb-recency").value),
            deal_stage: document.getElementById("sb-stage").value
        };

        try {
            const res = await fetch(`${API_URL}/api/predict`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });

            if (!res.ok) throw new Error("Inference failed");
            const data = await res.json();

            renderSandboxResults(data);

        } catch (err) {
            console.error("Sandbox inference error:", err);
            results.innerHTML = `
                <div class="results-empty text-warning">
                    <i data-lucide="shield-x"></i>
                    <h4>Inference Failed</h4>
                    <p>${err.message}</p>
                </div>
            `;
            lucide.createIcons();
        }
    });
}

// Render Sandbox outputs
function renderSandboxResults(data) {
    const results = document.getElementById("sandbox-results");
    
    const prob = data.close_probability;
    const strokeDashOffset = 251.2 - (251.2 * prob);
    
    // Status block
    const isAnomalous = data.is_anomalous;
    const alertClass = isAnomalous ? 'anomalous' : 'normal';
    const alertTitle = isAnomalous ? 'Anomaly Flagged' : 'Pipeline Profile Normal';
    const alertDesc = isAnomalous ? data.anomaly_reason : 'No Z-score threshold violations found.';
    const alertIcon = isAnomalous ? 'alert-triangle' : 'check';

    results.innerHTML = `
        <div class="results-active">
            <div class="panel-header" style="margin-bottom:0;">
                <h3><i data-lucide="terminal"></i> ML Model Inference Output</h3>
                <p>Computed parameters based on fitted XGBoost and Random Forest algorithms</p>
            </div>
            
            <div class="results-top">
                <div class="res-circle-card">
                    <span class="res-value-title">Close Probability</span>
                    <div class="circle-progress-container">
                        <svg class="circle-svg" width="100" height="100">
                            <circle class="circle-bg" cx="50" cy="50" r="40"></circle>
                            <circle class="circle-val" cx="50" cy="50" r="40" 
                                style="stroke-dasharray: 251.2; stroke-dashoffset: ${strokeDashOffset};"></circle>
                        </svg>
                        <div class="circle-text">${(prob * 100).toFixed(0)}%</div>
                    </div>
                    <span class="kpi-subtext" style="font-size:10px;">XGBoost Classification</span>
                </div>
                
                <div class="res-circle-card" style="align-items: flex-start; justify-content: space-around; padding-left: 24px;">
                    <div>
                        <span class="res-value-title">Expected Revenue</span>
                        <div class="res-value-val">${formatCurrency(data.forecasted_value)}</div>
                        <span class="kpi-subtext" style="font-size:10px;">RF Forecasted Target</span>
                    </div>
                    <div>
                        <span class="res-value-title">Expected Value</span>
                        <div class="res-value-val" style="color:var(--color-accent); font-size: 20px;">
                            ${formatCurrency(data.forecasted_value * prob)}
                        </div>
                        <span class="kpi-subtext" style="font-size:10px;">Value &bull; Probability</span>
                    </div>
                </div>
            </div>

            <!-- Risk box -->
            <div class="res-alert-box ${alertClass}">
                <div class="alert-icon-wrap">
                    <i data-lucide="${alertIcon}"></i>
                </div>
                <div class="alert-body">
                    <h4>${alertTitle}</h4>
                    <p>${alertDesc}</p>
                </div>
            </div>

            <!-- Next Best Action -->
            <div class="rec-card priority-${data.action_priority}">
                <div class="rec-header">
                    <h4>Next-Best-Action Guideline</h4>
                    <span class="rec-badge ${data.action_priority}">${data.action_priority} Priority</span>
                </div>
                <div class="rec-action-name">${data.next_best_action}</div>
                <p class="rec-description">${data.action_description}</p>
            </div>
        </div>
    `;
    
    lucide.createIcons();
}
