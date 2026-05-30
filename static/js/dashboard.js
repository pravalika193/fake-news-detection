/**
 * dashboard.js – Model comparison charts
 */
document.addEventListener("DOMContentLoaded", async () => {
  let metrics = [];

  try {
    const res = await fetch("/api/metrics");
    metrics = await res.json();
  } catch (e) {
    console.error("Failed to load metrics", e);
    return;
  }

  if (!metrics.length) return;

  const names   = metrics.map((m) => m.name);
  const accuracy  = metrics.map((m) => m.accuracy);
  const precision = metrics.map((m) => m.precision);
  const recall    = metrics.map((m) => m.recall);
  const f1        = metrics.map((m) => m.f1);

  const COLORS = ["#4a90e2", "#00d084", "#f5a623", "#ff3b5c"];

  // Accuracy Chart
  drawBarChart("accuracy-chart", names, accuracy, COLORS);
  // Precision Chart
  drawBarChart("precision-chart", names, precision, COLORS);
  // Recall Chart
  drawBarChart("recall-chart", names, recall, COLORS);
  // F1 Chart
  drawBarChart("f1-chart", names, f1, COLORS);

  // Populate leaderboard rows
  const board = document.getElementById("leaderboard-body");
  if (board) {
    const sorted = [...metrics].sort((a, b) => b.f1 - a.f1);
    sorted.forEach((m, idx) => {
      const row = document.createElement("tr");
      const medal = ["🥇", "🥈", "🥉", ""][idx] || "";
      row.innerHTML = `
        <td><span class="font-mono text-muted-custom">${idx + 1}</span></td>
        <td><span class="font-display" style="font-weight:700">${medal} ${m.name}</span></td>
        <td><span class="metric-pill ${idx===0?'best':''}">${m.accuracy}%</span></td>
        <td><span class="metric-pill ${idx===0?'best':''}">${m.precision}%</span></td>
        <td><span class="metric-pill ${idx===0?'best':''}">${m.recall}%</span></td>
        <td><span class="metric-pill ${idx===0?'best':''}">${m.f1}%</span></td>
      `;
      board.appendChild(row);
    });
  }

  // Confusion matrix for first (best) model
  const best = metrics[0];
  if (best && best.confusion_matrix) {
    const cm = best.confusion_matrix;
    document.getElementById("cm-tn").textContent = cm[0][0];
    document.getElementById("cm-fp").textContent = cm[0][1];
    document.getElementById("cm-fn").textContent = cm[1][0];
    document.getElementById("cm-tp").textContent = cm[1][1];
    document.getElementById("cm-model-name").textContent = best.name;
  }
});
