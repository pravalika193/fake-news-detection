/**
 * history.js – Prediction history table with search
 */
document.addEventListener("DOMContentLoaded", async () => {
  const tbody     = document.getElementById("history-body");
  const searchEl  = document.getElementById("history-search");
  const totalEl   = document.getElementById("total-count");
  const fakeEl    = document.getElementById("fake-count");
  const realEl    = document.getElementById("real-count");
  const avgEl     = document.getElementById("avg-confidence");
  const emptyMsg  = document.getElementById("empty-msg");

  async function loadHistory(search = "") {
    const url = search ? `/api/history?search=${encodeURIComponent(search)}` : "/api/history";
    const res  = await fetch(url);
    const rows = await res.json();

    tbody.innerHTML = "";
    if (!rows.length) {
      emptyMsg.style.display = "block";
      return;
    }
    emptyMsg.style.display = "none";

    rows.forEach((row) => {
      const tr = document.createElement("tr");
      const isFake = row.prediction === "FAKE";
      tr.innerHTML = `
        <td class="font-mono" style="color:var(--text-muted)">#${row.id}</td>
        <td style="max-width:300px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${escHtml(row.input_text)}">${escHtml(row.input_text.substring(0, 80))}${row.input_text.length > 80 ? "…" : ""}</td>
        <td><span class="${isFake ? "badge-fake" : "badge-real"}">${row.prediction}</span></td>
        <td><span class="font-mono" style="color:${isFake ? "var(--fake-color)" : "var(--real-color)"}">${row.confidence}%</span></td>
        <td style="color:var(--text-muted)">${row.source || "manual"}</td>
        <td style="color:var(--text-muted);font-size:.8rem">${row.created_at}</td>
        <td><button class="delete-btn" data-id="${row.id}" style="background:none;border:1px solid var(--border);border-radius:4px;color:var(--text-muted);cursor:pointer;padding:3px 10px;font-size:.75rem;transition:.2s" onmouseover="this.style.borderColor='var(--fake-color)';this.style.color='var(--fake-color)'" onmouseout="this.style.borderColor='var(--border)';this.style.color='var(--text-muted)'">✕</button></td>
      `;
      tbody.appendChild(tr);
    });

    // Delete handlers
    document.querySelectorAll(".delete-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.id;
        await fetch(`/api/history/delete/${id}`, { method: "DELETE" });
        Toast.show("Entry deleted.", "info");
        loadHistory(searchEl ? searchEl.value : "");
        loadStats();
      });
    });
  }

  async function loadStats() {
    const res  = await fetch("/api/history/stats");
    const data = await res.json();
    if (totalEl) totalEl.textContent = data.total;
    if (fakeEl)  fakeEl.textContent  = data.fake;
    if (realEl)  realEl.textContent  = data.real;
    if (avgEl)   avgEl.textContent   = data.avg_confidence + "%";

    // mini donut
    if (data.total > 0) {
      const c = document.getElementById("history-donut");
      if (c) {
        c.id = "history-donut";
        drawDonut("history-donut",
          [data.fake, data.real],
          ["#ff3b5c", "#00d084"],
          ["FAKE", "REAL"]
        );
      }
    }
  }

  if (searchEl) {
    let debounce;
    searchEl.addEventListener("input", () => {
      clearTimeout(debounce);
      debounce = setTimeout(() => loadHistory(searchEl.value), 300);
    });
  }

  function escHtml(str) {
    return str.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  }

  loadHistory();
  loadStats();
});
