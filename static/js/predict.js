/**
 * predict.js – Handles text prediction and URL analysis
 */

document.addEventListener("DOMContentLoaded", () => {
  // ── DOM refs ──────────────────────────────────────────────────────────────
  const textArea      = document.getElementById("news-text");
  const detectBtn     = document.getElementById("detect-btn");
  const clearBtn      = document.getElementById("clear-btn");
  const resultPanel   = document.getElementById("result-panel");
  const charCount     = document.getElementById("char-count");

  const urlInput      = document.getElementById("url-input");
  const urlBtn        = document.getElementById("url-btn");
  const urlResult     = document.getElementById("url-result-panel");

  // ── Char counter ─────────────────────────────────────────────────────────
  if (textArea && charCount) {
    textArea.addEventListener("input", () => {
      const n = textArea.value.length;
      charCount.textContent = n;
      charCount.style.color = n < 10 ? "var(--fake-color)" : "var(--text-muted)";
    });
  }

  // ── Text detection ────────────────────────────────────────────────────────
  if (detectBtn) {
    detectBtn.addEventListener("click", async () => {
      const text = textArea.value.trim();
      if (text.length < 10) {
        Toast.show("Please enter at least 10 characters.", "error");
        return;
      }
      setLoading(detectBtn, true);
      try {
        const res  = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text }),
        });
        const data = await res.json();
        if (data.error) { Toast.show(data.error, "error"); return; }
        showResult(data, resultPanel);
        Toast.show("Analysis complete!", "success");
      } catch (e) {
        Toast.show("Server error. Please try again.", "error");
      } finally {
        setLoading(detectBtn, false);
      }
    });
  }

  // ── Clear ─────────────────────────────────────────────────────────────────
  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      textArea.value = "";
      charCount.textContent = "0";
      resultPanel.classList.remove("visible");
    });
  }

  // ── URL analysis ─────────────────────────────────────────────────────────
  if (urlBtn) {
    urlBtn.addEventListener("click", async () => {
      const url = urlInput.value.trim();
      if (!url || !url.startsWith("http")) {
        Toast.show("Please enter a valid URL starting with http(s)://", "error");
        return;
      }
      setLoading(urlBtn, true);
      try {
        const res  = await fetch("/api/predict-url", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url }),
        });
        const data = await res.json();
        if (data.error) { Toast.show(data.error, "error"); return; }
        showResult(data, urlResult);
        if (data.extracted_text) {
          const ext = document.getElementById("extracted-text");
          if (ext) ext.textContent = data.extracted_text;
        }
        Toast.show("URL analyzed successfully!", "success");
      } catch (e) {
        Toast.show("Could not fetch URL. Check the address.", "error");
      } finally {
        setLoading(urlBtn, false);
      }
    });
  }

  // ── showResult ────────────────────────────────────────────────────────────
  function showResult(data, panel) {
    if (!panel) return;
    const isFake = data.prediction === "FAKE";

    panel.querySelector(".verdict-icon").className =
      `verdict-icon ${isFake ? "fake" : "real"}`;
    panel.querySelector(".verdict-icon").textContent = isFake ? "⚠" : "✓";

    const lbl = panel.querySelector(".verdict-label");
    lbl.textContent = isFake ? "FAKE NEWS" : "REAL NEWS";
    lbl.className   = `verdict-label ${isFake ? "fake" : "real"}`;

    panel.querySelector(".verdict-sub").textContent =
      `Confidence: ${data.confidence}%`;

    // Bars
    const fill = panel.querySelector(".confidence-fill");
    if (fill) {
      fill.style.width = "0%";
      fill.className   = `confidence-fill ${isFake ? "fake" : "real"}`;
      requestAnimationFrame(() => {
        fill.style.width = data.confidence + "%";
      });
    }

    // Probability text
    const fp = panel.querySelector(".fake-prob");
    const rp = panel.querySelector(".real-prob");
    if (fp) fp.textContent = data.fake_probability + "%";
    if (rp) rp.textContent = data.real_probability + "%";

    // Mini donut
    drawResultDonut(panel, data.fake_probability, data.real_probability);

    panel.classList.add("visible");
    panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function drawResultDonut(panel, fakePct, realPct) {
    const canvas = panel.querySelector("canvas");
    if (!canvas) return;
    drawDonut(
      canvas.id || (() => { canvas.id = "donut-" + Date.now(); return canvas.id; })(),
      [fakePct, realPct],
      ["#ff3b5c", "#00d084"],
      ["FAKE", "REAL"]
    );
  }

  // ── Loading helper ────────────────────────────────────────────────────────
  function setLoading(btn, loading) {
    if (loading) {
      btn._originalHTML = btn.innerHTML;
      btn.innerHTML = `<span class="spinner"></span> Analyzing…`;
      btn.disabled = true;
    } else {
      btn.innerHTML = btn._originalHTML;
      btn.disabled  = false;
    }
  }

  // ── Sample texts ──────────────────────────────────────────────────────────
  const samples = document.querySelectorAll(".sample-btn");
  samples.forEach((btn) => {
    btn.addEventListener("click", () => {
      textArea.value = btn.dataset.text;
      charCount.textContent = btn.dataset.text.length;
      textArea.focus();
    });
  });
});
