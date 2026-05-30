/**
 * main.js – Fake News Detection System
 * Shared utilities: toast notifications, theme, counters.
 */

// ── Toast Notification System ─────────────────────────────────────────────────
const Toast = {
  container: null,

  init() {
    this.container = document.getElementById("toast-container");
    if (!this.container) {
      this.container = document.createElement("div");
      this.container.id = "toast-container";
      this.container.className = "toast-container";
      document.body.appendChild(this.container);
    }
  },

  show(message, type = "info", duration = 3500) {
    this.init();
    const icons = { success: "✓", error: "✕", info: "ℹ" };
    const el = document.createElement("div");
    el.className = `toast-item ${type}`;
    el.innerHTML = `<span style="font-weight:700">${icons[type]}</span> ${message}`;
    this.container.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transform = "translateX(30px)";
      el.style.transition = "0.3s ease";
      setTimeout(() => el.remove(), 300);
    }, duration);
  },
};

// ── Animated Counter ─────────────────────────────────────────────────────────
function animateCounter(el, target, duration = 1200, suffix = "") {
  const start = performance.now();
  const startVal = 0;
  const update = (time) => {
    const progress = Math.min((time - start) / duration, 1);
    const ease = 1 - Math.pow(1 - progress, 3);
    const current = Math.round(startVal + (target - startVal) * ease);
    el.textContent = current.toLocaleString() + suffix;
    if (progress < 1) requestAnimationFrame(update);
  };
  requestAnimationFrame(update);
}

// Observe and trigger counters on scroll
function initCounters() {
  const counters = document.querySelectorAll("[data-counter]");
  if (!counters.length) return;
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          const el = entry.target;
          const target = parseFloat(el.dataset.counter);
          const suffix = el.dataset.suffix || "";
          animateCounter(el, target, 1400, suffix);
          observer.unobserve(el);
        }
      });
    },
    { threshold: 0.4 }
  );
  counters.forEach((c) => observer.observe(c));
}

// ── Navbar active link ────────────────────────────────────────────────────────
function setActiveNav() {
  const path = window.location.pathname;
  document.querySelectorAll(".nav-link").forEach((link) => {
    link.classList.remove("active");
    if (link.getAttribute("href") === path) link.classList.add("active");
  });
}

// ── Fade-in on scroll ─────────────────────────────────────────────────────────
function initFadeIn() {
  const els = document.querySelectorAll(".fade-in");
  if (!els.length) return;
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) {
          e.target.classList.add("visible");
          observer.unobserve(e.target);
        }
      });
    },
    { threshold: 0.1 }
  );
  els.forEach((el) => observer.observe(el));
}

// ── Donut chart (pure canvas, no library) ────────────────────────────────────
function drawDonut(canvasId, values, colors, labels) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const cx = canvas.width / 2;
  const cy = canvas.height / 2;
  const r = Math.min(cx, cy) - 20;
  const inner = r * 0.6;
  const total = values.reduce((a, b) => a + b, 0);
  let start = -Math.PI / 2;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  values.forEach((v, i) => {
    const angle = (v / total) * 2 * Math.PI;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, r, start, start + angle);
    ctx.closePath();
    ctx.fillStyle = colors[i];
    ctx.fill();
    start += angle;
  });

  // Hole
  ctx.beginPath();
  ctx.arc(cx, cy, inner, 0, 2 * Math.PI);
  ctx.fillStyle = getComputedStyle(document.documentElement)
    .getPropertyValue("--bg-secondary").trim() || "#111318";
  ctx.fill();

  // Center text
  ctx.fillStyle = "#e8eaf0";
  ctx.font = `bold 16px 'Syne', sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(total.toLocaleString(), cx, cy - 8);
  ctx.font = `11px 'DM Sans', sans-serif`;
  ctx.fillStyle = "#8892a4";
  ctx.fillText("Total", cx, cy + 10);
}

// ── Horizontal bar chart ─────────────────────────────────────────────────────
function drawBarChart(canvasId, labels, values, colors) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const pad = { top: 10, right: 20, bottom: 10, left: 130 };
  const barH = 22;
  const gap = 14;
  const max = Math.max(...values) * 1.15;

  ctx.clearRect(0, 0, W, H);

  labels.forEach((label, i) => {
    const y = pad.top + i * (barH + gap);
    const barW = ((values[i] / max) * (W - pad.left - pad.right));

    // Label
    ctx.fillStyle = "#8892a4";
    ctx.font = `12px 'DM Sans', sans-serif`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(label, pad.left - 10, y + barH / 2);

    // Background bar
    ctx.fillStyle = "rgba(255,255,255,0.05)";
    ctx.beginPath();
    ctx.roundRect(pad.left, y, W - pad.left - pad.right, barH, 4);
    ctx.fill();

    // Value bar
    ctx.fillStyle = colors[i % colors.length];
    ctx.beginPath();
    ctx.roundRect(pad.left, y, barW, barH, 4);
    ctx.fill();

    // Value label
    ctx.fillStyle = "#e8eaf0";
    ctx.textAlign = "left";
    ctx.font = `bold 11px 'JetBrains Mono', monospace`;
    ctx.fillText(values[i].toFixed(1) + "%", pad.left + barW + 6, y + barH / 2);
  });
}

// ── Init ──────────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  setActiveNav();
  initCounters();
  initFadeIn();
  Toast.init();
});

// Export
window.Toast = Toast;
window.drawDonut = drawDonut;
window.drawBarChart = drawBarChart;
window.animateCounter = animateCounter;
