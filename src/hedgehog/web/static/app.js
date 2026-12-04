// Hedgehog front end: theme toggle, campaign drawer, upload dropzone and charts.
(() => {
  "use strict";

  const root = document.documentElement;
  const css = (name) => getComputedStyle(root).getPropertyValue(name).trim();

  // ------------------------------------------------------------- theme

  const THEME_KEY = "hedgehog-theme";
  function currentTheme() {
    return root.dataset.theme
      || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  }
  document.addEventListener("click", (e) => {
    if (!e.target.closest("[data-theme-toggle]")) return;
    const next = currentTheme() === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    try { localStorage.setItem(THEME_KEY, next); } catch (err) { /* private mode */ }
    redraw();
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);

  // ------------------------------------------------------------- charts

  function palette() {
    return {
      ink: css("--ink"), ink2: css("--ink-2"), ink3: css("--ink-3"), grid: css("--grid"),
      axis: css("--axis"), surface: css("--surface"), border: css("--border"),
      now: css("--series-now"), plan: css("--series-plan"), band: css("--band"),
    };
  }

  function baseLayout(t) {
    return {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: css("--font"), size: 12, color: t.ink3 },
      hoverlabel: { bgcolor: t.surface, bordercolor: t.border, font: { color: t.ink, size: 12 } },
      xaxis: { gridcolor: t.grid, linecolor: t.grid, zeroline: false, tickformat: ",.0f",
               ticks: "", automargin: true },
      yaxis: { gridcolor: "rgba(0,0,0,0)", linecolor: t.axis, zeroline: false, ticks: "",
               automargin: true },
      showlegend: false,
    };
  }

  const config = { displayModeBar: false, responsive: true };

  function drawSpend() {
    const el = document.getElementById("chart-spend");
    const holder = document.getElementById("chart-data");
    if (!el || !holder || !window.Plotly) return;
    const d = JSON.parse(holder.textContent);
    const t = palette();
    const labels = d.campaigns.map((c, i) => `${c}  <span style="color:${t.ink3}">· ${d.platforms[i]}</span>`);
    const bar = (name, values, color) => ({
      type: "bar", orientation: "h", name, y: labels, x: values,
      marker: { color, line: { color: t.surface, width: 2 } },
      customdata: d.campaigns,
      hovertemplate: `<b>%{customdata}</b><br>${name}: %{x:,.0f} / day<extra></extra>`,
    });
    const layout = Object.assign(baseLayout(t), {
      barmode: "group", bargap: 0.38, bargroupgap: 0.06, barcornerradius: 4,
      height: Math.max(240, 40 + d.campaigns.length * 52),
      margin: { l: 8, r: 16, t: 8, b: 32 },
    });
    layout.yaxis.tickfont = { color: t.ink2, size: 12.5 };
    // Horizontal groups draw trace 0 lowest, so "Plan" goes first to sit under "Today".
    Plotly.react(el, [bar("Plan", d.recommended, t.plan), bar("Today", d.current, t.now)],
                 layout, config);
  }

  function drawCurve() {
    const el = document.getElementById("drawer-curve");
    const holder = document.getElementById("drawer-data");
    if (!el || !holder || !window.Plotly) return;
    const c = JSON.parse(holder.textContent);
    const t = palette();
    const layout = Object.assign(baseLayout(t), {
      margin: { l: 8, r: 12, t: 8, b: 32 },
      shapes: [{
        type: "rect", xref: "x", yref: "paper", x0: 0, x1: c.observed_max, y0: 0, y1: 1,
        fillcolor: t.band, line: { width: 0 }, layer: "below",
      }],
    });
    layout.xaxis.rangemode = "tozero";
    layout.yaxis.rangemode = "tozero";
    layout.yaxis.gridcolor = t.grid;
    layout.yaxis.tickformat = ",.0f";
    const point = (name, xy, marker) => ({
      type: "scatter", mode: "markers", name, x: [xy[0]], y: [xy[1]], marker, cliponaxis: false,
      hovertemplate: `<b>${name}</b><br>%{x:,.0f} / day → %{y:,.0f}<extra></extra>`,
    });
    Plotly.react(el, [
      {
        type: "scatter", mode: "lines", x: c.x, y: c.y, line: { color: t.now, width: 2 },
        hovertemplate: `Spend %{x:,.0f} / day<br>${c.response_label}: %{y:,.0f}<extra></extra>`,
      },
      point("Today", c.current, { size: 11, color: t.surface, line: { color: t.now, width: 2.5 } }),
      point("Plan", c.recommended, { size: 11, color: t.plan, line: { color: t.surface, width: 2 } }),
    ], layout, config);
  }

  function redraw() { drawSpend(); drawCurve(); }

  // ------------------------------------------------------------- drawer

  const drawer = () => document.getElementById("drawer");
  let lastFocus = null;

  function openDrawer() {
    const d = drawer();
    if (!d) return;
    if (!d.classList.contains("open")) lastFocus = document.activeElement;
    d.classList.add("open");
    d.setAttribute("aria-hidden", "false");
    document.body.classList.add("drawer-open");
    d.querySelector(".drawer-close").focus({ preventScroll: true });
  }

  function closeDrawer() {
    const d = drawer();
    if (!d || !d.classList.contains("open")) return;
    d.classList.remove("open");
    d.setAttribute("aria-hidden", "true");
    document.body.classList.remove("drawer-open");
    if (lastFocus) lastFocus.focus({ preventScroll: true });
  }

  document.addEventListener("click", (e) => {
    if (e.target.closest("[data-drawer-close]")) closeDrawer();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeDrawer();
  });

  document.addEventListener("htmx:afterSettle", (e) => {
    const id = e.target && e.target.id;
    if (id === "plan") { closeDrawer(); drawSpend(); }
    if (id === "drawer-body") { openDrawer(); drawCurve(); }
  });

  // ------------------------------------------------------------- dropzone

  function initDropzone() {
    const zone = document.querySelector("[data-dropzone]");
    if (!zone) return;
    const input = zone.querySelector("input[type=file]");
    const list = zone.querySelector("[data-file-list]");
    const show = () => {
      const names = Array.from(input.files).map((f) => f.name);
      list.textContent = names.length ? `Selected: ${names.join(", ")}` : "";
    };
    input.addEventListener("change", show);
    ["dragenter", "dragover"].forEach((ev) => zone.addEventListener(ev, (e) => {
      e.preventDefault(); zone.classList.add("dragging");
    }));
    ["dragleave", "drop"].forEach((ev) => zone.addEventListener(ev, (e) => {
      e.preventDefault(); zone.classList.remove("dragging");
    }));
    zone.addEventListener("drop", (e) => {
      if (e.dataTransfer && e.dataTransfer.files.length) {
        input.files = e.dataTransfer.files;
        show();
      }
    });
  }

  // ------------------------------------------------------- account pages

  function initAccount() {
    // Client switcher in the top bar.
    const sw = document.querySelector("[data-client-switch]");
    if (sw) sw.addEventListener("change", () => { location.href = sw.value; });

    // Signup: the name field's label follows the agency / business choice.
    const kind = document.querySelector("[data-kind]");
    const label = document.querySelector("[data-kind-label]");
    if (kind && label) {
      kind.addEventListener("change", (e) => {
        label.textContent = label.dataset[e.target.value] || label.textContent;
      });
    }

    // Invite links: select everything on focus so they're one copy away.
    document.querySelectorAll("[data-copy]").forEach((el) => {
      el.addEventListener("focus", () => el.select());
    });

    // Close the account menu when clicking elsewhere.
    document.addEventListener("click", (e) => {
      document.querySelectorAll("details.user-menu[open]").forEach((d) => {
        if (!d.contains(e.target)) d.open = false;
      });
    });
  }

  // ------------------------------------------------------- landing header

  function initLanding() {
    // The floating header lifts off the page once you scroll past the top.
    if (!document.body.classList.contains("landing")) return;
    const update = () => document.body.classList.toggle("scrolled", window.scrollY > 12);
    window.addEventListener("scroll", update, { passive: true });
    update();
  }

  const init = () => { initDropzone(); initAccount(); initLanding(); };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
