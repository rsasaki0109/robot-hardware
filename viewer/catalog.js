// SPDX-License-Identifier: Apache-2.0
// Keep design information and downloads available independently of WebGL and the CDN.
const $ = (id) => document.getElementById(id);

function fmtUsd(x) { return "$" + x.toFixed(x < 10 ? 2 : 0); }

function stats(robot) {
  const dof = robot.actuated_dof ? `${robot.actuated_dof} actuated DoF` : "Rigid body";
  if (robot.total_usd == null || robot.total_mass_kg == null) return dof;
  return `${dof} · ≈ ${fmtUsd(robot.total_usd)} · ${Math.round(robot.total_mass_kg * 1000)} g`;
}

function renderPanels(base, data, bom, report, selected) {
  const prints = selected.print;
  $("title").textContent = data.title;
  document.title = data.label + " | robot-hardware";
  $("stats").textContent = stats(selected);
  if (bom) {
    const s = bom.summary;
    const cats = Object.entries(s.by_category_usd).map(([k, v]) => `<tr><td>${k}</td><td class="num">${fmtUsd(v)}</td></tr>`).join("");
    $("cost").innerHTML = `<div class="big">≈ ${fmtUsd(s.total_usd)}</div>
      <div class="muted">${(s.total_mass_kg * 1000).toFixed(0)} g · filament ${s.filament_g.toFixed(0)} g · print ≈ ${s.print_hours_est.toFixed(0)} h</div>
      <table>${cats}</table><p class="muted">${s.disclaimer}</p>`;
    $("bom").innerHTML = `<table><tr><th>Item</th><th class="num">Qty</th><th class="num">Total</th></tr>` +
      bom.lines.map((l) => `<tr title="${l.source}"><td>${l.name}${l.verified ? "" : " <span class='muted'>(unverified)</span>"}</td><td class="num">${l.qty}</td><td class="num">${fmtUsd(l.total_usd)}</td></tr>`).join("") + "</table>";
  }
  if (report) {
    const s = report.summary;
    $("summary").innerHTML = `Checks · <span class="st-pass">${s.pass} passed</span> · <span class="st-warn">${s.warn} warnings</span> · <span class="${s.fail ? "st-fail" : "muted"}">${s.fail} failed</span>`;
    $("checks").innerHTML = "<table>" +
      report.checks.filter((c) => c.status !== "pass" || !c.id.startsWith("print.")).map((c) =>
        `<tr><td class="st-${c.status}">${c.status}</td><td><code>${c.id}</code><br><span class="muted">${c.message}</span></td></tr>`).join("") + "</table>";
  }
  const design = report?.design || data.name;
  $("files").innerHTML = `<a href="${$("repo").href}/blob/HEAD/robots/${design}/README.md">README ↗</a>
    <a href="${base}/bom.csv" download>BOM (CSV)</a>
    <a href="${base}/report.json">Report (JSON)</a>`;
  if (prints.length) {
    $("prints").hidden = false;
    $("prints").querySelector("summary").textContent = `Printable STLs (${prints.length})`;
    for (const file of prints) {
      const link = document.createElement("a");
      link.href = `${base}/print/${encodeURIComponent(file)}`;
      link.download = link.textContent = file;
      $("prints").querySelector("div").append(link);
    }
  }
  const files = [`${data.name}.urdf`, `${data.name}.xml`, "scene.xml", "bom.csv", "bom.md", "report.md", "electrical.mmd"];
  $("downloads").innerHTML = files.map((f) => `<a href="${base}/${f}" download>${f}</a>`).join(" · ") +
    `<p class="muted">For STEP files, run <code>rhw build ${design}${report?.variant ? " --variant " + report.variant : ""}</code> locally.</p>`;
}

async function main() {
  const robots = await (await fetch("robots/index.json")).json();
  const wanted = new URLSearchParams(location.search).get("robot");
  const selected = robots.find(r => r.name === wanted) || robots[0];
  for (const robot of robots) {
    const link = document.createElement("a");
    link.href = `?robot=${encodeURIComponent(robot.name)}`;
    link.title = stats(robot);
    link.setAttribute("aria-label", `${robot.label}, ${link.title}`);
    if (robot === selected) link.setAttribute("aria-current", "page");
    const kind = document.createElement("small");
    kind.textContent = robot.kind;
    link.append(robot.name.toUpperCase().replace("_", " "), kind);
    if (robot.total_usd != null) {
      const price = document.createElement("small");
      price.className = "price";
      price.textContent = `≈ ${fmtUsd(robot.total_usd)}`;
      link.append(price);
    }
    $("robots").append(link);
  }

  const base = `robots/${selected.name}`;
  const [data, bom, report] = await Promise.all(["robot", "bom", "report"].map(async file => {
    const response = await fetch(`${base}/${file}.json`);
    return response.ok ? response.json() : null;
  }));
  renderPanels(base, data, bom, report, selected);
  const context = $("c").getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
  if (!context) {
    $("loading").textContent = "3D view unavailable. Enable WebGL 2 or try another browser.";
    return;
  }
  $("loading").textContent = "Loading 3D viewer…";
  const { loadRobot } = await import("./app.js");
  $("loading").textContent = "Loading meshes…";
  await loadRobot(base, data);
}

main().catch(error => {
  document.body.dataset.error = String(error);
  $("loading").textContent = "Could not load the viewer. Check your connection and reload.";
});
