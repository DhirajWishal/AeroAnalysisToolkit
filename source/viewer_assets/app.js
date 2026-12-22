"use strict";

const $ = id => document.getElementById(id);
const run = window.aeroData.run;
const format = value => Number(value).toLocaleString("en-US", {maximumSignificantDigits: 7});
const downloads = new Map();

function node(tag, content, className) {
  const element = document.createElement(tag);
  if (content !== undefined) element.textContent = content;
  if (className) element.className = className;
  return element;
}

function entries(list, pairs) {
  list.replaceChildren(...pairs.flatMap(([name, value]) => [node("dt", name), node("dd", value)]));
  list.hidden = !pairs.length;
}

function options(select, pairs) {
  select.replaceChildren(...pairs.map(([value, label]) => new Option(label, value)));
  select.disabled = pairs.length < 2;
}

function loadData(id) {
  if (Object.hasOwn(window.aeroData, id)) return Promise.resolve(window.aeroData[id]);
  if (downloads.has(id)) return downloads.get(id);
  const promise = new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = `viewer/data/${id}.js`;
    script.onload = () => {
      script.remove();
      if (Object.hasOwn(window.aeroData, id)) resolve(window.aeroData[id]);
      else reject(new Error("This results file is incomplete."));
    };
    script.onerror = () => {
      script.remove();
      reject(new Error("Cannot open this results file. Extract the complete ZIP before opening index.html."));
    };
    document.head.append(script);
  });
  downloads.set(id, promise);
  const clear = () => downloads.delete(id);
  promise.then(clear, clear);
  return promise;
}

function notice(element, message) {
  element.hidden = !message;
  element.textContent = message || "";
}

function sizeText(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  return bytes < 1024 ** 2 ? `${format(bytes / 1024)} KiB` : `${format(bytes / 1024 ** 2)} MiB`;
}

function extent(points, axis) {
  let min = Infinity, max = -Infinity;
  for (const point of points) {
    min = Math.min(min, point[axis]);
    max = Math.max(max, point[axis]);
  }
  return [min, max];
}

function plot(canvas, paths, xLabel, yLabel, {aspect = false, scatter = false} = {}) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const dpi = Math.min(devicePixelRatio || 1, 2);
  canvas.width = width * dpi;
  canvas.height = height * dpi;
  const ctx = canvas.getContext("2d");
  const points = paths.flat();
  if (!points.length) return;
  ctx.scale(dpi, dpi);
  const margin = {left: 76, right: 16, top: 16, bottom: 49};
  const w = width - margin.left - margin.right, h = height - margin.top - margin.bottom;
  if (w <= 0 || h <= 0) return;
  const limits = [extent(points, 0), extent(points, 1)].map(([min, max]) => {
    const pad = (max - min) * .07 || Math.max(Math.abs(min) * .02, .00001);
    return [min - pad, max + pad];
  });
  if (aspect) {
    const unit = Math.max((limits[0][1] - limits[0][0]) / w, (limits[1][1] - limits[1][0]) / h);
    [w, h].forEach((size, axis) => {
      const center = (limits[axis][0] + limits[axis][1]) / 2;
      limits[axis] = [center - unit * size / 2, center + unit * size / 2];
    });
  }
  const [x, y] = limits;
  const toX = value => margin.left + w * (value - x[0]) / (x[1] - x[0]);
  const toY = value => margin.top + h * (y[1] - value) / (y[1] - y[0]);
  const tick = value => Number(value.toPrecision(4)).toString();
  ctx.font = "11px Consolas, monospace";
  ctx.fillStyle = "#aab5b3";
  ctx.strokeStyle = "#303738";
  ctx.lineWidth = 1;
  ctx.beginPath();
  const count = width < 450 ? 3 : 5;
  for (let i = 0; i <= count; i++) {
    const xPos = margin.left + w * i / count;
    const yPos = margin.top + h * (1 - i / count);
    ctx.moveTo(xPos, margin.top);
    ctx.lineTo(xPos, margin.top + h);
    ctx.moveTo(margin.left, yPos);
    ctx.lineTo(margin.left + w, yPos);
    ctx.textAlign = "center";
    ctx.fillText(tick(x[0] + (x[1] - x[0]) * i / count), xPos, margin.top + h + 15);
    ctx.textAlign = "right";
    ctx.fillText(tick(y[0] + (y[1] - y[0]) * i / count), margin.left - 7, yPos + 4);
  }
  ctx.stroke();
  ctx.textAlign = "center";
  ctx.fillText(xLabel, margin.left + w / 2, height - 9);
  ctx.save();
  ctx.translate(13, margin.top + h / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();
  ctx.fillStyle = ctx.strokeStyle = "#64ebd4";
  ctx.lineWidth = 1.7;
  if (scatter) {
    for (const [px, py] of points) {
      ctx.beginPath();
      ctx.arc(toX(px), toY(py), 2.8, 0, 2 * Math.PI);
      ctx.fill();
    }
  } else {
    ctx.beginPath();
    for (const path of paths) {
      path.forEach(([px, py], i) => i ? ctx.lineTo(toX(px), toY(py)) : ctx.moveTo(toX(px), toY(py)));
    }
    ctx.stroke();
  }
}

function initializeGeometry() {
  let scene;
  let group, selected = new Set(), meshes = new Map(), revision = 0;
  let sliceLayer, plotPaths = [], plotAxes = [];
  const canvas = $("canvas"), message = $("scene-message");
  const cameraButtons = [...document.querySelectorAll("[data-camera]")];
  const cameraState = name => cameraButtons.forEach(button => button.setAttribute("aria-pressed", button.dataset.camera === name));
  try {
    scene = new Scene(canvas, () => cameraState(""));
  } catch (error) {
    $("scene-caption").textContent = `3D renderer unavailable: ${error.message}`;
  }
  if (scene?.renderer.wireOnly) {
    $("render").value = "edges";
    $("render").disabled = true;
    $("camera-help").append(" · Browser fallback uses wireframe");
  }
  if (!scene) [...cameraButtons, $("fit"), $("render")].forEach(element => { element.disabled = true; });
  function fit() {
    const bounds = [...selected].flatMap(index => group?.layers[index].bounds ? [group.layers[index].bounds] : []);
    if (!bounds.length && group?.sections.length) {
      const points = group.sections.flatMap(section => section.xyz);
      const dimensions = [0, 1, 2].map(axis => extent(points, axis));
      bounds.push([dimensions.map(values => values[0]), dimensions.map(values => values[1])]);
    }
    scene?.fit(bounds);
  }
  for (const button of cameraButtons) button.onclick = () => {
    scene?.align(button.dataset.camera);
    cameraState(button.dataset.camera);
  };
  $("fit").onclick = fit;
  for (const button of document.querySelectorAll("[data-zoom]")) {
    button.disabled = !scene;
    button.onclick = () => scene.zoomBy(Number(button.dataset.zoom));
  }
  $("render").onchange = () => {
    if (scene) {
      scene.mode = $("render").value;
      scene.request();
    }
  };

  function drawSection() {
    plot($("section-canvas"), plotPaths, ...plotAxes, {aspect: true});
  }
  new ResizeObserver(drawSection).observe($("section-plot"));

  function showSection() {
    const value = $("section").value;
    const section = group?.sections[Number(value)];
    const isSlice = value.startsWith("mesh-");
    $("slice-controls").hidden = !isSlice;
    let paths = [], pairs = [];
    plotPaths = [];
    plotAxes = [];
    let empty = "Select a profile or a mesh slice.";
    if (isSlice) {
      const index = Number(value.slice(5));
      const layer = group.layers[index];
      const axis = Number($("slice-axis").value);
      const geometry = meshes.get(index);
      const [min, max] = layer.bounds.map(point => point[axis]);
      const position = $("slice-position"), slider = $("slice-range");
      for (const control of [position, slider]) {
        control.min = min;
        control.max = max;
      }
      const key = `${index}-${axis}`;
      if (sliceLayer !== key) {
        position.value = (min + max) / 2;
        sliceLayer = key;
      }
      const requested = position.valueAsNumber;
      slider.value = Number.isFinite(requested) ? requested : (min + max) / 2;
      if (geometry && Number.isFinite(requested)) paths = sliceMesh(geometry, axis, requested);
      const axes = [0, 1, 2].filter(value => value !== axis);
      plotPaths = paths.map(path => path.map(point => axes.map(index => point[index])));
      plotAxes = axes.map(index => ["X aft (m)", "Y span (m)", "Z up (m)"][index]);
      pairs = [["Mesh", layer.label], ["Segments", format(paths.length)]];
      empty = geometry ? "The plane has no intersection at this position." : "Loading mesh…";
    } else if (value !== "" && section) {
      paths = [section.xyz];
      if (section.mirror) paths.push(section.xyz.map(([x, y, z]) => [x, -y, z]));
      plotPaths = [section.xy];
      plotAxes = ["x/c", "z/c"];
      pairs = [["Chord", `${format(section.chord)} m`], ["Twist", `${format(section.twist)}°`],
        ["Leading edge", `${section.origin.map(format).join(", ")} m`]];
      empty = "No section coordinates available.";
    }
    if (scene) {
      scene.highlight = lineVertices(paths);
      scene.request();
    }
    entries($("section-details"), pairs);
    $("section-canvas").style.visibility = plotPaths.length ? "visible" : "hidden";
    notice($("section-empty"), plotPaths.length ? "" : empty);
    drawSection();
  }
  $("section").onchange = showSection;
  $("slice-axis").onchange = showSection;
  $("slice-position").onchange = showSection;
  $("slice-range").oninput = event => {
    $("slice-position").value = event.target.value;
    showSection();
  };

  async function showLayers(reset = false) {
    const serial = ++revision;
    const previous = $("section").value;
    const indices = [...selected].sort((a, b) => a - b);
    const profiles = (group?.sections || []).map((item, index) => [String(index), item.label]);
    const slices = indices.filter(index => group.layers[index].kind === "mesh")
      .map(index => [`mesh-${index}`, `Slice · ${group.layers[index].label}`]);
    options($("section"), [["", "Choose a section"], ...profiles, ...slices]);
    if (!reset && [...profiles, ...slices].some(([key]) => key === previous)) $("section").value = previous;
    else if (profiles.length) $("section").value = profiles[0][0];
    showSection();
    if (reset) {
      scene?.set([]);
      fit();
    }
    if (indices.length) notice(message, "Loading geometry…");
    const results = await Promise.allSettled(indices.map(async index => {
      const layer = group.layers[index];
      let geometry = meshes.get(index);
      if (!geometry) {
        geometry = layer.kind === "mesh" ? decodeMesh(await loadData(layer.data)) : {positions: lineVertices(layer.lines)};
      }
      return {index, geometry, color: layerColors[index % layerColors.length]};
    }));
    if (serial !== revision) return;
    const items = results.filter(item => item.status === "fulfilled").map(item => item.value);
    for (const item of items) meshes.set(item.index, item.geometry);
    scene?.set(items);
    if (!scene) notice(message, "3D rendering is unavailable. Section profiles and run files are still available.");
    else if (results.some(item => item.status === "rejected")) notice(message, "One or more geometry layers could not be loaded.");
    else notice(message, items.length || group?.sections.length ? "" : (group ? "Turn on a geometry layer." : "This run has no viewable geometry."));
    const faces = items.reduce((total, item) => total + (group.layers[item.index].faces || 0), 0);
    $("geometry-count").textContent = items.length ? `${items.length} layer${items.length === 1 ? "" : "s"} · ${format(faces)} faces` : "";
    showSection();
  }

  function chooseStage() {
    group = run.groups[Number($("stage").value)];
    if (!$("stage").options.length) group = undefined;
    selected = new Set();
    meshes = new Map();
    sliceLayer = null;
    const layers = group?.layers || [];
    if (layers.length) selected.add(group.default ?? 0);
    $("layer-list").replaceChildren();
    if (scene) $("scene-caption").textContent = group ? group.stage : "";
    layers.forEach((layer, index) => {
      const row = node("div", undefined, "layer-item");
      const label = node("label");
      const text = node("span", layer.label);
      const toggle = document.createElement("input");
      toggle.type = "checkbox";
      toggle.checked = selected.has(index);
      toggle.style.accentColor = `rgb(${layerColors[index % layerColors.length].map(value => Math.round(value * 255)).join(",")})`;
      if (layer.faces) text.append(node("small", `${format(layer.faces)} faces · ${format(layer.vertices)} vertices`));
      toggle.onchange = () => {
        if (toggle.checked) selected.add(index);
        else selected.delete(index);
        showLayers(selected.size === 1 && toggle.checked);
      };
      const link = node("a", "File");
      link.href = layer.href;
      link.download = "";
      link.setAttribute("aria-label", `Download ${layer.label}`);
      label.append(toggle, text);
      row.append(label, link);
      $("layer-list").append(row);
    });
    if (!layers.length) $("layer-list").append(node("p", "No mesh layers available.", "notice"));
    showLayers(true);
  }

  const models = [...new Set([...run.models, ...run.groups.map(group => group.model)])];
  options($("model"), models.map(name => [name, name]));
  function chooseModel() {
    options($("stage"), run.groups.flatMap((group, index) => group.model === $("model").value ? [[index, group.stage]] : []));
    const full = [...$("stage").options].find(option => option.textContent === "Full-airframe solver");
    if (full) $("stage").value = full.value;
    chooseStage();
  }
  if (models.length && !run.groups.some(group => group.model === models[0])) {
    $("model").value = run.groups[0]?.model || models[0];
  }
  $("model").onchange = chooseModel;
  $("stage").onchange = chooseStage;
  chooseModel();
  if (run.warnings.length) {
    const notes = $("geometry-warnings");
    notes.hidden = false;
    notes.querySelector("ul").replaceChildren(...run.warnings.map(warning => node("li", warning)));
  }
}

function catalog(list, search, files, choose, details) {
  let active = null;
  function render() {
    const query = search.value.trim().toLowerCase();
    list.replaceChildren();
    const matches = files.filter(file => file.name.toLowerCase().includes(query));
    for (const file of matches) {
      const button = node("button", file.name.split("/").at(-1));
      button.type = "button";
      button.append(node("small", details(file)));
      if (file === active) button.setAttribute("aria-current", "true");
      button.onclick = () => select(file);
      list.append(button);
    }
    if (!matches.length) list.append(node("p", "No matching files.", "notice"));
  }
  function select(file) {
    active = file;
    for (const button of list.querySelectorAll("button[aria-current]")) button.removeAttribute("aria-current");
    const query = search.value.trim().toLowerCase();
    const index = files.filter(item => item.name.toLowerCase().includes(query)).indexOf(file);
    list.querySelectorAll("button")[index]?.setAttribute("aria-current", "true");
    choose(file);
  }
  search.oninput = render;
  render();
  return select;
}

const numeric = value => value?.trim() && Number.isFinite(Number(value));

function initializeTables(tables) {
  let active, table, rows = [], page = 0, sort = null, descending = false;
  const pageSize = 50, reportPlot = $("table-plot");
  function drawPlot() {
    if (!table || reportPlot.hidden) return;
    const x = Number($("plot-x").value), y = Number($("plot-y").value);
    const points = rows.flatMap(({row}) => numeric(row[x]) && numeric(row[y]) ? [[Number(row[x]), Number(row[y])]] : []);
    if (!points.length) {
      reportPlot.hidden = true;
      return;
    }
    plot($("data-canvas"), [points], table.headers[x], table.headers[y], {scatter: true});
  }
  const queuePlot = () => {
    reportPlot.hidden = !$("plot-x").value || !$("plot-y").value;
    if (!reportPlot.hidden) requestAnimationFrame(drawPlot);
  };
  new ResizeObserver(drawPlot).observe(reportPlot);
  $("plot-x").onchange = $("plot-y").onchange = queuePlot;

  function renderRows() {
    const start = page * pageSize;
    const visible = rows.slice(start, start + pageSize);
    $("row-count").textContent = rows.length
      ? `${format(start + 1)}–${format(start + visible.length)} of ${format(rows.length)} ${rows.length === 1 ? "row" : "rows"}`
      : "0 matching rows";
    $("prev").disabled = page === 0;
    $("next").disabled = start + pageSize >= rows.length;
    $("table-body").replaceChildren(...visible.map(({row, index}) => {
      const tr = node("tr"), lead = node("td");
      const button = node("button", String(index + 1), "point-link");
      button.type = "button";
      button.setAttribute("aria-label", `Inspect row ${index + 1}`);
      button.onclick = () => {
        $("point-title").textContent = `Data point · Row ${index + 1}`;
        entries($("point-values"), table.headers.map((header, col) => [header, row[col] || "—"]));
        $("point-detail").hidden = false;
        $("point-title").tabIndex = -1;
        $("point-title").focus();
      };
      lead.append(button);
      tr.append(lead, ...table.headers.map((_, col) => node("td", row[col] || "—")));
      return tr;
    }));
  }

  function filter() {
    const query = $("row-search").value.trim().toLowerCase();
    rows = table.rows.map((row, index) => ({row, index}));
    if (query) rows = rows.filter(({row}) => row.some(value => value.toLowerCase().includes(query)));
    if (sort !== null) rows.sort((a, b) => {
      const first = a.row[sort] || "", second = b.row[sort] || "";
      const comparison = numeric(first) && numeric(second) ? Number(first) - Number(second) : first.localeCompare(second, undefined, {numeric: true});
      return descending ? -comparison : comparison;
    });
    page = 0;
    $("point-detail").hidden = true;
    renderRows();
    queuePlot();
  }
  $("row-search").oninput = filter;
  $("prev").onclick = () => { page--; renderRows(); };
  $("next").onclick = () => { page++; renderRows(); };

  const select = catalog($("table-list"), $("table-search"), tables, async entry => {
    active = entry;
    $("table-title").textContent = entry.name.split("/").at(-1);
    $("table-path").textContent = entry.name;
    $("csv-download").hidden = false;
    $("csv-download").href = entry.href;
    $("table-content").hidden = true;
    let result;
    try {
      result = await loadData(entry.data);
    } catch (error) {
      if (active === entry) $("table-path").textContent = error.message;
      return;
    }
    if (active !== entry) return;
    table = result;
    sort = null;
    descending = false;
    $("row-search").value = "";
    const heading = node("tr");
    heading.append(node("th", "Row"));
    table.headers.forEach((header, column) => {
      const th = node("th"), button = node("button", header);
      button.type = "button";
      button.onclick = () => {
        descending = sort === column && !descending;
        sort = column;
        for (const item of heading.children) item.removeAttribute("aria-sort");
        th.setAttribute("aria-sort", descending ? "descending" : "ascending");
        filter();
      };
      th.append(button);
      heading.append(th);
    });
    $("table-head").replaceChildren(heading);
    const columns = table.headers.map((header, i) => [String(i), header])
      .filter(([index]) => table.rows.some(row => numeric(row[index])));
    for (const axis of ["plot-x", "plot-y"]) options($(axis), [["", "None"], ...columns]);
    if (columns.length >= 2) {
      const alpha = columns.find(([, name]) => name === "alpha_deg");
      const first = alpha || columns[0];
      $("plot-x").value = first[0];
      $("plot-y").value = (columns.find(([, name]) => name === "CL") || columns.find(([index]) => index !== first[0]))[0];
    }
    $("table-content").hidden = false;
    filter();
  }, file => `${file.name.split("/").slice(0, -1).join("/") || "Run"} · ${format(file.rows)} ${file.rows === 1 ? "row" : "rows"}`);
  if (tables.length) {
    const initial = tables.find(file => file.name === "full-airframe/totals.csv")
      || tables.find(file => file.name.endsWith("/polar.csv")) || tables[0];
    return () => { if (!active) select(initial); };
  }
  $("table-path").textContent = "No CSV tables were generated.";
  return () => {};
}

function initializeFiles(files, openTable) {
  let active;
  const select = catalog($("file-list"), $("file-search"), files, async file => {
    active = file;
    $("file-title").textContent = file.name.split("/").at(-1);
    $("file-path").textContent = `${file.name} · ${sizeText(file.bytes)}`;
    $("file-download").hidden = false;
    $("file-download").href = file.href;
    const preview = $("file-preview");
    preview.replaceChildren();
    if (file.kind === "image") {
      const image = document.createElement("img");
      image.src = file.href;
      image.alt = file.name.split("/").at(-1);
      preview.append(image);
    } else if (file.kind === "table") {
      const button = node("button", "Open data table");
      button.type = "button";
      button.onclick = () => openTable(file);
      preview.append(button);
    } else if (file.kind === "text") {
      preview.append(node("p", "Loading preview…", "muted"));
      try {
        const {text, truncated} = await loadData(file.data);
        if (active !== file) return;
        preview.replaceChildren();
        if (truncated) preview.append(node("p", "Preview shortened. Download the file for its complete contents.", "notice"));
        preview.append(node("pre", text));
      } catch (error) {
        if (active === file) preview.replaceChildren(node("p", error.message, "notice"));
      }
    } else {
      preview.append(node("p", "Download this file to open it in its native application.", "muted"));
    }
  }, file => file.name.split("/").slice(0, -1).join("/") || sizeText(file.bytes));
  return () => { if (!active && files.length) select(files.find(file => file.name === "settings_used.json") || files[0]); };
}

function start() {
  if (!run) {
    notice($("error"), "Results could not be loaded. Extract the complete ZIP and open index.html in your browser.");
    document.querySelector(".tabs").hidden = $("geometry").hidden = true;
    $("pdf").hidden = true;
    return;
  }
  $("run-title").textContent = run.title;
  document.title = run.title + " | Aero Analysis Toolkit";
  const failures = Object.values(run.stages).reduce((sum, count) => sum + count, 0);
  $("run-status").textContent = failures ? `Completed with ${failures} reported error${failures === 1 ? "" : "s"}` : "Run completed";
  if (failures) $("run-status").dataset.errors = "";
  if (run.started) notice($("run-date"), run.started.replace("T", " ").replace("+00:00", " UTC"));
  const fields = [["Airspeed", run.conditions.speed_m_s, "m/s"], ["Reference mass", run.conditions.mass_kg, "kg"],
    ["Altitude", run.conditions.altitude_m, "m"], ["Angle sweep", run.conditions.alpha_deg, "°"]];
  const conditions = $("conditions");
  for (const [label, value, unit] of fields) {
    if (value === null || (Array.isArray(value) && !value.length)) continue;
    const text = Array.isArray(value) ? `${format(value[0])} to ${format(value.at(-1))}` : format(value);
    const field = node("div");
    field.append(node("dt", label), node("dd", `${text} ${unit}`));
    conditions.append(field);
  }
  conditions.hidden = !conditions.children.length;
  $("pdf").href = run.pdf;
  $("markdown").href = run.markdown;
  initializeGeometry();
  const openData = initializeTables(run.files.filter(file => file.kind === "table"));
  const tabs = [...document.querySelectorAll("[data-view]")];
  const openFiles = initializeFiles(run.files, file => {
    view("data");
    $("table-search").value = file.name;
    $("table-search").dispatchEvent(new Event("input"));
    $("table-list").querySelector("button")?.click();
  });
  let reportLoaded = false;
  function view(name) {
    const selected = tabs.some(tab => tab.dataset.view === name) ? name : "geometry";
    for (const tab of tabs) {
      const active = tab.dataset.view === selected;
      tab.setAttribute("aria-pressed", String(active));
      $(tab.dataset.view).hidden = !active;
    }
    if (selected === "data") openData();
    if (selected === "files") openFiles();
    if (selected === "report" && !reportLoaded) {
      reportLoaded = true;
      loadData(run.report).then(result => { $("report-content").innerHTML = result.html; }, error => {
        reportLoaded = false;
        $("report-content").textContent = error.message;
      });
    }
  }
  for (const tab of tabs) tab.onclick = () => {
    location.hash = tab.dataset.view === "geometry" ? "#view-geometry" : `#view-${tab.dataset.view}`;
    view(tab.dataset.view);
  };
  window.addEventListener("hashchange", () => view(location.hash.slice(6)));
  view(location.hash.slice(6));
}

start();
