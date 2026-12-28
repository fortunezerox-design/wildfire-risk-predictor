// Emberline page logic: read the inputs, ask the Flask API, draw the results.
const $ = (id) => document.getElementById(id);
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const BAND_COLOURS = { Low: "#4D7C0F", Moderate: "#B7791F", High: "#C2410C", Extreme: "#7F1D1D" };

// label, unit, slider min, slider max
const WEATHER = {
  Temperature: ["Temperature", "°C", -10, 50],
  RH: ["Humidity", "%", 0, 100],
  Ws: ["Wind", "km/h", 0, 80],
  Rain: ["Rain, 24 h", "mm", 0, 100],
};
const INDICES = {
  FFMC: ["Dryness of surface litter", 0, 101],
  DMC: ["Dryness of the top soil layer", 0, 300],
  DC: ["Deep drought, builds over weeks", 0, 1000],
  ISI: ["How fast a fire would spread", 0, 60],
  BUI: ["Fuel available to burn", 0, 300],
  FWI: ["Overall fire intensity", 0, 100],
};

let history = null;   // 30-day weather after a place is loaded
let map, pin;

// ---------------------------------------------------------------- helpers
async function getJSON(url, options) {
  const r = await fetch(url, options);
  if (!r.ok) throw new Error((await r.json()).error || "Request failed");
  return r.json();
}

function sliderHTML(id, label, min, max, value) {
  return `<div class="slider"><div class="top"><span>${label}</span><b id="${id}-v">${value.toFixed(1)}</b></div>
    <input type="range" id="${id}" min="${min}" max="${max}" step="0.1" value="${value}"></div>`;
}

function setValue(id, v) {
  $(id).value = v;
  if ($(id + "-v")) $(id + "-v").textContent = Number(v).toFixed(1);
}

function readInputs() {
  const out = { Latitude: +$("Latitude").value, Longitude: +$("Longitude").value, Month: +$("Month").value };
  for (const id of [...Object.keys(WEATHER), ...Object.keys(INDICES)]) out[id] = +$(id).value;
  return out;
}

// tiny SVG line chart (no chart library needed)
function sparkline(values, colour = "#C2410C") {
  const w = 220, h = 38, lo = Math.min(...values), hi = Math.max(...values), span = hi - lo || 1;
  const pts = values.map((v, i) => `${(i * w / (values.length - 1)).toFixed(1)},${(h - 3 - (v - lo) / span * (h - 6)).toFixed(1)}`);
  const [lx, ly] = pts[pts.length - 1].split(",");
  return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
    <polyline points="${pts.join(" ")}" fill="none" stroke="${colour}" stroke-width="1.6" vector-effect="non-scaling-stroke"/>
    <circle cx="${lx}" cy="${ly}" r="2.6" fill="${colour}"/></svg>`;
}

// 30-day chart with axes; series = [{key, colour, area}]
function lineChart(rows, series) {
  const w = 640, h = 170, padL = 34, padB = 20, padT = 8;
  const all = series.flatMap((s) => rows.map((r) => r[s.key]));
  const hi = Math.max(...all) * 1.1 || 1, lo = Math.min(0, ...all);
  const x = (i) => padL + i * (w - padL - 6) / (rows.length - 1);
  const y = (v) => padT + (h - padT - padB) * (1 - (v - lo) / (hi - lo));
  let svg = `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">`;
  for (let k = 0; k <= 3; k++) {            // grid lines + y labels
    const v = lo + (hi - lo) * k / 3;
    svg += `<line x1="${padL}" x2="${w}" y1="${y(v)}" y2="${y(v)}" stroke="#D9D2C3"/>
            <text x="${padL - 6}" y="${y(v) + 3}" text-anchor="end">${v.toFixed(0)}</text>`;
  }
  rows.forEach((r, i) => {                  // a date label every 7 days
    if (i % 7 === 0 || i === rows.length - 1) {
      const d = new Date(r.date);
      const anchor = i === rows.length - 1 ? "end" : i === 0 ? "start" : "middle";
      svg += `<text x="${x(i)}" y="${h - 4}" text-anchor="${anchor}">${d.getDate()} ${MONTHS[d.getMonth()]}</text>`;
    }
  });
  for (const s of series) {
    const pts = rows.map((r, i) => `${x(i).toFixed(1)},${y(r[s.key]).toFixed(1)}`).join(" ");
    if (s.area) svg += `<polygon points="${x(0)},${y(lo)} ${pts} ${x(rows.length - 1)},${y(lo)}" fill="${s.colour}" opacity="0.18"/>`;
    svg += `<polyline points="${pts}" fill="none" stroke="${s.colour}" stroke-width="1.8" vector-effect="non-scaling-stroke"/>`;
  }
  return svg + "</svg>";
}

// ---------------------------------------------------------------- drawing
function drawTiles(inputs) {
  $("tiles").innerHTML = Object.entries(WEATHER).map(([id, [label, unit]]) => {
    const past = history ? history.map((d) => d[id]) : null;
    return `<div class="card tile"><div class="eyebrow">${label}</div>
      <div><span class="value">${inputs[id].toFixed(1)}</span><span class="unit">${unit}</span></div>
      ${past ? sparkline(past) : '<div style="height:38px"></div>'}
      <div class="foot">${past ? `30-day range ${Math.min(...past).toFixed(0)} to ${Math.max(...past).toFixed(0)}` : "manual input"}</div></div>`;
  }).join("");
}

function drawIndices(inputs, percentiles) {
  const band = (p) => (p < 0.25 ? "Low" : p < 0.5 ? "Moderate" : p < 0.75 ? "High" : "Extreme");
  $("indices").innerHTML = '<div class="eyebrow">Fire weather indices, vs. training data</div>' +
    Object.entries(INDICES).map(([id, [desc]]) => {
      const p = percentiles[id];
      return `<div class="idx"><div class="code">${id}</div>
        <div><div class="desc">${desc}</div><div class="track">
          <div class="fill" style="width:${(p * 100).toFixed(0)}%;background:${BAND_COLOURS[band(p)]}"></div></div></div>
        <div class="val">${inputs[id].toFixed(1)}<span class="pct">${(p * 100).toFixed(0)}th pct</span></div></div>`;
    }).join("");
}

function drawCharts() {
  if (!history) return;
  $("chart-fwi").innerHTML = lineChart(history, [{ key: "FWI", colour: "#C2410C", area: true }]);
  $("chart-trh").innerHTML = lineChart(history, [{ key: "Temperature", colour: "#C2410C" }, { key: "RH", colour: "#3B6E8F" }]);
}

let timer;
function update() {                         // wait a moment while a slider is moving
  clearTimeout(timer);
  timer = setTimeout(runPrediction, 120);
}

async function runPrediction() {
  const inputs = readInputs();
  const res = await getJSON("/api/predict", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(inputs),
  });
  const colour = BAND_COLOURS[res.band];
  $("prob").innerHTML = `${Math.round(res.probability * 100)}<small>%</small>`;
  $("prob").style.color = colour;
  $("band").textContent = res.band;
  $("band").style.background = colour;
  $("marker").style.left = `calc(${(res.probability * 100).toFixed(1)}% - 1px)`;
  $("zone").textContent = res.climate_zone;
  $("outside").hidden = res.outside.length === 0;
  $("outside").textContent = `Outside the range of the training data: ${res.outside.join(", ")}. Treat this result with extra care.`;
  drawTiles(inputs);
  drawIndices(inputs, res.percentiles);
  if (!history) {
    $("place").textContent = `Manual scenario · ${inputs.Latitude.toFixed(1)}°, ${inputs.Longitude.toFixed(1)}°`;
    $("stamp").textContent = `No location loaded · ${MONTHS[inputs.Month - 1]} · slider values`;
  }
  movePin(inputs.Latitude, inputs.Longitude);
}

function movePin(lat, lon) {
  if (!window.L) return;                    // map library didn't load (offline)
  if (!map) {
    map = L.map("map", { zoomControl: true, attributionControl: true }).setView([lat, lon], 5);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { attribution: "&copy; OpenStreetMap contributors" }).addTo(map);
    pin = L.circleMarker([lat, lon], { radius: 9, color: "#C2410C", fillColor: "#C2410C", fillOpacity: 0.85 }).addTo(map);
  }
  pin.setLatLng([lat, lon]);
  map.setView([lat, lon], map.getZoom());
}

// ---------------------------------------------------------------- live weather search
$("search-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("search").value.trim();
  if (!q) return;
  $("search-msg").textContent = "Searching ...";
  $("results").innerHTML = "";
  try {
    const places = await getJSON(`/api/search?q=${encodeURIComponent(q)}`);
    $("search-msg").textContent = places.length ? "Pick a place:" : "No place found with that name.";
    $("results").innerHTML = places.map((p, i) => `<li data-i="${i}">${p.label}</li>`).join("");
    document.querySelectorAll("#results li").forEach((li) =>
      li.addEventListener("click", () => loadPlace(places[li.dataset.i])));
  } catch {
    $("search-msg").textContent = "Can't reach the weather service. Use the sliders below.";
  }
});

async function loadPlace(place) {
  $("search-msg").textContent = `Reading 30 days of weather for ${place.label} ...`;
  try {
    const live = await getJSON(`/api/live?lat=${place.lat}&lon=${place.lon}`);
    for (const [id, v] of Object.entries(live.values)) setValue(id, v);
    $("Latitude").value = place.lat;
    $("Longitude").value = place.lon;
    $("Month").value = live.month;
    history = live.history;
    const d = new Date(live.date);
    $("place").textContent = place.label;
    $("stamp").textContent = `Bulletin · ${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()} · 12:00 local`;
    $("search-msg").textContent = "Loaded. Move any slider to test a scenario.";
    $("results").innerHTML = "";
    drawCharts();
    runPrediction();
  } catch {
    $("search-msg").textContent = "Couldn't load the weather right now. Use the sliders below.";
  }
}

// ---------------------------------------------------------------- model card + data tabs
async function loadModelCard() {
  const m = await getJSON("/api/model");
  const params = Object.entries(m.best_params).map(([k, v]) => `${k.replace("model__", "")}=${v}`).join(", ");
  $("pipeline").innerHTML = `<div class="eyebrow">scikit-learn pipeline</div><p class="mono">
    weather, fire indices, latitude, longitude, month &rarr; SimpleImputer(median) &rarr; StandardScaler<br>
    climate zone &rarr; SimpleImputer(most_frequent) &rarr; OneHotEncoder<br>
    &rarr; <b>${m.best_model}</b> (${params})</p>
    <p class="note">Chosen by GridSearchCV with 5-fold cross-validation (F1 = ${m.cv_f1.toFixed(2)}),
    then scored once on ${m.n_test} held-out test samples it had never seen.</p>`;
  $("scores").innerHTML = [["Accuracy", "test_accuracy"], ["Precision", "test_precision"], ["Recall", "test_recall"],
    ["F1", "test_f1"], ["ROC-AUC", "test_roc_auc"]].map(([name, key]) =>
    `<div class="card tile"><div class="eyebrow">${name}</div><div class="value">${m[key].toFixed(2)}</div>
     <div class="foot">test set</div></div>`).join("");
  if (m.accuracy_by_continent) {
    $("continents").innerHTML = '<div class="eyebrow">Test accuracy by continent</div>' +
      Object.entries(m.accuracy_by_continent).map(([name, r]) =>
        `<div class="idx"><div class="code" style="grid-column:span 2">${name}</div>
         <div class="val">${r.accuracy.toFixed(2)}<span class="pct">${r.n} samples</span></div></div>`).join("");
  }
  if (m.weather_only_test_accuracy !== undefined) {
    const gain = m.test_accuracy - m.weather_only_test_accuracy;
    $("baseline").innerHTML = `<div class="eyebrow">Weather alone vs. with place and month</div>
      <div class="tile"><span class="value">${m.weather_only_test_accuracy.toFixed(2)}</span>
      <span class="unit">&rarr; ${m.test_accuracy.toFixed(2)}</span></div>
      <p class="note">Test accuracy with weather alone, then with latitude, longitude and month added.
      ${gain > 0.02 ? "Many fires follow a yearly season (dry seasons, crop burning), so knowing where and when helps."
                    : "Here, place and month added little on top of the weather."}</p>`;
  }
  if (m.confusion_matrix) {
    const [[tn, fp], [fn, tp]] = m.confusion_matrix;
    $("cm").innerHTML = `<div class="eyebrow">Confusion matrix, test set</div><div class="cm">
      <div></div><div>predicted: no fire</div><div>predicted: fire</div>
      <div>actual: no fire</div><div class="cell good">${tn}</div><div class="cell bad">${fp}</div>
      <div>actual: fire</div><div class="cell bad">${fn}</div><div class="cell good">${tp}</div></div>
      <p class="note">Green = correct. ${fn} real fires were missed, ${fp} false alarms.</p>`;
  }
}

let worldDrawn = false;
async function drawWorld() {
  if (worldDrawn || !window.L) return;
  worldDrawn = true;
  const pts = await getJSON("/api/samples");
  const world = L.map("world", { attributionControl: true, worldCopyJump: true }).setView([15, 10], 2);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { attribution: "&copy; OpenStreetMap contributors" }).addTo(world);
  for (const [lat, lon, fire] of pts) {
    const c = fire ? "#C2410C" : "#4D7C0F";
    L.circleMarker([lat, lon], { radius: 2.5, color: c, fillColor: c, fillOpacity: 0.7, weight: 0 }).addTo(world);
  }
}

document.querySelectorAll(".tab").forEach((btn) => btn.addEventListener("click", () => {
  document.querySelectorAll(".tab, .panel").forEach((el) => el.classList.remove("active"));
  btn.classList.add("active");
  $(btn.dataset.tab).classList.add("active");
  if (btn.dataset.tab === "data") drawWorld();
  if (btn.dataset.tab === "desk" && map) map.invalidateSize();
}));

// ---------------------------------------------------------------- start
async function start() {
  const meta = await getJSON("/api/meta");
  const f = meta.features;
  $("weather-sliders").innerHTML = Object.entries(WEATHER).map(([id, [label, unit, lo, hi]]) =>
    sliderHTML(id, `${label} (${unit})`, lo, hi, f[id].median)).join("");
  $("index-sliders").innerHTML = Object.entries(INDICES).map(([id, [, lo, hi]]) =>
    sliderHTML(id, id, lo, hi, f[id].median)).join("");
  $("Month").innerHTML = MONTHS.map((m, i) => `<option value="${i + 1}">${m}</option>`).join("");
  $("Month").value = new Date().getMonth() + 1;
  const fires = meta.n_samples;
  $("data-note").textContent = `${fires.toLocaleString()} samples from 2023: real fires seen by NASA MODIS satellites ` +
    "and fire-free days at the same places. Weather from the Open-Meteo archive.";

  document.querySelectorAll("aside input, aside select").forEach((el) => {
    if (el.id === "search") return;
    el.addEventListener("input", () => {
      if ($(el.id + "-v")) $(el.id + "-v").textContent = Number(el.value).toFixed(1);
      update();
    });
  });
  runPrediction();
  loadModelCard();
}
start();
