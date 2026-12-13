"use strict";

const conversation = document.querySelector("#conversation");
const composer = document.querySelector("#composer");
const input = document.querySelector("#message");
const mode = document.querySelector("#mode");
const modes = {llm: "AI Tool Calling", local: "本地零密鑰模式"};
const operators = {KMB: "九巴", CTB: "城巴"};
const examples = [
  "1A 到尖沙咀碼頭還有幾分鐘？", "查城巴 720 路線", "101 聯營路線",
  "旺角站有什麼車快到", "A21 去機場",
];
const locate = document.querySelector("#locate");
const clearLocation = document.querySelector("#clear-location");
const locationStatus = document.querySelector("#location-status");
const nearbyStops = document.querySelector("#nearby-stops");
const locationPrompt = locationStatus.textContent;
let currentLocation = null;
let locationVersion = 0;

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content != null) node.textContent = content;
  return node;
}

function button(label, action) {
  const node = element("button", "", label);
  node.type = "button";
  node.addEventListener("click", () => action(node));
  return node;
}

async function api(path, parameters = {}, options = {}) {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(parameters)) {
    if (value != null) query.set(key, value);
  }
  const search = query.toString();
  const response = await fetch(search ? `${path}?${search}` : path, {
    cache: "no-store",
    ...options,
  });
  if (!response.ok) throw new Error(`查詢失敗（HTTP ${response.status}）`);
  return response.json();
}

function warnings(target, items) {
  for (const message of items || []) target.append(element("p", "warning", message));
}

async function load(output, trigger, action) {
  trigger.disabled = true;
  output.setAttribute("aria-busy", "true");
  output.replaceChildren(element("p", "muted", "查詢中…"));
  try {
    await action();
  } catch (error) {
    output.replaceChildren();
    warnings(output, [error instanceof TypeError ? "連線失敗，請再試一次。" : error.message]);
  } finally {
    output.setAttribute("aria-busy", "false");
    trigger.disabled = false;
  }
}

function badge(operator) {
  const style = operator === "KMB" ? "kmb" : operator === "CTB" ? "ctb" : "";
  return element("span", `badge ${style}`, operators[operator] || operator);
}

function stopName(stop) {
  return stop.name_tc || stop.name_en;
}

function arrivalList(rows, describe) {
  if (!rows.length) return element("p", "muted", "暫無班次資料。");
  const list = element("ul", "arrival-list");
  const sorted = [...rows].sort((a, b) =>
    (a.remaining_minutes ?? Infinity) - (b.remaining_minutes ?? Infinity));
  for (const row of sorted) {
    const item = element("li");
    const minutes = row.remaining_minutes;
    item.append(
      element("span", "", describe(row)),
      element("span", "minutes", minutes == null ? "未有時間" : minutes === 0 ? "即將到站" : `${minutes} 分鐘`),
    );
    list.append(item);
  }
  return list;
}

function etaQuery({route, stop}) {
  return api("/api/eta", {
    operator: route.operator, route: route.route, direction: route.direction,
    service_type: route.service_type, stop_id: stop.stop_id,
  });
}

function routeArrivals(target, results) {
  if (!results.length) target.append(element("p", "muted", "暫無班次資料。"));
  for (const {route_stop: {route}, entries} of results) {
    target.append(
      element("h3", "", `${operators[route.operator]} ${route.route} 往 ${route.destination_tc || route.destination_en}`),
      arrivalList(entries, row => row.remark_tc || row.remark_sc || row.remark_en || "預計到站"),
    );
  }
}

function etaCard(detail, initial) {
  const card = element("section", "card");
  const output = element("div");
  output.setAttribute("aria-live", "polite");
  const refresh = button("刷新到站時間", trigger => load(output, trigger, async () => {
    const {eta_results, warnings: messages} = await etaQuery(detail);
    output.replaceChildren();
    routeArrivals(output, eta_results);
    warnings(output, messages);
  }));
  card.append(element("h3", "", stopName(detail.stop)), output, element("div", "controls"));
  card.lastChild.append(refresh);
  if (initial) routeArrivals(output, [initial]);
  return {card, refresh};
}

function sameRoute(a, b) {
  return a.operator === b.operator && a.route === b.route &&
    a.direction === b.direction && a.service_type === b.service_type;
}

function routeCard(initial, initialStops, joint) {
  let route = initial;
  const card = element("section", "card");
  const heading = element("h3", "card-heading");
  const destination = element("p");
  const details = element("details");
  const list = element("div");
  const selected = element("div");
  const status = element("div");
  status.setAttribute("aria-live", "polite");

  function render(stops) {
    heading.replaceChildren(element("span", "route-no", route.route), badge(route.operator));
    if (joint) heading.append(element("span", "badge joint", "聯營路線"));
    destination.textContent = `${route.origin_tc || route.origin_en} → ${route.destination_tc || route.destination_en}`;
    list.replaceChildren();
    selected.replaceChildren();
    const matching = stops.filter(item => sameRoute(item.route, route))
      .sort((a, b) => a.sequence - b.sequence);
    if (!matching.length) {
      list.append(element("p", "muted", "暫無沿途站點資料。"));
      return;
    }
    const items = element("ol", "stop-list");
    for (const item of matching) {
      const row = element("li");
      const pick = button("", () => {
        const {card: arrival, refresh} = etaCard(item);
        selected.replaceChildren(arrival);
        refresh.focus();
        refresh.click();
      });
      pick.append(element("span", "sequence", item.sequence), document.createTextNode(stopName(item.stop)));
      row.append(pick);
      items.append(row);
    }
    list.append(items);
  }

  const switchDirection = button("切換方向", trigger => load(status, trigger, async () => {
    const direction = route.direction === "outbound" ? "inbound" : "outbound";
    const data = await api(`/api/routes/${encodeURIComponent(route.route)}`, {
      operator: route.operator, direction,
    });
    status.replaceChildren();
    const next = data.routes.find(candidate => candidate.service_type === route.service_type) || data.routes[0];
    if (next) {
      route = next;
      joint = data.is_joint_route ?? joint;
      render(data.route_stops);
    } else if (!data.warnings.length) {
      status.append(element("p", "muted", "此路線暫無反方向資料。"));
    }
    warnings(status, data.warnings);
  }));

  details.append(element("summary", "", "沿途站點"), list, selected);
  const controls = element("div", "controls");
  controls.append(switchDirection);
  card.append(heading, destination, controls, status, details);
  render(initialStops);
  return card;
}

function stopCard(stop, rows, distance) {
  const card = element("section", "card");
  const heading = element("h3", "card-heading");
  heading.append(badge(stop.operator), document.createTextNode(stopName(stop)));
  const output = element("div");
  output.setAttribute("aria-live", "polite");

  function render(arrivals) {
    output.replaceChildren(arrivalList(arrivals.filter(row => row.route), row => {
      const destination = row.dest_tc || row.dest_sc || row.dest_en;
      const remark = row.rmk_tc || row.rmk_sc || row.rmk_en;
      return [row.route, destination && `往 ${destination}`, remark].filter(Boolean).join(" · ");
    }));
  }

  const refresh = button("刷新本站班次", trigger => load(output, trigger, async () => {
    const data = await api(`/api/stop-eta/${encodeURIComponent(stop.operator)}/${encodeURIComponent(stop.stop_id)}`);
    render(data.stop_etas);
    warnings(output, data.warnings);
  }));
  if (distance != null) {
    refresh.className = "card-heading nearby-stop";
    refresh.replaceChildren(
      badge(stop.operator), document.createTextNode(stopName(stop)),
      element("span", "distance", `${distance} 米 · 查班次`),
    );
    card.append(refresh, output);
    return card;
  }
  const controls = element("div", "controls");
  controls.append(refresh);
  card.append(heading, output, controls);
  render(rows);
  return card;
}

function renderReply(target, reply) {
  target.append(element("p", "answer", reply.answer));
  warnings(target, reply.warnings);
  const shown = new Set();
  for (const route of reply.routes) {
    const key = JSON.stringify([route.operator, route.route, route.service_type]);
    if (shown.has(key)) continue;
    shown.add(key);
    target.append(routeCard(route, reply.route_stops, reply.is_joint_route));
  }
  for (const result of reply.eta_results) target.append(etaCard(result.route_stop, result).card);
  if (!reply.routes.length || reply.stop_etas.length) {
    for (const stop of reply.matched_stops) {
      const rows = reply.stop_etas.filter(row => row.operator === stop.operator && row.stop_id === stop.stop_id);
      target.append(stopCard(stop, rows));
    }
  }
}

async function send(message) {
  const question = element("p", "bubble question", message);
  const answer = element("article", "bubble");
  answer.setAttribute("aria-label", "助手回覆");
  answer.setAttribute("aria-busy", "true");
  const status = element("p", "muted", "正在查詢巴士資料…");
  status.setAttribute("role", "status");
  answer.append(status);
  conversation.append(question, answer);
  question.scrollIntoView({block: "nearest"});
  try {
    const reply = await api("/api/chat", {}, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({message, ...currentLocation}),
    });
    mode.textContent = modes[reply.mode];
    answer.replaceChildren();
    renderReply(answer, reply);
  } catch (error) {
    answer.replaceChildren();
    warnings(answer, [error instanceof TypeError ? "連線失敗，請再試一次。" : error.message]);
  } finally {
    answer.setAttribute("aria-busy", "false");
  }
}

async function showNearby(latitude, longitude, label, version) {
  currentLocation = {latitude, longitude};
  locationStatus.textContent = `${label} · 正在查詢附近車站…`;
  nearbyStops.replaceChildren();
  nearbyStops.setAttribute("aria-busy", "true");
  try {
    const data = await api("/api/stops/nearby", {lat: latitude, lng: longitude});
    if (version !== locationVersion) return;
    if (data.nearby_stops.length) {
      locationStatus.textContent = `${label} · 找到 ${data.nearby_stops.length} 個附近車站`;
      for (const {stop, distance_m} of data.nearby_stops) {
        nearbyStops.append(stopCard(stop, [], distance_m));
      }
    } else {
      locationStatus.textContent = data.warnings.length
        ? `${label} · 暫時無法確認附近車站。`
        : `${label} · 附近找不到香港巴士站，你可能不在香港境內。`;
    }
    warnings(nearbyStops, data.warnings);
  } catch (error) {
    if (version !== locationVersion) return;
    locationStatus.textContent = `${label} · 查詢附近車站失敗，請再試一次。`;
  } finally {
    if (version === locationVersion) nearbyStops.setAttribute("aria-busy", "false");
  }
}

locate.addEventListener("click", () => {
  const version = ++locationVersion;
  clearLocation.hidden = false;
  currentLocation = null;
  nearbyStops.replaceChildren();
  nearbyStops.setAttribute("aria-busy", "false");
  if (!navigator.geolocation) {
    locationStatus.textContent = "此瀏覽器無法提供定位，可以選擇香港示例位置。";
    return;
  }
  locationStatus.textContent = "正在向瀏覽器取得位置…";
  navigator.geolocation.getCurrentPosition(({coords}) => {
    if (version === locationVersion) showNearby(coords.latitude, coords.longitude, "目前位置", version);
  }, error => {
    if (version !== locationVersion) return;
    locationStatus.textContent = error.code === 1
      ? "未獲定位權限，可以在瀏覽器允許定位或選擇香港示例位置。"
      : "暫時無法取得位置，請重試或選擇香港示例位置。";
  }, {timeout: 12000});
});

clearLocation.addEventListener("click", () => {
  locationVersion += 1;
  currentLocation = null;
  clearLocation.hidden = true;
  locationStatus.textContent = locationPrompt;
  nearbyStops.replaceChildren();
  nearbyStops.setAttribute("aria-busy", "false");
  locate.focus();
});

for (const [name, lat, lng] of [
  ["尖沙咀", 22.2946, 114.1695], ["旺角", 22.3193, 114.1694], ["中環", 22.2819, 114.1585],
]) {
  document.querySelector("#location-examples").append(button(name, () => {
    clearLocation.hidden = false;
    showNearby(lat, lng, `${name}示例位置`, ++locationVersion);
  }));
}

for (const example of examples) document.querySelector("#examples").append(button(example, () => send(example)));
document.querySelector("#nearby-question").addEventListener("click", event => send(event.currentTarget.textContent));
composer.addEventListener("submit", event => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message) return;
  input.value = "";
  send(message);
});

api("/api/health").then(data => {
  mode.textContent = modes[data.mode];
}).catch(() => {
  mode.textContent = "服務暫未連線";
});
