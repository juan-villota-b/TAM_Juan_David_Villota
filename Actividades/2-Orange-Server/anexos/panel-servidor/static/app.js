/* Orange Pi 4A Server Status — instrument panel */
'use strict';

const $ = (id) => document.getElementById(id);
const MAXH = 90;
const hist = { cpu: [], temp: [], gw: [], inet: [] };
let ws = null;
let pollTimer = null;
let last = null;
let tab = 'cpu';

/* ------------------------------------------------------------------ utils */

function esc(v) {
  return String(v ?? '').replace(/[&<>"]/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]
  ));
}

function bytes(n) {
  if (n == null) return '—';
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0, v = n;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return v.toFixed(v >= 100 || i === 0 ? 0 : 1) + ' ' + u[i];
}

function rate(n) {
  return n == null ? '—' : bytes(n) + '/s';
}

function uptime(s) {
  if (!s) return '—';
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  return (d ? d + 'd ' : '') + h + 'h ' + m + 'm';
}

function pctCls(p, a = 60, b = 85) {
  return p >= b ? 'bad' : p >= a ? 'warn' : 'ok';
}

function tempCls(t) {
  return t >= 80 ? 'bad' : t >= 70 ? 'warn' : 'ok';
}

function push(arr, v) {
  arr.push(v);
  if (arr.length > MAXH) arr.shift();
}

function num(v, digits = 1) {
  return v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(digits);
}

function shortTemp(name) {
  const map = {
    cpul_thermal_zone: 'cpu izq',
    cpub_thermal_zone: 'cpu der',
    gpu_thermal_zone: 'gpu',
    npu_thermal_zone: 'npu',
    ddr_thermal_zone: 'ddr',
  };
  return map[name] || name.replace('_thermal_zone', '');
}

/* ----------------------------------------------------------------- charts */

function spark(canvas, values, color, opts = {}) {
  if (!canvas) return;
  const fill = opts.fill !== false;
  const headroom = opts.headroom || 1;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 300;
  const h = canvas.clientHeight || 44;
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (values.length < 2) return;

  const max = Math.max(...values, 1) * headroom;
  const pad = 2;
  const pts = values.map((v, i) => [
    pad + ((w - 2 * pad) * i) / (values.length - 1),
    h - pad - ((h - 2 * pad) * Math.min(v, max)) / max,
  ]);

  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.4;
  ctx.stroke();

  if (!fill) return;

  ctx.lineTo(pts[pts.length - 1][0], h - pad);
  ctx.lineTo(pts[0][0], h - pad);
  ctx.closePath();
  ctx.globalAlpha = 0.16;
  ctx.fillStyle = color;
  ctx.fill();
  ctx.globalAlpha = 1;
}

/* ----------------------------------------------------------------- render */

function render(d) {
  last = d;

  $('ident-sub').textContent =
    `${d.host.model || 'Orange Pi'} · ${(d.host.os || '').replace(/^./, (c) => c.toUpperCase())} · kernel ${d.host.kernel || '—'} · ${d.host.arch || ''}`;
  $('hostname').textContent = d.host.name || '—';
  const when = new Date(d.ts);
  $('clock').textContent = when.toLocaleTimeString();
  $('foot-update').textContent = 'actualizado ' + when.toLocaleTimeString();

  const c = d.cpu || {};
  const m = d.mem || {};
  const temps = d.temps || [];
  const maxTemp = temps.length ? Math.max(...temps.map((t) => t.c)) : null;
  const w = d.wifi || {};
  const lat = d.lat || {};

  /* bus strip */
  $('i-cpu').textContent = num(c.pct, 1);
  $('i-cpu-sub').textContent = c.load ? `load ${c.load.map((x) => x.toFixed(2)).join(' ')}` : '—';
  $('i-mem').textContent = num(m.pct, 0);
  $('i-mem-sub').textContent = `${bytes(m.used)} de ${bytes(m.total)} · ${uptime(d.host.uptime)}`;
  $('i-temp').textContent = maxTemp == null ? '—' : num(maxTemp, 1);
  $('i-temp-sub').textContent = temps.length ? `${temps.length} zonas · ${num(Math.min(...temps.map((t) => t.c)), 1)}–${num(maxTemp, 1)}` : 'sin sensores';
  $('i-link').textContent = w.on ? w.dbm : (lat.inet != null ? lat.inet : '—');
  $('i-link-unit').textContent = w.on ? 'dBm' : 'ms';
  $('i-link-sub').textContent = w.on
    ? `${w.ssid} · ${Math.round(w.freq || 0)} MHz · gw ${num(lat.gw, 1)} ms`
    : `inet ${num(lat.inet, 1)} ms`;

  /* cpu */
  if (c.per) {
    $('cpu-gov').textContent = c.gov ? `governor ${c.gov}` : '';
    const cores = $('cores');
    if (cores.children.length !== c.per.length) {
      cores.innerHTML = c.per.map((_, i) => `<div class="core" title="core ${i}"><i></i><span>${i}</span></div>`).join('');
    }
    [...cores.children].forEach((el, i) => {
      const v = c.per[i] ?? 0;
      el.querySelector('i').style.height = Math.max(4, Math.min(100, v)) + '%';
    });
    const fm = c.freq || [];
    const lo = fm.length ? Math.min(...fm) : 0;
    const hi = fm.length ? Math.max(...fm) : 0;
    $('cpu-freq').textContent = fm.length ? `${(lo / 1000).toFixed(2)}–${(hi / 1000).toFixed(2)} GHz` : '—';
    $('cpu-load').textContent = c.load ? c.load.join(' · ') : '—';
    push(hist.cpu, c.pct);
    spark($('cpu-spark'), hist.cpu, '#e8873a');
  }

  /* memory */
  if (m.total) {
    const bar = $('mem-bar');
    bar.style.width = m.pct + '%';
    bar.className = pctCls(m.pct);
    $('mem-used').textContent = `${bytes(m.used)} / ${bytes(m.total)}`;
    $('mem-avail').textContent = bytes(m.avail);
    $('mem-bc').textContent = `${bytes(m.buf)} / ${bytes(m.cache)}`;
    $('swap-bar').style.width = (m.swap_pct || 0) + '%';
    $('swap-used').textContent = m.swap_total
      ? `${bytes(m.swap_used)} / ${bytes(m.swap_total)} (${num(m.swap_pct, 0)}%)`
      : 'sin swap';
  }

  /* disk */
  const dk = d.disk || {};
  $('fs-list').innerHTML = (dk.fs || []).map((f) => `
    <div class="kv"><span>${esc(f.m)} · ${esc(f.f)}</span><b>${bytes(f.used)} / ${bytes(f.total)}</b></div>
    <div class="meter"><div class="${pctCls(f.pct, 75, 90)}" style="width:${f.pct}%"></div></div>
  `).join('');
  $('disk-r').textContent = rate(dk.rb);
  $('disk-w').textContent = rate(dk.wb);

  /* processes */
  const p = d.procs || {};
  $('procs-meta').textContent = p.total ? `${p.total} procesos · ${p.threads} hilos · ${p.zombies} ${p.zombies === 1 ? 'zombie' : 'zombies'}` : '';
  renderProcs();

  /* network */
  $('wifi').textContent = w.on
    ? `${w.ssid} · ${Math.round(w.freq || 0)} MHz · ${w.dbm} dBm · tx ${w.tx || '—'}`
    : 'sin conexión';
  const sb = $('sig-bar');
  sb.style.width = (w.pct || 0) + '%';
  sb.className = w.pct >= 60 ? 'ok' : w.pct >= 35 ? 'warn' : 'bad';
  $('lat').textContent = `gw ${num(lat.gw, 1)} ms · inet ${num(lat.inet, 1)} ms`;
  if (lat.gw != null) push(hist.gw, lat.gw);
  if (lat.inet != null) push(hist.inet, lat.inet);
  spark($('lat-spark'), hist.inet, '#4fb38a', { fill: false, headroom: 1.25 });

  const ifs = (d.net && d.net.ifaces) || [];
  $('iface-table').innerHTML =
    '<tr><th>interfaz</th><th>estado</th><th>IPv4</th><th class="num">rx / tx</th></tr>' +
    ifs.map((i) => `
      <tr>
        <td>${esc(i.n)}</td>
        <td class="${i.up ? 'ok' : 'bad'}">${i.up ? 'up' : 'down'}</td>
        <td class="dim">${esc((i.v4 || []).join(', ') || '—')}</td>
        <td class="num dim">${rate(i.rx)} / ${rate(i.tx)}</td>
      </tr>`).join('');

  /* sensors + power */
  $('temps').innerHTML = temps.map((t) => `
    <div class="chip"><i>${esc(shortTemp(t.n))}</i><b class="${tempCls(t.c)}">${num(t.c, 1)}°</b></div>
  `).join('');
  const pw = d.power || {};
  $('pmic').textContent = pw.online
    ? `USB-C presente · límite ${pw.limit_ma} mA · PMIC ${num(pw.pmic_temp, 1)}°C`
    : 'sin alimentación externa detectada';
  $('rails').innerHTML = (pw.rails || []).map((r) => `
    <div class="rail"><span>${esc(r.n)}</span><b>${(r.mv / 1000).toFixed(2)} V</b></div>
  `).join('');

  /* services + docker */
  const svc = d.svc || {};
  $('svc').textContent = svc.running ?? '—';
  $('svc-failed').innerHTML = (svc.failed || []).length
    ? `<span class="bad">${svc.failed.map(esc).join(', ')}</span>`
    : '<span class="ok">ninguna</span>';
  $('docker').innerHTML = (d.docker || []).length
    ? d.docker.map((x) => `
      <div class="ctr">
        <div class="row1"><span>${esc(x.name)}</span><span class="state ${x.state === 'running' ? 'ok' : 'bad'}">${esc(x.state)}</span></div>
        <div class="row2">${esc(x.image)} · ${esc(x.status || '')}</div>
        <div class="row2">${esc(x.ports || 'sin puertos publicados')}</div>
        ${x.cpu ? `<div class="row3"><span>cpu ${esc(x.cpu)}</span><span>mem ${esc(x.mem)} (${esc(x.mem_pct)})</span></div>` : ''}
      </div>`).join('')
    : '<div class="sub">sin contenedores</div>';

  /* sessions + updates */
  const se = d.sess || {};
  $('ssh').textContent = `${se.ssh ?? 0}`;
  $('sess-table').innerHTML =
    '<tr><th>usuario</th><th>tty</th><th>desde</th><th>origen</th></tr>' +
    ((se.list || []).length
      ? se.list.map((s) => `
        <tr><td>${esc(s.user)}</td><td class="dim">${esc(s.tty)}</td><td class="dim">${esc(s.since)}</td><td class="dim">${esc(s.from)}</td></tr>`).join('')
      : '<tr><td colspan="4" class="dim">sin sesiones</td></tr>');

  const up = d.upd || {};
  $('upd').textContent = up.count ?? '—';
  $('upd-list').textContent = (up.list || []).length ? up.list.slice(0, 6).join(', ') : '';

  /* peripherals */
  const ts = d.tailscale || {};
  $('ts').innerHTML = ts.state
    ? `${esc(ts.state)} · <span class="${ts.online ? 'ok' : 'bad'}">${ts.online ? 'online' : 'offline'}</span> · ${esc(ts.ip || '—')}`
    : '—';
  $('peers').innerHTML = (ts.peers || []).map((x) => `
    <span class="peer"><b>${esc(x.name)}</b> <span class="${x.online ? 'on' : 'off'}">${x.online ? 'on' : 'off'}</span></span>
  `).join('');

  const ph = d.periph || {};
  $('usb').innerHTML = (ph.usb || []).length
    ? ph.usb.map((u) => `<li><b>${esc(u.bus)}/${esc(u.dev)}</b><span>${esc(u.id)}</span><span>${esc(u.name)}</span></li>`).join('')
    : '<li>sin dispositivos</li>';
  $('block-table').innerHTML =
    '<tr><th>nombre</th><th class="num">tamaño</th><th>tipo</th><th>montaje</th></tr>' +
    ((ph.block || []).length
      ? ph.block.map((b) => `
        <tr><td>${esc(b.name)}</td><td class="num dim">${esc(b.size)}</td><td class="dim">${esc(b.type)}</td><td class="dim">${esc(b.mount || '—')}</td></tr>`).join('')
      : '<tr><td colspan="4" class="dim">—</td></tr>');
}

function renderProcs() {
  const p = last?.procs;
  if (!p) return;
  const rows = tab === 'cpu' ? (p.top_cpu || []) : (p.top_mem || []);
  $('proc-table').querySelector('tbody').innerHTML = rows.map((x) => `
    <tr>
      <td class="num dim">${x.pid}</td>
      <td class="dim">${esc(x.user)}</td>
      <td title="${esc(x.name)}">${esc(x.name)}</td>
      <td class="num">${num(x.cpu, 1)}%</td>
      <td class="num dim">${bytes(x.rss)}</td>
    </tr>`).join('');
}

/* --------------------------------------------------------------- transport */

function setConn(on) {
  $('dot').classList.toggle('on', on);
  $('live-label').textContent = on ? 'en vivo' : 'reconectando';
}

async function gunzip(buf) {
  const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
  return await new Response(stream).text();
}

function startPolling() {
  if (pollTimer) return;
  pollTimer = setInterval(async () => {
    try {
      const r = await fetch('/api/snapshot', { cache: 'no-store' });
      render(await r.json());
      setConn(true);
    } catch {
      setConn(false);
    }
  }, 2000);
}

function connect() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.binaryType = 'arraybuffer';

  ws.onopen = () => {
    setConn(true);
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  };

  ws.onmessage = async (ev) => {
    try {
      render(JSON.parse(await gunzip(ev.data)));
    } catch (err) {
      console.error('decompress', err);
    }
  };

  ws.onclose = () => {
    setConn(false);
    startPolling();
    setTimeout(connect, 2500);
  };

  ws.onerror = () => {
    try { ws.close(); } catch { /* noop */ }
  };
}

document.querySelectorAll('.tabs button').forEach((b) => {
  b.addEventListener('click', () => {
    tab = b.dataset.tab;
    document.querySelectorAll('.tabs button').forEach((x) => x.classList.toggle('on', x === b));
    renderProcs();
  });
});

if (!('DecompressionStream' in window)) {
  startPolling();
} else {
  connect();
}
