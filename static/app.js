const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const f1 = n => n.toFixed(1), f2 = n => n.toFixed(2);

let lang = localStorage.getItem('lang') || (navigator.language.startsWith('ja') ? 'ja' : 'ko');
let file = null, isBusy = false;                       // 업로드
let summary = { people: [], relations: null, text: null }; // 참가자 목록과 최종 결과
let current = null, selected = 0;                      // 보고 있는 참가자와 타격
const t = (key, ...args) => { const v = TEXT[lang][key]; return typeof v === 'function' ? v(...args) : v; };

async function api(url, opts = {}) {
  let res;
  try { res = await fetch(url, { ...opts, headers: { 'X-Lang': lang } }); }
  catch { throw new Error(t('noServer')); }
  if (res.status === 204) return null;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error || t('failed', res.status));
  return body;
}
function pageError(e) { $('pageError').textContent = e ? e.message : ''; $('pageError').hidden = !e; }

/* 화면 전환: #upload, #person/<ID>, #final */
let routeNo = 0;
async function route() {
  const no = ++routeNo;
  let [view, pid] = location.hash.slice(1).split('/');
  if (!['upload', 'person', 'final'].includes(view)) view = summary.people.length ? 'final' : 'upload';
  pageError(null);
  hideTip();
  document.querySelectorAll('[data-view]').forEach(a => a.toggleAttribute('aria-current', a.dataset.view === view));
  const empty = view !== 'upload' && !summary.people.length;
  if (view === 'person' && !empty) {
    const ids = summary.people.map(p => p.participant_id);
    pid = pid ? decodeURIComponent(pid) : current ? current.participant_id : ids[ids.length - 1];
    if (!ids.includes(pid)) pid = ids[0];
    try {
      const next = await api('/api/participants/' + encodeURIComponent(pid));
      if (no !== routeNo) return; // 그 사이 다른 화면으로 옮겼다
      if (!current || current.participant_id !== pid || current.analyzed_at !== next.analyzed_at) selected = 0;
      current = next;
    } catch (e) { return pageError(e); }
  }
  for (const id of ['upload', 'person', 'final', 'empty']) $(id).hidden = id !== (empty ? 'empty' : view);
  if (empty) return;
  if (view === 'person') renderPerson();
  if (view === 'final') renderFinal();
}
window.onhashchange = () => { window.scrollTo(0, 0); route(); };
function go(hash) { if (location.hash === hash) route(); else location.hash = hash; }
const personHash = pid => '#person/' + encodeURIComponent(pid);
const loadSummary = async () => { summary = await api('/api/summary'); };

/* 언어: 결과 문장은 서버가 만들기 때문에 다시 받아온다 */
async function setLang(next) {
  lang = next;
  localStorage.setItem('lang', lang);
  document.documentElement.lang = lang;
  document.title = `HandBeat ${t('title')}`;
  document.querySelectorAll('[data-t]').forEach(el => { el.textContent = t(el.dataset.t); });
  document.querySelectorAll('[data-lang]').forEach(b => b.setAttribute('aria-pressed', b.dataset.lang === lang));
  for (const id of ['prev', 'next', 'prevPerson', 'nextPerson', 'scrub']) $(id).setAttribute('aria-label', t(id));
  $('people').setAttribute('aria-label', t('choosePerson'));
  $('plot').setAttribute('aria-label', t('plotLabel'));
  $('dlFinal').href = '/api/final/report.pdf?lang=' + lang;
  if (!isBusy) { status(''); $('overwrite').hidden = true; renderDrum(); }
  try { await loadSummary(); await route(); } catch (e) { pageError(e); if ($('upload').hidden && $('person').hidden && $('final').hidden) $('upload').hidden = false; }
}
document.querySelectorAll('[data-lang]').forEach(b => { b.onclick = () => setLang(b.dataset.lang); });

/* ---------- 영상 분석 ---------- */
// 드럼 테두리를 조이는 나사 8개. 받침(ears)은 금속 테두리 아래에, 나사(lugs)는 위에 그린다.
const around = shape => Array.from({ length: 8 }, (_, i) => {
  const a = (i * 45 + 22.5) * Math.PI / 180;
  return `<g transform="translate(${(276 * Math.sin(a)).toFixed(1)} ${(-276 * Math.cos(a)).toFixed(1)})">${shape}</g>`;
}).join('');
$('ears').innerHTML = around('<circle r="18" fill="#b4c0d2"/>');
$('lugs').innerHTML = around('<circle r="10.5" fill="#55637b"/><circle r="9" fill="url(#bolt)"/><rect x="-3.6" y="-3.6" width="7.2" height="7.2" rx="1.2" fill="#65738b"/>');

function status(msg, bad) {
  $('status').textContent = msg;
  $('status').hidden = !msg;
  $('status').className = bad ? 'error' : '';
}
function drumText(main, sub, pickLabel) { $('dropMain').textContent = main; $('dropSub').textContent = sub; $('pick').textContent = pickLabel; }
function renderDrum() {
  // 영상을 고르기만 해서는 올라가지 않으므로, 고른 영상과 다음에 할 일을 양쪽에 보여 준다.
  $('chosen').hidden = !file || isBusy;
  if (!file) return drumText(t('dropMain'), t('dropSub'), t('pick'));
  const name = file.name.length > 34 ? file.name.slice(0, 31) + '…' : file.name;
  const size = (file.size / 1048576).toFixed(1) + ' MB';
  $('chosenName').textContent = `${name} · ${size}`;
  drumText(t('picked'), `${name} · ${size}`, t('pickOther'));
}
function setFile(next) {
  file = next || null;
  const v = $('preview');
  if (v.src) URL.revokeObjectURL(v.src);
  v.hidden = !file;
  if (file) v.src = URL.createObjectURL(file); else { v.removeAttribute('src'); $('video').value = ''; }
  $('drop').classList.toggle('has', !!file);
  renderDrum();
}
function pick(next) {
  if (!next || isBusy) return;
  setFile(next);
  $('overwrite').hidden = true;
  status('');
}
$('preview').onerror = () => { $('preview').hidden = true; }; // 브라우저가 재생하지 못하는 형식도 분석은 된다
$('preview').onloadeddata = e => { e.target.currentTime = Math.min(1, e.target.duration / 2); };
$('pad').value = localStorage.getItem('blackCircleDiameter') || '';
$('video').onchange = e => pick(e.target.files[0]);
$('drop').onclick = e => { if (isBusy) e.preventDefault(); };
// 드럼을 빗나가도 브라우저가 영상을 열어버리지 않게 화면 전체에서 받는다.
$('upload').ondragover = e => { e.preventDefault(); if (!isBusy) $('drop').classList.add('over'); };
$('upload').ondragleave = e => { if (!$('upload').contains(e.relatedTarget)) $('drop').classList.remove('over'); };
$('upload').ondrop = e => { e.preventDefault(); $('drop').classList.remove('over'); pick(e.dataTransfer.files[0]); };
$('form').onsubmit = e => { e.preventDefault(); upload(false); };
$('overwrite').onclick = () => upload(true);
for (const id of ['pid', 'hand', 'pad']) $(id).oninput = () => {
  $(id).closest('.box').classList.remove('bad');
  $(id).removeAttribute('aria-invalid');
  if (id === 'pid') $('overwrite').hidden = true;
  if (!isBusy) status('');
};

function busy(on) {
  isBusy = on;
  $('submit').disabled = on;
  for (const id of ['pid', 'hand', 'pad', 'video']) $(id).disabled = on;
  $('drop').classList.toggle('working', on);
  $('drop').classList.remove('waiting');
  $('ring').style.strokeDasharray = '';
  if (!on) renderDrum();
}
function askOverwrite(pid) { status(t('exists', pid), true); $('overwrite').hidden = false; }
function invalid(id, msg) {
  $(id).closest('.box').classList.add('bad');
  $(id).setAttribute('aria-invalid', 'true');
  $(id).focus();
  status(t(msg), true);
}

function upload(overwrite) {
  if (isBusy) return;
  $('overwrite').hidden = true;
  const pid = $('pid').value.trim(), num = id => $(id).value.trim().replace(',', '.');
  if (!file) return status(t('needVideo'), true);
  if (!pid) return invalid('pid', 'needPid');
  if (!(+num('hand') > 0)) return invalid('hand', 'needHand');
  if (!(+num('pad') > 0)) return invalid('pad', 'needPad');
  if (!overwrite && summary.people.some(p => p.participant_id.toLowerCase() === pid.toLowerCase())) return askOverwrite(pid);
  localStorage.setItem('blackCircleDiameter', num('pad'));

  const data = new FormData();
  data.append('participant_id', pid);
  data.append('hand_size_cm', num('hand'));
  data.append('pad_diameter_cm', num('pad'));
  if (overwrite) data.append('overwrite', '1');
  data.append('video', file);

  busy(true);
  status('');
  drumText(t('uploading'), '0%', '');
  status(`${t('uploading')} 0%`);
  // fetch는 업로드 진행률을 알려주지 않아 XMLHttpRequest를 쓴다.
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/analyze');
  xhr.setRequestHeader('X-Lang', lang);
  xhr.upload.onprogress = e => {
    if (!e.lengthComputable) return;
    const pct = Math.round(e.loaded / e.total * 100);
    $('ring').style.strokeDasharray = `${pct} 100`;
    drumText(t('uploading'), pct + '%', '');
    status(`${t('uploading')} ${pct}%`);
  };
  xhr.onerror = () => { busy(false); status(t('cut'), true); };
  xhr.onload = () => {
    let body = {};
    try { body = JSON.parse(xhr.responseText); } catch {}
    if (xhr.status === 202) return poll(body.job_id);
    busy(false);
    if (body.exists) return askOverwrite(pid);
    status(body.error || t('failed', xhr.status), true);
  };
  xhr.send(data);
}

async function poll(id) {
  $('ring').style.strokeDasharray = '';
  $('drop').classList.add('waiting');
  try {
    for (;;) {
      const job = await api('/api/jobs/' + id);
      if (job.status === 'error') throw new Error(job.message);
      drumText(job.message, t('working'), '');
      status(job.message);
      if (job.status === 'done') {
        await loadSummary();
        setFile(null);
        $('pid').value = $('hand').value = '';
        busy(false);
        // 분석하는 동안 다른 화면을 보고 있었다면 그 화면을 새 결과로 갱신만 한다.
        if ($('upload').hidden) route(); else go(personHash(job.participant_id));
        return;
      }
      await new Promise(r => setTimeout(r, 700));
    }
  } catch (e) { busy(false); status(e.message, true); }
}

/* ---------- 결과 문장 ---------- */
function says(text) {
  return `<p class="lead">${esc(text.lead)}</p><p class="body">${esc(text.body)}</p>` +
    (text.warn ? `<p class="warn">${esc(text.warn)}</p>` : '') + (text.note ? `<p class="help">${esc(text.note)}</p>` : '');
}

/* ---------- 참가자별 결과 ---------- */
const base = () => '/api/participants/' + encodeURIComponent(current.participant_id);

function renderPerson() {
  const s = current.stats, ids = summary.people.map(p => p.participant_id), at = ids.indexOf(current.participant_id);
  $('people').innerHTML = ids.map(id => `<option value="${esc(id)}">${esc(t('person', id))}</option>`).join('');
  $('people').value = current.participant_id;
  $('prevPerson').disabled = at <= 0;
  $('nextPerson').disabled = at >= ids.length - 1;
  $('prevPerson').onclick = () => go(personHash(ids[at - 1]));
  $('nextPerson').onclick = () => go(personHash(ids[at + 1]));
  $('personText').innerHTML = says(current.text);
  $('dlPdf').href = base() + '/report.pdf?lang=' + lang;
  $('dlCsv').href = base() + '/files/hit_coordinates_final.csv';
  $('dlPng').href = base() + '/files/hit_scatter.png';
  $('stats').innerHTML = ['X', 'Y'].map(a =>
    `<tr><th>${t('axis' + a)}</th><td>${f2(s[`mean_${a}_cm`])}</td><td>${f2(s[`sd_${a}_cm`])}</td><td>${f2(s[`var_${a}_cm2`])}</td></tr>`).join('');
  $('rows').innerHTML = current.hits.map((h, i) =>
    `<tr><td>${i + 1}</td><td>${f2(h.video_time_s)}</td><td>${f2(h.X * s.cm_per_px)}</td><td>${f2(h.Y * s.cm_per_px)}</td><td>${t(h.used ? 'used' : 'unused')}</td></tr>`).join('');
  draw();
  drawTicks();
  select(selected);
}
$('people').onchange = e => go(personHash(e.target.value));

$('del').onclick = () => askDelete(current.participant_id);

/* 참가자 삭제: 되돌릴 수 없어 한 번 확인한다 */
function askDelete(pid) {
  const box = $('delDialog');
  $('delTitle').textContent = t('delTitle', pid);
  box.returnValue = '';
  box.onclose = async () => {
    if (box.returnValue !== 'yes') return;
    try {
      await api('/api/participants/' + encodeURIComponent(pid), { method: 'DELETE' });
      if (current && current.participant_id === pid) current = null;
      await loadSummary();
      // 참가자 화면에서 지웠으면 남은 참가자를, 최종 결과에서 지웠으면 새로 계산한 결과를 보여준다.
      if ($('person').hidden) await route(); else go('#person');
    } catch (e) { pageError(e); }
  };
  box.showModal();
}

function draw() {
  const { stats: s, hits, circle, pad_diameter_cm: d } = current, R = 300, k = R / circle.r, perCm = 2 * R / d;
  const x = v => (v * k).toFixed(1), y = v => (-v * k).toFixed(1);
  const mean = `translate(${x(s.mean_X_px)} ${y(s.mean_Y_px)})`;
  let rings = '';
  for (let cm = 5; cm * perCm < R - 12; cm += 5) {
    const r = cm * perCm;
    rings += `<circle r="${r.toFixed(1)}" fill="none" stroke="#3d4756"/><text x="6" y="${(r - 6).toFixed(1)}">${cm}cm</text>`;
  }
  $('plot').setAttribute('viewBox', '-348 -348 696 696');
  $('plot').innerHTML = `
    <circle r="346" fill="#c2d7f0"/><circle r="${R}" fill="#1b212b"/>
    <path d="M${-R} 0H${R}M0 ${-R}V${R}" stroke="#3d4756"/>
    <g fill="#c4ced9" font-size="14">${rings}</g>
    <ellipse transform="${mean}" rx="${(s.sd_X_px * k).toFixed(1)}" ry="${(s.sd_Y_px * k).toFixed(1)}" fill="#c2d7f0" fill-opacity=".28" stroke="#c2d7f0" stroke-width="1.5"/>
    ${hits.map((h, i) => `<g class="hit" data-i="${i}" role="button" aria-label="${t('hitTip', i + 1, f1(h.X * s.cm_per_px), f1(h.Y * s.cm_per_px))}" transform="translate(${x(h.X)} ${y(h.Y)})">
      <circle r="13" fill="transparent"/>${h.used
        ? '<circle class="dot" r="7" fill="#ffd23f" stroke="#1b212b" stroke-width="2"/>'
        : '<circle class="dot" r="6" fill="none" stroke="#c4ced9" stroke-width="2"/>'}</g>`).join('')}
    <g transform="${mean}" pointer-events="none"><path d="M-15 0h30M0 -15v30" stroke="#1b212b" stroke-width="8"/><path d="M-14 0h28M0 -14v28" stroke="#fff" stroke-width="4"/></g>
    <circle id="mark" r="15" fill="none" stroke="#fff" stroke-width="3" pointer-events="none"/>`;
  $('plot').querySelectorAll('.hit').forEach(g => {
    const i = +g.dataset.i, h = hits[i];
    g.onclick = () => select(i);
    withTip(g, t('hitTip', i + 1, f2(h.X * s.cm_per_px), f2(h.Y * s.cm_per_px)));
    g.onkeydown = e => { if (stepKey(e)) $('plot').querySelector(`[data-i="${selected}"]`).focus(); };
  });
}

/* 타격 시각을 눈금으로 늘어놓은 막대. 실제 리듬대로 간격이 벌어진다. */
function drawTicks() {
  const time = current.hits.map(h => h.video_time_s), from = time[0], span = time[time.length - 1] - from || 1;
  $('ticks').setAttribute('viewBox', '0 0 1000 44');
  $('ticks').innerHTML = current.hits.map((h, i) => {
    const x = ((time[i] - from) / span * 1000).toFixed(1);
    return `<line x1="${x}" x2="${x}" y1="12" y2="32"${h.used ? '' : ' class="out"'}/>`;
  }).join('');
  $('scrub').min = from;
  $('scrub').max = from + span;
}
function stepKey(e) {
  const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
  if (!step) return false;
  e.preventDefault();
  select(selected + step);
  return true;
}

let frameTimer;
function select(i) {
  const n = current.hits.length;
  i = Math.min(n - 1, Math.max(0, i));
  selected = i;
  const h = current.hits[i], marks = $('plot').querySelectorAll('.hit');
  marks.forEach((g, j) => g.setAttribute('tabindex', j === i ? 0 : -1));
  $('mark').setAttribute('transform', marks[i].getAttribute('transform'));
  [...$('ticks').children].forEach((l, j) => {
    l.classList.toggle('on', j === i);
    l.setAttribute('y1', j === i ? 3 : 12);
    l.setAttribute('y2', j === i ? 41 : 32);
  });
  $('hitTitle').textContent = t('hit', i + 1, n);
  $('hitInfo').textContent = t(h.used ? 'sec' : 'secOut', f2(h.video_time_s));
  $('scrub').value = h.video_time_s;
  $('scrub').setAttribute('aria-valuetext', t('hit', i + 1, n));
  $('prev').disabled = i === 0;
  $('next').disabled = i === n - 1;
  $('frame').alt = t('frameAlt', i + 1);
  const src = `${base()}/frames/${i}?v=${encodeURIComponent(current.analyzed_at)}`;
  // 막대를 끄는 동안 지나가는 장면까지 모두 요청하지 않는다.
  clearTimeout(frameTimer);
  frameTimer = setTimeout(() => {
    if ($('frame').getAttribute('src') === src) return;
    $('frameError').hidden = true;
    $('frame').hidden = false;
    $('frame').src = src;
  }, 80);
}
$('frame').onerror = () => { $('frame').hidden = true; $('frameError').hidden = false; };
$('prev').onclick = () => select(selected - 1);
$('next').onclick = () => select(selected + 1);
$('scrub').onkeydown = stepKey;
$('scrub').oninput = e => {
  const v = +e.target.value, time = current.hits.map(h => Math.abs(h.video_time_s - v));
  select(time.indexOf(Math.min(...time)));
};

/* ---------- 최종 결과 ---------- */
function renderFinal() {
  const { people, relations, text } = summary;
  $('finalText').innerHTML = says(text);
  $('charts').innerHTML = relations ? ['x', 'y'].map(a => chart(a, relations[a])).join('') : '';
  $('charts').querySelectorAll('.pt').forEach(g => {
    const p = people[+g.dataset.i];
    withTip(g, t('chartTip', p.participant_id, p.hand_size_cm, f2(p.stats[`var_${g.dataset.axis}_cm2`])));
    g.onclick = () => go(personHash(p.participant_id));
    g.onkeydown = e => { if (e.key === 'Enter') g.onclick(); };
  });
  $('pads').innerHTML = people.map(p => {
    const path = used => p.dots.filter(d => d[2] === used).map(d => `M${d[0]} ${-d[1]}h0`).join('');
    return `<a href="${personHash(p.participant_id)}"><svg viewBox="-1.17 -1.17 2.34 2.34" aria-hidden="true">
      <circle class="rim" r="1.16"/><circle r="1" fill="#1b212b"/><path d="M-1 0H1M0 -1V1" stroke="#3d4756" stroke-width=".008"/>
      <g stroke-linecap="round"><path d="${path(false)}" stroke="#8d99aa" stroke-width=".065"/><path d="${path(true)}" stroke="#ffd23f" stroke-width=".065"/></g>
      </svg><strong>${esc(p.participant_id)}</strong><span>${t('caption', p.hand_size_cm, p.stats.n_hits_detected)}</span></a>`;
  }).join('');

  const keys = ['mean_X_cm', 'mean_Y_cm', 'sd_X_cm', 'sd_Y_cm', 'var_X_cm2', 'var_Y_cm2'];
  const avg = get => people.reduce((sum, p) => sum + get(p), 0) / people.length;
  $('finalRows').innerHTML = people.map(p =>
    `<tr><td><a href="${personHash(p.participant_id)}">${esc(p.participant_id)}</a></td><td>${p.hand_size_cm}</td><td>${p.stats.n_hits_detected}</td><td>${p.stats.n_hits_used}</td>${keys.map(k => `<td>${f2(p.stats[k])}</td>`).join('')}<td><button class="danger small" data-del="${esc(p.participant_id)}" aria-label="${esc(t('delLabel', p.participant_id))}">${t('del')}</button></td></tr>`).join('') +
    (people.length > 1 ? `<tr class="sum"><td>${t('avgRow')}</td><td>${f1(avg(p => p.hand_size_cm))}</td><td>${f1(avg(p => p.stats.n_hits_detected))}</td><td>${f1(avg(p => p.stats.n_hits_used))}</td>${keys.map(k => `<td>${f2(avg(p => p.stats[k]))}</td>`).join('')}<td></td></tr>` : '');
  $('finalRows').querySelectorAll('[data-del]').forEach(b => { b.onclick = () => askDelete(b.dataset.del); });
}

function scale(lo, hi, count) {
  const raw = (hi - lo) / count, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].find(m => m * mag >= raw) * mag;
  const out = [];
  for (let i = Math.floor(lo / step); i <= Math.ceil(hi / step - 1e-9); i++) out.push(+(i * step).toFixed(6));
  return out;
}

function chart(axis, rel) {
  const { people } = summary, A = axis.toUpperCase(), W = 560, H = 380, L = 46, B = 48, T = 36, pad = 14;
  const hand = people.map(p => p.hand_size_cm), val = people.map(p => p.stats[`var_${A}_cm2`]);
  const lo = Math.min(...hand), hi = Math.max(...hand);
  const xs = scale(lo, hi, 5), ys = scale(0, Math.max(...val), 4);
  const x = v => L + pad + (v - xs[0]) / (xs[xs.length - 1] - xs[0]) * (W - L - 2 * pad);
  const y = v => H - B - v / ys[ys.length - 1] * (H - B - T);
  const line = v => rel.intercept + rel.slope * v;
  const p = rel.p < 0.001 ? 'p < 0.001' : `p = ${rel.p.toFixed(3)}`;
  // 사람이 적을 때만 점마다 ID를 붙인다. 많으면 겹쳐서 읽을 수 없다.
  const label = (q, i) => people.length <= 12 && q.participant_id.length <= 10
    ? `<text y="-13" text-anchor="middle" fill="#16203a" font-weight="600">${esc(q.participant_id)}</text>` : '';
  return `<section><h3>${t('chart' + A)}</h3><p>r = ${rel.r.toFixed(3)}, ${p}, n = ${people.length}</p>
    <svg viewBox="0 0 ${W} ${H}" role="group" aria-label="${t('chart' + A)}">
      <clipPath id="clip${A}"><rect x="${L}" y="${T}" width="${W - L}" height="${H - B - T}"/></clipPath>
      ${ys.map(v => `<path d="M${L} ${y(v).toFixed(1)}H${W}" stroke="#dde3ed"/><text x="${L - 10}" y="${(y(v) + 4.5).toFixed(1)}" text-anchor="end">${v}</text>`).join('')}
      ${xs.map(v => `<text x="${x(v).toFixed(1)}" y="${H - B + 20}" text-anchor="middle">${v}</text>`).join('')}
      <text x="0" y="12">${t('varAxis')}</text><text x="${W}" y="${H - 6}" text-anchor="end">${t('handAxis')}</text>
      <path clip-path="url(#clip${A})" d="M${x(lo).toFixed(1)} ${y(line(lo)).toFixed(1)}L${x(hi).toFixed(1)} ${y(line(hi)).toFixed(1)}" stroke="#5a6780" stroke-width="2"/>
      ${people.map((q, i) => `<g class="pt" data-i="${i}" data-axis="${A}" tabindex="0" role="link" aria-label="${esc(t('chartTip', q.participant_id, q.hand_size_cm, f2(val[i])))}" transform="translate(${x(hand[i]).toFixed(1)} ${y(val[i]).toFixed(1)})">
        <circle r="16" fill="transparent"/><circle class="dot" r="6.5" fill="#2449d8" stroke="#fff" stroke-width="2"/>${label(q, i)}</g>`).join('')}
    </svg></section>`;
}

/* 말풍선 */
function hideTip() { $('tip').hidden = true; }
function withTip(el, text) {
  const show = () => {
    const tip = $('tip'), r = el.getBoundingClientRect();
    tip.textContent = text;
    tip.hidden = false;
    tip.style.left = Math.min(innerWidth - tip.offsetWidth - 8, Math.max(8, r.left + r.width / 2 - tip.offsetWidth / 2)) + 'px';
    tip.style.top = (r.top > tip.offsetHeight + 10 ? r.top - tip.offsetHeight - 4 : r.bottom + 4) + 'px';
  };
  el.onmouseenter = el.onfocus = show;
  el.onmouseleave = el.onblur = hideTip;
}

setLang(lang);
