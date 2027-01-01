'use strict';
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
let LIST, ITEM, IDX = 0, QUEUE = [], T0 = Date.now(), BASE_SEC = 0, SAVE_T = null;
const ZH = {
  cannot_determine: '无法判断', certain: '确定（文本本身足以确定）', eliminated_some: '排除部分后选择', guess: '纯猜测',
  high: '高', medium: '中', low: '低',
  transcript_text: '台词内容', voice_prosody: '语气/声音', face_gesture: '表情/手势', scene_action: '画面动作/场景', show_knowledge: '剧集背景知识',
  yes: '是', no: '否', unsure: '不确定', partly: '部分', other_defensible: '另有可辩护选项', no_correct: '没有正确选项',
  text_enough: '只看台词就够', av_helps: '音视频有帮助但非必需', av_required: '必须看/听',
  social_mind: '社会心智推理', dialogue_understanding: '跨句对话理解', simple_line_matching: '简单台词匹配', perception_only: '纯感知',
  none: '无', some: '有一些', strong: '强', mixed: '一般', weak: '弱', possible: '可能',
  keep: '保留', keep_after_edit: '修改后保留', reject: '淘汰',
  stem_reveals_answer: '题干泄露答案', options_unbalanced: '选项长度/风格不均', distractor_not_excluded: '干扰项无法被证据排除',
  distractor_absurd: '干扰项明显不合理', evidence_wrong: '证据描述错误', timestamp_wrong: '时间戳不对', identity_ambiguous: '人物指代不清',
  gap_or_missing_info: '依赖缺口/信息不足', answer_in_one_line: '单句台词即可作答', capability_mislabeled: '能力标签不符', other: '其他'};
const LABEL = {
  1: {answer: '只看题干和选项，你会选', basis: '这个选择的依据', note: '理由（可选）'},
  2: {answer: '看完片段后你的答案', confidence: '置信度', relied_on: '主要依据（可多选）', note: '理由（可选）'},
  3: {answer_correct: '预设答案是否正确', unique: '答案唯一性', evidence_sufficient: '给出的证据是否足以支持答案',
      modality_dependency: '模态依赖：作答是否需要音视频', capability_match: '题目实际考察的能力与声明的能力是否一致',
      reasoning: '实际考察内容', stem_hint: '题干暗示', distractor_quality: '干扰项整体质量', show_knowledge: '是否依赖剧集知识',
      overall: '总体结论', bad_distractors: '有问题的干扰项', issues: '具体问题（选"修改后保留/淘汰"时，至少勾一项或写评语）',
      comment: '评语', suggested_edit: '建议修改（题干/选项）'}};
const REQ = {1: ['answer', 'basis'], 2: ['answer', 'confidence', 'relied_on'],
  3: ['answer_correct', 'unique', 'evidence_sufficient', 'modality_dependency', 'capability_match', 'reasoning', 'stem_hint', 'distractor_quality', 'show_knowledge', 'overall']};

async function api(p, b) {
  const r = await fetch(p, b ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(b)} : {});
  const j = await r.json(); if (!r.ok) throw new Error(j.error || r.status); return j;
}
const curStage = () => { const s = ITEM.submitted; return s['3'] ? 4 : s['2'] ? 3 : s['1'] ? 2 : 1; };
const sec = () => BASE_SEC + Math.round((Date.now() - T0) / 1000);

function field(stage, k, v, dis) {
  const allowed = LIST.schema[stage][k], req = REQ[stage].includes(k);
  const head = `<span class="k">${esc(LABEL[stage][k] || k)}${req ? ' <span class="req">*</span>' : ''}</span>`;
  if (allowed === 'str' || typeof allowed === 'string' || allowed === undefined || allowed === null)
    return `<div class="row" data-k="${k}">${head}<textarea name="${k}" ${dis}>${esc(v || '')}</textarea></div>`;
  if (Array.isArray(allowed[0]))
    return `<div class="row" data-k="${k}">${head}${allowed[0].map(o => `<label><input type="checkbox" name="${k}" value="${o}" ${(v || []).includes(o) ? 'checked' : ''} ${dis}> ${esc(ZH[o] || o)}</label>`).join('')}</div>`;
  return `<div class="row" data-k="${k}">${head}${allowed.map(o => `<label><input type="radio" name="${k}" value="${o}" ${v === o ? 'checked' : ''} ${dis}> ${esc(ZH[o] || o)}</label>`).join('')}</div>`;
}
function form(stage, title, hint) {
  const S = ITEM.submitted[String(stage)], done = !!S, dis = done ? 'disabled' : '';
  const v = S || (ITEM.drafts[String(stage)] || {}).fields || {};
  return `<div class="panel ${done ? 'locked' : ''}" id="f${stage}"><h2>${title}${done ? ' <span class="ok">已提交（锁定）</span>' : ''}</h2>
    ${hint ? `<div class="hint">${hint}</div>` : ''}
    ${Object.keys(LIST.schema[stage]).map(k => field(stage, k, v[k], dis)).join('')}
    ${done ? '' : `<button class="primary" onclick="submitStage(${stage})">提交第 ${stage} 阶段</button> <span class="muted">提交后不可修改，可在下方补充备注</span>`}</div>`;
}
function stageHead() {
  const c = curStage();
  return `<div class="stagehead">${['① 文本可答性', '② 音视频盲答', '③ 质量判断'].map((t, i) =>
    `<span class="${i + 1 < c ? 'done' : i + 1 === c ? 'cur' : ''}">${t}</span>`).join('')}</div>`;
}

function renderLeft() {
  if (!ITEM.scene) {
    $('#left').innerHTML = `<div class="panel placeholder">第 1 阶段只看题干和选项。<br>提交后这里会出现视频片段和台词。</div>`; return;
  }
  const sc = ITEM.scene, anchors = new Set(sc.anchor_utts);
  $('#left').innerHTML = `<div class="panel"><video id="vid" controls></video>
    <div class="row"><button id="playall">▶ 连续播放全部片段</button> <span class="muted">当前片段 <b id="cur">-</b>，点击台词播放单句；全长 ${sc.total_s}s</span></div>
    <div class="muted">片段之间不连续；红色行表示缺口（缺口中的内容不可用）。蓝色竖线是题目锚定的台词。</div>
    <div id="lines">${sc.clips.map(c => `${c.gap_before && c.gap_before >= 1 ? `<div class="gap">— 缺口 ${c.gap_before.toFixed(1)} s —</div>` : ''}
    <div class="line ${anchors.has(c.utt) ? 'anchor' : ''}" data-u="${c.utt}"><b>${c.utt}</b><span class="muted">${esc(c.speaker)} · ${c.dur}s</span><span>${esc(c.text)}</span></div>`).join('')}</div></div>`;
  document.querySelectorAll('.line').forEach(d => d.onclick = () => play([+d.dataset.u]));
  $('#vid').onended = nextClip;
  $('#playall').onclick = () => play(sc.clips.map(c => c.utt));
}
function play(utts) { QUEUE = utts.slice(); nextClip(); }
function nextClip() {
  const v = $('#vid'); if (!v) return; const u = QUEUE.shift();
  document.querySelectorAll('.line').forEach(d => d.classList.toggle('on', +d.dataset.u === u));
  if (u === undefined) { $('#cur').textContent = '-'; return; }
  $('#cur').textContent = u; v.src = `/clip/${ITEM.id}/${u}`; v.play().catch(() => {});
}
window.play = play;

function renderStage3Info() {
  const s3 = ITEM.stage3, mine = ITEM.submitted['2'].answer, hit = mine === s3.answer;
  return `<div class="panel"><h2>预设答案：<span class="tag">${s3.answer}</span> 你的盲答：<span class="${hit ? 'ok' : 'bad'}">${esc(ZH[mine] || mine)}</span>
    <span class="muted">（第 1 阶段：${esc(ZH[ITEM.submitted['1'].answer] || ITEM.submitted['1'].answer)}）</span></h2>
    <div class="row">声明的目标能力：<span class="tag">${esc(s3.capability)}</span> 题型：<span class="tag">${esc(s3.target_category)}</span></div>
    ${s3.options.map(o => `<div class="opt"><b>${o.label}</b>${esc(o.text)} <span class="tag">${esc(o.role)}</span>
      ${o.role !== 'correct' ? `<div class="role">排除依据：${esc(o.ruled_out_by)}${(o.fact_ids || []).length ? ' · 场景事实 ' + o.fact_ids.map(i => esc(i + '：' + (s3.facts_used[i]?.fact || ''))).join('；') : ''}</div>` : ''}</div>`).join('')}
    <div class="row"><span class="k">生成器给出的证据</span>${s3.evidence.map(e => `<div><a href="#" onclick="play([${e.utt}]);return false">[${esc(e.id)} · 第${e.utt}句 ${e.clip_time_s}s · ${esc(e.modality)}]</a> ${esc(e.observation)}</div>`).join('')}</div>
    <div class="row muted">生成器声明的模态要求：${esc(s3.modality_requirement)}：${esc(s3.modality_reason)}</div>
    ${s3.cot ? `<details class="row"><summary>生成器推理链</summary><pre style="white-space:pre-wrap;font-size:12px">${esc(typeof s3.cot === 'string' ? s3.cot : JSON.stringify(s3.cot, null, 1))}</pre></details>` : ''}
    <details class="row"><summary>证据卡相关条目</summary>${s3.card_entries.map(e => `<pre style="white-space:pre-wrap;font-size:12px">${esc(JSON.stringify(e, null, 1))}</pre>`).join('')}</details></div>`;
}
function renderAuto() {
  if (!ITEM.auto) return `<div class="panel muted">自动质检结果、实验组和分层会在全部 ${LIST.n} 题完成第 3 阶段后显示。</div>`;
  const a = ITEM.auto, h = ITEM.hidden;
  return `<div class="panel"><h2>自动质检结果（已全部完成，现已揭示）</h2><table class="small">
    <tr><td>来源</td><td>${esc(h.batch)} · ${esc(h.uid)} · 组 ${esc(h.group)} · 分层 <b>${esc(h.stratum)}</b> (${esc(h.tier)})</td></tr>
    <tr><td>自动判定</td><td><b>${esc(a.status)}</b> ${a.hard.map(x => `<span class="tag bad">${esc(x)}</span>`).join('')} ${a.review.map(x => `<span class="tag">${esc(x)}</span>`).join('')}</td></tr>
    <tr><td>只给题干选项</td><td>${esc(JSON.stringify(a.text_qonly))}</td></tr><tr><td>给台词</td><td>${esc(JSON.stringify(a.text_transcript))}（台词可答：${esc(a.transcript_sufficient)}）</td></tr>
    <tr><td>音视频盲答</td><td>${esc(a.blind.answer)} ${esc(a.blind.confidence)} 其他可辩护：${esc((a.blind.other_defensible_options || []).join(','))}<br>${esc(a.blind.reasoning_brief)}</td></tr>
    <tr><td>审计</td><td>考察：${esc(a.audit.tests)}；唯一：${esc(a.audit.answer_unique)}；能力判定：${esc(a.audit.capability_judged)}（匹配：${esc(a.audit.capability_match)}）<br>${esc(a.audit.notes)}</td></tr></table></div>`;
}
function render() {
  const done = LIST.items.filter(x => x.stages_done.includes('3')).length;
  $('#prog').textContent = `第 ${IDX + 1}/${LIST.n} 题 · 已完成 ${done}/${LIST.n}`; $('#barfill').style.width = (100 * done / LIST.n) + '%';
  renderLeft();
  const c = curStage(), s1 = ITEM.stage1;
  let h = `<div class="panel"><h2>题目 ${esc(ITEM.id)}</h2>${stageHead()}<div class="row">${esc(s1.question)}</div>
    ${s1.options.map(o => `<div class="opt"><b>${o.label}</b>${esc(o.text)}</div>`).join('')}</div>`;
  h += form(1, '第 1 阶段：只看题干和选项', '不看视频、不看台词。判断能否仅凭文字选出答案，并说明是确定、排除后选择还是纯猜测。');
  if (c >= 2) h += form(2, '第 2 阶段：看片段后盲答', '左侧播放片段（有声音）并阅读台词后作答。预设答案仍未显示。');
  if (c >= 3) h += renderStage3Info() + form(3, '第 3 阶段：质量判断', '对照预设答案、选项角色和证据做判断。');
  if (c >= 4) h += renderAuto();
  h += `<div class="panel"><h2>补充备注</h2>${ITEM.notes.map(n => `<div class="muted">[${esc(n.saved_at)}] ${esc(n.note)}</div>`).join('')}
    <textarea id="notetxt"></textarea><button onclick="addNote()">保存备注</button></div>`;
  $('#right').innerHTML = h;
  const f = $(`#f${c}`);
  if (f && c <= 3) f.addEventListener('input', () => { clearTimeout(SAVE_T); SAVE_T = setTimeout(() => saveDraft(c), 600); });
  if (f && c <= 3) f.addEventListener('change', () => { clearTimeout(SAVE_T); SAVE_T = setTimeout(() => saveDraft(c), 200); });
}
function vals(f) {
  const o = {};
  f.querySelectorAll('input[type=radio]:checked').forEach(x => o[x.name] = x.value);
  f.querySelectorAll('input[type=checkbox]').forEach(x => { o[x.name] = o[x.name] || []; if (x.checked) o[x.name].push(x.value); });
  f.querySelectorAll('textarea').forEach(x => o[x.name] = x.value); return o;
}
async function saveDraft(stage) {
  const f = $(`#f${stage}`); if (!f || ITEM.submitted[String(stage)]) return;
  try { const r = await api('/api/draft', {id: ITEM.id, stage, fields: vals(f), seconds: sec()});
    $('#saved').textContent = `草稿已自动保存 ${new Date().toLocaleTimeString()}`; ITEM.drafts[String(stage)] = {fields: vals(f), seconds: sec(), saved_at: r.saved_at};
  } catch (e) { $('#saved').textContent = '草稿保存失败：' + e.message; }
}
function who() {
  const r = $('#reviewer').value.trim();
  if (!r) { alert('请先在右上角填写审核者'); $('#reviewer').focus(); } else localStorage.setItem('tqa_calib_reviewer', r);
  return r;
}
window.submitStage = async stage => {
  const r = who(); if (!r) return; clearTimeout(SAVE_T);
  const f = $(`#f${stage}`); const v = vals(f);
  f.querySelectorAll('.row').forEach(x => x.classList.remove('miss'));
  try {
    await api('/api/submit', {id: ITEM.id, stage, reviewer: r, fields: v, seconds: sec()});
    await refreshList(); await load(IDX, true);
    if (stage === 3) { const n = firstOpen(IDX + 1); if (n !== null && n !== IDX && confirm('本题已完成。跳到下一道未完成的题？')) await load(n); }
  } catch (e) {
    const m = String(e.message);
    if (m.startsWith('missing:')) {
      const ks = m.slice(8).split(',');
      ks.forEach(k => { const row = f.querySelector(`.row[data-k="${k === 'issues_or_comment' ? 'issues' : k}"]`); if (row) row.classList.add('miss'); });
      const first = f.querySelector('.row.miss'); if (first) first.scrollIntoView({block: 'center'});
      alert('还有必填项没填（已标红）');
    } else alert(m);
  }
};
window.addNote = async () => { const r = who(); if (!r) return; const t = $('#notetxt').value.trim(); if (!t) return;
  try { await api('/api/submit', {id: ITEM.id, stage: 'note', reviewer: r, note: t}); await load(IDX, true); } catch (e) { alert(e.message); } };

function firstOpen(from = 0) {
  const n = LIST.n;
  for (let k = 0; k < n; k++) { const i = (from + k) % n; if (!LIST.items[i].stages_done.includes('3')) return i; }
  return null;
}
async function refreshList() {
  LIST = await api('/api/list');
  const cur = $('#pick').value;
  $('#pick').innerHTML = LIST.items.map((x, i) => `<option value="${i}">${x.id} ${x.stages_done.includes('3') ? '✓' : x.stages_done.length ? '…' + x.stages_done.length + '/3' : ''}</option>`).join('');
  if (cur) $('#pick').value = cur;
}
async function load(i, keepTimer) {
  if (ITEM && !keepTimer) { const c = curStage(); if (c <= 3) await saveDraft(c); }
  IDX = (i + LIST.n) % LIST.n; $('#pick').value = IDX; localStorage.setItem('tqa_calib_idx', IDX);
  ITEM = await api('/api/item?id=' + encodeURIComponent(LIST.items[IDX].id));
  const c = curStage(); BASE_SEC = ((ITEM.drafts[String(c)] || {}).seconds) || 0; T0 = Date.now(); QUEUE = [];
  render(); window.scrollTo(0, 0);
}
async function init() {
  $('#reviewer').value = localStorage.getItem('tqa_calib_reviewer') || '';
  $('#reviewer').onchange = () => localStorage.setItem('tqa_calib_reviewer', $('#reviewer').value.trim());
  await refreshList();
  $('#pick').onchange = e => load(+e.target.value);
  $('#prev').onclick = () => load(IDX - 1); $('#next').onclick = () => load(IDX + 1);
  $('#resume').onclick = () => { const n = firstOpen(); if (n === null) alert('全部完成'); else load(n); };
  window.addEventListener('beforeunload', () => { if (ITEM) { const c = curStage(); const f = $(`#f${c}`);
    if (f && c <= 3) navigator.sendBeacon('/api/draft', new Blob([JSON.stringify({id: ITEM.id, stage: c, fields: vals(f), seconds: sec()})], {type: 'application/json'})); } });
  const saved = +localStorage.getItem('tqa_calib_idx');
  const open = firstOpen();
  await load(open !== null ? open : (saved || 0));
}
init().catch(e => document.body.insertAdjacentHTML('afterbegin', `<p class="bad">加载失败：${esc(e.message)}</p>`));
