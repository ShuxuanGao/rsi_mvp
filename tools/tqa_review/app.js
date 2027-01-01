'use strict';
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
let LIST, ITEM, IDX = 0, T0 = Date.now(), QUEUE = [];
const ZH = {
  answer_correct: '预设答案是否正确', unique: '答案唯一性', needs_video: '是否需要看视频/听声音', reasoning: '实际考察内容',
  stem_hint: '题干暗示', distractor_quality: '干扰项整体质量', show_knowledge: '是否依赖剧集知识', translation_ok: '（无翻译，忽略）', overall: '总体结论',
  yes: '是', no: '否', unsure: '不确定', partly: '部分', other_defensible: '另有可辩护选项', no_correct: '没有正确选项',
  social_mind: '社会心智推理', dialogue_understanding: '跨句对话理解', simple_line_matching: '简单台词匹配', perception_only: '纯感知',
  none: '无', some: '有一些', strong: '强', mixed: '一般', weak: '弱', possible: '可能', ok: 'ok', minor: 'minor', bad: 'bad', na: 'na',
  keep: '保留', keep_after_edit: '修改后保留', reject: '淘汰',
  stem_reveals_answer: '题干泄露答案', options_unbalanced: '选项长度/风格不均', distractor_not_excluded: '干扰项无法被证据排除',
  distractor_absurd: '干扰项明显不合理', evidence_wrong: '证据描述错误', timestamp_wrong: '时间戳不对', identity_ambiguous: '人物指代不清',
  gap_or_missing_info: '依赖缺口/信息不足', answer_in_one_line: '单句台词即可作答', other: '其他'};
async function api(p, b) {
  const r = await fetch(p, b ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(b)} : {});
  const j = await r.json(); if (!r.ok) throw new Error(j.error || r.status); return j;
}
const radios = (n, opts, v, dis) => opts.map(o => `<label><input type="radio" name="${n}" value="${o}" ${v === o ? 'checked' : ''} ${dis}> ${esc(ZH[o] || o)}</label>`).join('');
const checks = (n, opts, v, dis) => opts.map(o => `<label><input type="checkbox" name="${n}" value="${o}" ${(v || []).includes(o) ? 'checked' : ''} ${dis}> ${esc(ZH[o] || o)}</label>`).join('');

function renderScene() {
  const sc = ITEM.scene, anchors = new Set(ITEM.step1.anchor_utts);
  $('#lines').innerHTML = sc.clips.map(c => `${c.gap_before && c.gap_before >= 1 ? `<div class="gap">— 缺口 ${c.gap_before.toFixed(1)} s —</div>` : ''}
    <div class="line ${anchors.has(c.utt) ? 'anchor' : ''}" data-u="${c.utt}"><b>${c.utt}</b><span class="muted">${esc(c.speaker)} · ${c.dur}s</span><span>${esc(c.text)}</span></div>`).join('');
  document.querySelectorAll('.line').forEach(d => d.onclick = () => play([+d.dataset.u]));
}
function play(utts) {
  QUEUE = utts.slice(); next();
}
function next() {
  const v = $('#vid'); const u = QUEUE.shift();
  document.querySelectorAll('.line').forEach(d => d.classList.toggle('on', +d.dataset.u === u));
  if (u === undefined) { $('#cur').textContent = '-'; return; }
  $('#cur').textContent = u; v.src = `/clip/${ITEM.scene.dialogue_id}/${u}`; v.play();
}
function render() {
  const s1 = ITEM.step1, S = ITEM.submitted, done1 = !!S['1'], done2 = !!S['2'];
  $('#prog').textContent = `第 ${IDX + 1}/${LIST.items.length} 题`;
  renderScene();
  let h = `<div class="panel"><h2>问题 <span class="muted">${esc(ITEM.uid)}</span></h2><div class="row">${esc(s1.question)}</div>
    ${s1.options.map(o => `<div class="opt"><b>${o.label}</b>${esc(o.text)}</div>`).join('')}
    <div class="muted">蓝色竖线标记的是题目锚定的台词。</div></div>`;
  const d1 = done1 ? 'disabled' : '', r1 = S['1'] || {};
  h += `<div class="panel ${done1 ? 'locked' : ''}" id="f1"><h2>Step 1：看完视频后独立作答${done1 ? ' <span class="ok">已锁定</span>' : ''}</h2>
    <div class="row">${radios('answer', ['A', 'B', 'C', 'D', 'cannot_determine'], r1.answer, d1).replace('cannot_determine', '无法判断')}</div>
    <div class="row"><span class="k">置信度</span>${radios('confidence', ['high', 'medium', 'low'], r1.confidence, d1)}</div>
    <div class="row"><span class="k">理由（可选）</span><textarea name="note" ${d1}>${esc(r1.note || '')}</textarea></div>
    ${done1 ? '' : '<button class="primary" onclick="sub1()">提交并揭示答案</button>'}</div>`;
  if (ITEM.step2) {
    const s2 = ITEM.step2, a = s2.auto, d2 = done2 ? 'disabled' : '', r2 = S['2'] || {};
    const mine = r1.answer, hit = mine === s2.answer;
    h += `<div class="panel"><h2>预设答案：<span class="tag">${s2.answer}</span> 你的答案：<span class="${hit ? 'ok' : 'bad'}">${esc(mine)}</span>
      <span class="tag">${esc(s2.target_category)}</span><span class="tag">${esc(s2.capability)}</span></h2>
      ${s2.options.map(o => `<div class="opt"><b>${o.label}</b>${esc(o.text)} <span class="tag">${esc(o.role)}</span>
        ${o.role !== 'correct' ? `<div class="role">排除依据：${esc(o.ruled_out_by)}${o.fact_ids.length ? ' · 场景事实 ' + o.fact_ids.map(i => esc(i + '：' + (s2.facts_used[i]?.fact || ''))).join('；') : ''}</div>` : ''}</div>`).join('')}
      <div class="row"><span class="k">生成器给出的证据</span>${s2.evidence.map(e => `<div><a href="#" onclick="play([${e.utt}]);return false">[第${e.utt}句 ${e.clip_time_s}s · ${esc(e.modality)}]</a> ${esc(e.observation)}</div>`).join('')}</div>
      <div class="row muted">模态要求：${esc(s2.modality_requirement)}：${esc(s2.modality_reason)}</div>
      <details class="row"><summary>自动核验结果</summary><table class="small">
        <tr><td>自动判定</td><td><b>${esc(a.status)}</b> ${a.hard.map(x => `<span class="tag bad">${esc(x)}</span>`).join('')} ${a.review.map(x => `<span class="tag">${esc(x)}</span>`).join('')}</td></tr>
        <tr><td>只给题干选项</td><td>${esc(JSON.stringify(a.text_qonly))}</td></tr><tr><td>给台词</td><td>${esc(JSON.stringify(a.text_transcript))}（台词可答：${a.transcript_sufficient}）</td></tr>
        <tr><td>音视频盲答</td><td>${esc(a.blind.answer)} ${esc(a.blind.confidence)} 其他可辩护：${esc((a.blind.other_defensible_options || []).join(','))}<br>${esc(a.blind.reasoning_brief)}</td></tr>
        <tr><td>审计</td><td>考察：${esc(a.audit.tests)}；唯一：${esc(a.audit.answer_unique)}<br>${esc(a.audit.notes)}</td></tr></table></details>
      <details class="row"><summary>证据卡相关条目</summary>${s2.card_entries.map(e => `<pre style="white-space:pre-wrap;font-size:12px">${esc(JSON.stringify(e, null, 1))}</pre>`).join('')}</details></div>`;
    h += `<div class="panel ${done2 ? 'locked' : ''}" id="f2"><h2>Step 2：质量评估${done2 ? ' <span class="ok">已锁定</span>' : ''}</h2>
      ${Object.keys(LIST.enums.e2).filter(k => k !== 'translation_ok').map(k => `<div class="row"><span class="k">${ZH[k]}</span>${radios(k, LIST.enums.e2[k], r2[k], d2)}</div>`).join('')}
      <div class="row"><span class="k">有问题的干扰项</span>${checks('bad_distractors', LIST.enums.list2.bad_distractors, r2.bad_distractors, d2)}</div>
      <div class="row"><span class="k">具体问题</span>${checks('issues', LIST.enums.list2.issues, r2.issues, d2)}</div>
      <div class="row"><span class="k">评语</span><textarea name="comment" ${d2}>${esc(r2.comment || '')}</textarea></div>
      <div class="row"><span class="k">建议修改（题干/选项）</span><textarea name="suggested_edit" ${d2}>${esc(r2.suggested_edit || '')}</textarea></div>
      ${done2 ? '' : '<button class="primary" onclick="sub2()">提交评估</button>'}</div>`;
  }
  h += `<div class="panel"><h2>补充备注</h2>${ITEM.notes.map(n => `<div class="muted">[${esc(n.saved_at)}] ${esc(n.note)}</div>`).join('')}
    <textarea id="notetxt"></textarea><button onclick="addNote()">保存备注</button></div>`;
  $('#right').innerHTML = h;
}
function vals(f) {
  const o = {}; f.querySelectorAll('input[type=radio]:checked').forEach(x => o[x.name] = x.value);
  f.querySelectorAll('input[type=checkbox]').forEach(x => { o[x.name] = o[x.name] || []; if (x.checked) o[x.name].push(x.value); });
  f.querySelectorAll('textarea').forEach(x => o[x.name] = x.value); return o;
}
function who() { const r = $('#reviewer').value.trim(); if (!r) alert('请先填写审核者'); else localStorage.setItem('tqa_reviewer', r); return r; }
window.sub1 = async () => { const r = who(); if (!r) return; const f = vals($('#f1')); f.seconds_spent = Math.round((Date.now() - T0) / 1000);
  try { await api('/api/submit', {uid: ITEM.uid, step: 1, reviewer: r, fields: f}); await load(IDX); } catch (e) { alert(e.message); } };
window.sub2 = async () => { const r = who(); if (!r) return;
  try { await api('/api/submit', {uid: ITEM.uid, step: 2, reviewer: r, fields: vals($('#f2'))}); await load(IDX); } catch (e) { alert(e.message); } };
window.addNote = async () => { const r = who(); if (!r) return;
  try { await api('/api/submit', {uid: ITEM.uid, step: 'note', reviewer: r, note: $('#notetxt').value}); await load(IDX); } catch (e) { alert(e.message); } };
window.play = play;
async function load(i) {
  IDX = (i + LIST.items.length) % LIST.items.length; $('#pick').value = IDX; T0 = Date.now();
  ITEM = await api('/api/item?id=' + encodeURIComponent(LIST.items[IDX].uid)); render();
}
async function init() {
  $('#reviewer').value = localStorage.getItem('tqa_reviewer') || '';
  LIST = await api('/api/list');
  $('#pick').innerHTML = LIST.items.map((x, i) => `<option value="${i}">${i + 1}. ${esc(x.uid)} ${x.steps_done.length === 2 ? '✓' : ''}</option>`).join('');
  $('#pick').onchange = e => load(+e.target.value);
  $('#prev').onclick = () => load(IDX - 1); $('#next').onclick = () => load(IDX + 1);
  $('#vid').onended = next;
  $('#playall').onclick = () => play(ITEM.scene.clips.map(c => c.utt));
  await load(0);
}
init().catch(e => document.body.insertAdjacentHTML('afterbegin', `<p class="bad">加载失败：${esc(e.message)}</p>`));
