(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  let sid = 'ta_' + Math.random().toString(36).slice(2, 10);
  let mode = 'direct'; // 'direct' | 'think' | 'tool'
  let busy = false;

  function escHtml(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  /* ---------------------------------------------------------------- 主题 & 模式 */
  function syncButtons() {
    const theme = document.documentElement.dataset.theme;
    document.querySelectorAll('#themeToggle button').forEach((b) => {
      b.setAttribute('aria-pressed', b.dataset.theme === theme ? 'true' : 'false');
    });
    document.querySelectorAll('#modeToggle button').forEach((b) => {
      b.setAttribute('aria-pressed', b.dataset.mode === mode ? 'true' : 'false');
    });
  }

  document.querySelectorAll('#themeToggle button').forEach((b) => {
    b.addEventListener('click', () => {
      const t = b.dataset.theme;
      document.documentElement.dataset.theme = t;
      const mc = $('metaThemeColor');
      if (mc) mc.setAttribute('content', t === 'dark' ? '#141413' : '#ffffff');
      try { localStorage.setItem('ta-theme', t); } catch (e) {}
      syncButtons();
    });
  });

  document.querySelectorAll('#modeToggle button').forEach((b) => {
    b.addEventListener('click', () => {
      if (busy) return;
      mode = b.dataset.mode;
      syncButtons();
    });
  });

  syncButtons();

  /* ---------------------------------------------------------------- 权重热切换 */
  const modelSel = $('modelSelect');
  async function loadModelList() {
    if (!modelSel) return;
    try {
      const r = await fetch('/api/models');
      if (!r.ok) return;
      const data = await r.json();
      modelSel.innerHTML = '';
      for (const m of (data.models || [])) {
        const opt = document.createElement('option');
        opt.value = m.id;
        opt.textContent = m.label;
        if (m.id === data.active_id) opt.selected = true;
        modelSel.appendChild(opt);
      }
    } catch (e) {}
  }

  if (modelSel) {
    modelSel.addEventListener('change', async () => {
      if (busy) { loadModelList(); return; }
      const targetId = modelSel.value;
      const hintEl = $('composerHint');
      busy = true;
      modelSel.disabled = true;
      $('btnSend').disabled = true;
      if (hintEl) {
        hintEl.textContent = '正在热切换权重…';
        hintEl.classList.remove('is-warn');
      }
      try {
        const r = await fetch('/api/model', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id: targetId }),
        });
        const res = await r.json();
        if (!r.ok || !res.ok) throw new Error(res.error || ('HTTP ' + r.status));
        sid = 'ta_' + Math.random().toString(36).slice(2, 10);
        document.querySelectorAll('#thread .msg').forEach((n) => n.remove());
        const w = $('welcome');
        if (w) w.hidden = false;
        if (hintEl) hintEl.textContent = '已切换至 ' + (res.active_label || targetId) + ' · 当前仅支持英文提问';
      } catch (err) {
        if (hintEl) {
          hintEl.textContent = '切换失败：' + err.message;
          hintEl.classList.add('is-warn');
        }
        await loadModelList();
      } finally {
        busy = false;
        modelSel.disabled = false;
        $('btnSend').disabled = false;
      }
    });
    loadModelList();
  }

  /* ---------------------------------------------------------------- Markdown 渲染 */
  function renderInline(text) {
    let s = escHtml(text);
    s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
    s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
    return s;
  }

  function renderMarkdown(raw) {
    const clean = String(raw || '').replace(/<tool_call>[\s\S]*?<\/tool_call>/g, '').trim();
    if (!clean) return '';

    const parts = [];
    const fenceRe = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
    let last = 0;
    let m;
    while ((m = fenceRe.exec(clean)) !== null) {
      if (m.index > last) parts.push({ type: 'text', val: clean.slice(last, m.index) });
      parts.push({ type: 'code', lang: m[1] || 'code', val: m[2].replace(/\n$/, '') });
      last = fenceRe.lastIndex;
    }
    if (last < clean.length) parts.push({ type: 'text', val: clean.slice(last) });

    return parts.map((p) => {
      if (p.type === 'code') {
        const id = 'cb_' + Math.random().toString(36).slice(2, 8);
        return `<div class="code-wrap">` +
          `<div class="code-head"><span>${escHtml(p.lang)}</span><button type="button" class="copy-btn" data-copy-id="${id}">复制</button></div>` +
          `<pre id="${id}">${escHtml(p.val)}</pre></div>`;
      }
      const paras = p.val.trim().split(/\n{2,}/).filter(Boolean);
      return paras.map((para) => `<p>${renderInline(para).replace(/\n/g, '<br>')}</p>`).join('');
    }).join('');
  }

  function splitThink(fullText) {
    const openIdx = fullText.indexOf('<think>');
    if (openIdx === -1) return { think: '', inThink: false, answer: fullText };
    const afterOpen = fullText.slice(openIdx + 7);
    const closeIdx = afterOpen.indexOf('</think>');
    if (closeIdx === -1) {
      return { think: afterOpen.trimStart(), inThink: true, answer: fullText.slice(0, openIdx).trim() };
    }
    const think = afterOpen.slice(0, closeIdx).trim();
    const answer = (fullText.slice(0, openIdx) + afterOpen.slice(closeIdx + 8)).trim();
    return { think, inThink: false, answer };
  }

  /* ---------------------------------------------------------------- 对话流 */
  function scrollBottom() {
    window.scrollTo({ top: document.documentElement.scrollHeight, behavior: 'smooth' });
  }

  function appendUserMessage(text) {
    const w = $('welcome');
    if (w) w.hidden = true;
    const art = document.createElement('article');
    art.className = 'msg role-user';
    art.innerHTML = `<div class="msg-role">你</div><div class="msg-body">${escHtml(text)}</div>`;
    $('thread').appendChild(art);
    scrollBottom();
  }

  function createAssistantSlot() {
    const art = document.createElement('article');
    art.className = 'msg role-asst';
    art.innerHTML =
      `<div class="msg-role">思考原子</div>` +
      `<div class="msg-think-slot"></div>` +
      `<div class="msg-tools-slot"></div>` +
      `<div class="msg-body"><span class="cursor-blink"></span></div>`;
    $('thread').appendChild(art);
    scrollBottom();
    return art;
  }

  async function sendMessage(text) {
    if (busy || !text.trim()) return;

    // 温和提示中文输入（避免乱码污染会话）
    const hintEl = $('composerHint');
    if (/[\u4e00-\u9fff]/.test(text)) {
      hintEl.textContent = '当前版本为纯英文模型，请用英文提问';
      hintEl.classList.add('is-warn');
      return;
    }
    hintEl.textContent = '当前仅支持英文提问';
    hintEl.classList.remove('is-warn');

    busy = true;
    $('btnSend').disabled = true;
    $('btnSend').textContent = '思考中';

    const curMode = mode;
    appendUserMessage(text);
    const slot = createAssistantSlot();
    const thinkSlot = slot.querySelector('.msg-think-slot');
    const toolsSlot = slot.querySelector('.msg-tools-slot');
    const bodyEl = slot.querySelector('.msg-body');

    let rawStream = '';

    function paintStreaming() {
      const { think, inThink, answer } = splitThink(rawStream);
      if (think || inThink) {
        let det = thinkSlot.querySelector('details.think-box');
        if (!det) {
          det = document.createElement('details');
          det.className = 'think-box';
          det.open = true;
          det.innerHTML = `<summary><i class="think-dot"></i><span class="think-label">思考过程</span></summary><div class="think-content"></div>`;
          thinkSlot.appendChild(det);
        }
        det.classList.toggle('is-streaming', inThink);
        det.querySelector('.think-label').textContent = inThink ? '思考中…' : '思考过程';
        det.querySelector('.think-content').textContent = think;
      }
      bodyEl.innerHTML = renderMarkdown(answer) + '<span class="cursor-blink"></span>';
    }

    try {
      const resp = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sid,
          message: text,
          mode: curMode,
          tools: curMode === 'tool',
          temperature: 0.0,
          max_new: 384,
        }),
      });
      if (!resp.ok || !resp.body) throw new Error('HTTP ' + resp.status);

      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      let streamEnded = false;

      while (!streamEnded) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split('\n\n');
        buf = lines.pop() || '';
        for (const chunk of lines) {
          const line = chunk.trim();
          if (!line.startsWith('data:')) continue;
          let ev;
          try { ev = JSON.parse(line.slice(5).trim()); } catch (e) { continue; }

          if (ev.type === 'token') {
            rawStream += ev.text;
            paintStreaming();
            scrollBottom();
          } else if (ev.type === 'tool') {
            const box = document.createElement('div');
            box.className = 'tool-box';
            const argStr = ev.arguments?.expression || ev.arguments?.code || JSON.stringify(ev.arguments);
            const resStr = ev.result?.result ?? ev.result?.stdout ?? ev.result?.error ?? JSON.stringify(ev.result);
            box.innerHTML = `已调用 <b>${escHtml(ev.name)}</b>：<code>${escHtml(argStr)}</code> → <b>${escHtml(resStr)}</b>`;
            toolsSlot.appendChild(box);
            const { think } = splitThink(rawStream);
            rawStream = think ? `<think>\n${think}\n</think>\n` : '';
            paintStreaming();
            scrollBottom();
          } else if (ev.type === 'done') {
            const { inThink, answer } = splitThink(rawStream);
            const det = thinkSlot.querySelector('details.think-box');
            if (det) {
              det.classList.remove('is-streaming');
              det.querySelector('.think-label').textContent = '思考过程';
            }
            const finalAns = answer || (inThink ? '' : rawStream.replace(/<\/?think>/g, '').trim());
            bodyEl.innerHTML = finalAns ? renderMarkdown(finalAns) : '';
            streamEnded = true;
            try { reader.cancel(); } catch (e) {}
            break;
          } else if (ev.type === 'error') {
            bodyEl.innerHTML = `<p style="color:var(--st-bad)">生成异常：${escHtml(ev.error)}</p>`;
          }
        }
      }
    } catch (err) {
      bodyEl.innerHTML = `<p style="color:var(--st-bad)">连接失败：${escHtml(err.message)}</p>`;
    } finally {
      const cur = bodyEl.querySelector('.cursor-blink');
      if (cur) cur.remove();
      busy = false;
      $('btnSend').disabled = false;
      $('btnSend').textContent = '发送';
      $('promptInput').focus();
    }
  }

  /* 复制代码块 */
  $('thread').addEventListener('click', (e) => {
    const btn = e.target.closest('.copy-btn');
    if (!btn) return;
    const pre = document.getElementById(btn.dataset.copyId);
    if (!pre) return;
    navigator.clipboard?.writeText(pre.textContent).then(() => {
      btn.textContent = '已复制';
      setTimeout(() => { btn.textContent = '复制'; }, 1400);
    });
  });

  /* 新对话 */
  $('btnReset').addEventListener('click', async () => {
    if (busy) return;
    try {
      await fetch('/api/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sid }),
      });
    } catch (e) {}
    sid = 'ta_' + Math.random().toString(36).slice(2, 10);
    document.querySelectorAll('#thread .msg').forEach((n) => n.remove());
    const w = $('welcome');
    if (w) w.hidden = false;
  });

  /* 输入框自动增高 & Enter 发送 */
  const ta = $('promptInput');
  ta.addEventListener('input', () => {
    ta.style.height = 'auto';
    ta.style.height = Math.min(160, ta.scrollHeight) + 'px';
  });
  ta.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      $('composerForm').requestSubmit();
    }
  });
  $('composerForm').addEventListener('submit', (e) => {
    e.preventDefault();
    const val = ta.value.trim();
    if (!val || busy) return;
    if (/[\u4e00-\u9fff]/.test(val)) {
      const hintEl = $('composerHint');
      hintEl.textContent = '当前版本为纯英文模型，请用英文提问';
      hintEl.classList.add('is-warn');
      return;
    }
    ta.value = '';
    ta.style.height = 'auto';
    sendMessage(val);
  });
})();
