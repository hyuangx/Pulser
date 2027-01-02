import { PulserBPETokenizer } from './tokenizer_bpe.js';
import { PulserV61WebGPUEngine } from './pulser_v61_engine.js';

// Default remote weight mirror (override via ?weights=... or input box; auto-detects ./weights/ locally!)
const DEFAULT_REMOTE_URL = 'https://huggingface.co/hyuangx/Pulser-V6.1mom-WebGPU/resolve/main';

const $ = (id) => document.getElementById(id);
const engine = new PulserV61WebGPUEngine();
let tokenizer = null;
let loadedSource = null; // { baseUrl, localFiles }
let isGenerating = false;
let stopFlag = false;

// Theme init
const savedTheme = localStorage.getItem('pulser-webgpu-theme') ||
  (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
document.documentElement.dataset.theme = savedTheme;
$('btnTheme').addEventListener('click', () => {
  const nxt = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = nxt;
  localStorage.setItem('pulser-webgpu-theme', nxt);
});

// Bilingual CN / EN UI switcher
const I18N = {
  zh: {
    btnLang: 'EN',
    explainer: '架构原理解析',
    arch: '数学与架构',
    archHref: 'https://github.com/hyuangx/Pulser/blob/main/ARCHITECTURE_zh.md',
    weightLbl: '权重目录 URL（支持 Hugging Face CORS 或本地静态服务）',
    loadBtn: '加载模型 (~329 MiB)',
    localDir: '选择本地目录',
    verifyBtn: '数值自检',
    presets: '一键实测：',
    chips: [
      ['🧠 MoM 抗干扰记忆', '阅读下面信息并记住：项目代号是天枢-749，负责人是林致远。另外北京是中国的首都，地球绕着太阳公转。请问上面提到的项目代号和负责人分别是什么？'],
      ['🐍 Python 二分查找', 'Write a Python function binary_search(arr, target) that returns the index or -1.'],
      ['🏥 中文医学问答', '高血压患者平时在饮食和生活方式上需要注意哪些关键点？请列出3点。'],
      ['🧮 中文分步数学', '小明买了3个苹果每个12元，2个梨每个25元，一共多少钱？请分步计算。'],
    ],
    welcomeMeta: 'Pulser V6.1mom · 纯前端 WebGPU 引擎',
    welcomeHtml: '欢迎体验 <b>Pulser V6.1mom（523.5M）</b>——完全抛弃 Transformer Self-Attention 与 KV Cache 的双语脉冲大模型。<br>点击上方 <b>加载模型</b> 或选择本地导出的 <code>webgpu_bundle</code> 目录（需含 <code>manifest.json</code>、<code>shard_*.bin</code> 与 <code>tokenizer.json</code>），即可在你的显卡上原生流式对话，并实时观察 18 层硬 <code>0/1</code> ALIF 脉冲发放率与 9-Bank × 32-Slot 稀疏记忆槽位路由！',
    placeholder: '输入中文、英文或 Python 问题…（Enter 发送，Shift+Enter 换行）',
    send: '发送',
    stop: '停止生成',
    reset: '清空记忆 M←0',
    hLive: '实时推理指标',
    kTps: '解码速度',
    kToks: '累计 Token',
    kSr: '平均脉冲发放',
    kMem: 'O(1) 记忆显存',
    kvEst: '同深度 18L 常规 KV Cache 估算：',
    momConst: 'Pulser MoM v2：<b>恒定 188.74 MB</b>',
    hAlif: '18 层硬 0/1 ALIF 脉冲皮层发放率',
    subAlif: '40 柱 × 32 神经元/层',
    noteAlif: '每步 ~89% 神经元严格输出 0，仅 ~11% 脉冲激活。',
    hMom: '9-Bank × 32-Slot 键寻址冻结 MoM v2',
    subMom: '每步仅动 2 槽 · 30 槽零衰减冻结',
    lgShared: '常驻共享槽 0',
    lgWrite: '本步写入槽',
    lgRead: '本步读取槽',
    lgFrozen: '冻结保护槽',
    hSpecs: '架构与量化规格',
    specs: [
      '<b>参数量</b>：523.5M（18L, d=1280, SwiGLU=4096）',
      '<b>量化方案</b>：Hybrid Q4_0 骨干 + Q8_0 65K 词表 + FP32 脉冲/路由',
      '<b>浏览器显存</b>：~329 MiB 权重 + 188.74 MB 恒定状态（&lt; 600 MB）',
      '<b>训练语料</b>：9.75B 100% Apache-2.0/MIT 清洗双语 + 203K SFT',
      '<b>开源协议</b>：Apache License 2.0（零 Self-Attention）',
    ],
  },
  en: {
    btnLang: '中文',
    explainer: 'Explainer',
    arch: 'Architecture & Math',
    archHref: 'https://github.com/hyuangx/Pulser/blob/main/ARCHITECTURE.md',
    weightLbl: 'Weight Directory URL (Hugging Face CORS or Local Static Server)',
    loadBtn: 'Load Model (~329 MiB)',
    localDir: 'Open Local Folder',
    verifyBtn: 'Self-Test',
    presets: 'Quick Demos:',
    chips: [
      ['🧠 MoM Recall', 'Read and remember: the project code is TIANSHU-749 and the lead is Dr. Lin. Also, Paris is the capital of France and Earth orbits the Sun. What are the project code and lead?'],
      ['🐍 Python Binary Search', 'Write a Python function binary_search(arr, target) that returns the index or -1.'],
      ['🧬 Science QA', 'Explain briefly in 3 bullet points why the sky appears blue.'],
      ['🧮 Step-by-Step Math', 'Alice buys 3 notebooks at $12 each and 2 pens at $25 each. What is the total cost? Show your steps.'],
    ],
    welcomeMeta: 'Pulser V6.1mom · Pure Browser WebGPU Engine',
    welcomeHtml: 'Welcome to <b>Pulser V6.1mom (523.5M)</b> — a bilingual zero-attention, zero-KV-cache spiking LLM.<br>Click <b>Load Model</b> above or choose a local <code>webgpu_bundle</code> folder (containing <code>manifest.json</code>, <code>shard_*.bin</code>, and <code>tokenizer.json</code>) to run natively on your GPU and watch live 18-layer hard <code>0/1</code> ALIF cortical spikes and 9×32 frozen MoM slot routing!',
    placeholder: 'Ask in English, Chinese, or Python… (Enter to send, Shift+Enter for newline)',
    send: 'Send',
    stop: 'Stop',
    reset: 'Reset M←0',
    hLive: 'Live Inference Telemetry',
    kTps: 'Decode Speed',
    kToks: 'Total Tokens',
    kSr: 'Mean ALIF Firing',
    kMem: 'O(1) State VRAM',
    kvEst: 'Est. 18L Transformer KV Cache: ',
    momConst: 'Pulser MoM v2: <b>Constant 188.74 MB</b>',
    hAlif: '18-Layer Hard 0/1 ALIF Cortical Firing Rate',
    subAlif: '40 cols × 32 neurons/layer',
    noteAlif: '~89% of neurons output exact binary 0 at every step.',
    hMom: '9-Bank × 32-Slot Key-Addressed Frozen MoM v2',
    subMom: '2 active slots/tok · 30 slots frozen (decay=1.0)',
    lgShared: 'Shared Slot 0',
    lgWrite: 'Write Slot',
    lgRead: 'Read Slot',
    lgFrozen: 'Frozen Slots',
    hSpecs: 'Architecture & Quantization Specs',
    specs: [
      '<b>Parameters</b>: 523.5M (18L, d=1280, SwiGLU=4096)',
      '<b>Quantization</b>: Hybrid Q4_0 backbone + Q8_0 65K Emb/LM + FP32 bio/routers',
      '<b>GPU Footprint</b>: ~329 MiB weights + 188.74 MB O(1) state (&lt; 600 MB)',
      '<b>Training Data</b>: 9.75B 100% Apache-2.0/MIT bilingual + 203K SFT',
      '<b>License</b>: Apache License 2.0 (Zero Self-Attention)',
    ],
  },
};

let uiLang = localStorage.getItem('pulser-lang') || (navigator.language.toLowerCase().startsWith('zh') ? 'zh' : 'en');
function applyLang() {
  const t = I18N[uiLang];
  document.documentElement.lang = uiLang === 'zh' ? 'zh-CN' : 'en';
  $('btnLang').textContent = t.btnLang;
  $('lnkExplainer').textContent = t.explainer;
  $('lnkArch').textContent = t.arch;
  $('lnkArch').href = t.archHref;
  $('lblWeightUrl').textContent = t.weightLbl;
  $('btnLoadUrl').textContent = t.loadBtn;
  $('lblLocalDir').textContent = t.localDir;
  $('btnVerifyRef').textContent = t.verifyBtn;
  $('lblPresets').textContent = t.presets;
  t.chips.forEach(([label, pr], i) => {
    const el = $(`chip${i}`);
    if (el) { el.textContent = label; el.dataset.prompt = pr; }
  });
  $('welcomeMeta').textContent = t.welcomeMeta;
  $('welcomeBody').innerHTML = t.welcomeHtml;
  $('promptInput').placeholder = t.placeholder;
  $('btnSend').textContent = t.send;
  $('btnStop').textContent = t.stop;
  $('btnReset').textContent = t.reset;
  $('hLiveMetrics').textContent = t.hLive;
  $('kTps').textContent = t.kTps;
  $('kToks').textContent = t.kToks;
  $('kSr').textContent = t.kSr;
  $('kMem').textContent = t.kMem;
  $('lblKvEst').textContent = t.kvEst;
  $('lblMomConst').innerHTML = t.momConst;
  $('hAlif').textContent = t.hAlif;
  $('subAlif').textContent = t.subAlif;
  $('noteAlif').textContent = t.noteAlif;
  $('hMom').textContent = t.hMom;
  $('subMom').textContent = t.subMom;
  $('lgShared').textContent = t.lgShared;
  $('lgWrite').textContent = t.lgWrite;
  $('lgRead').textContent = t.lgRead;
  $('lgFrozen').textContent = t.lgFrozen;
  $('hSpecs').textContent = t.hSpecs;
  $('specList').innerHTML = t.specs.map((s) => `<li>${s}</li>`).join('');
}
$('btnLang').addEventListener('click', () => {
  uiLang = uiLang === 'zh' ? 'en' : 'zh';
  localStorage.setItem('pulser-lang', uiLang);
  applyLang();
});
applyLang();

// Build 18 ALIF bar columns & 9x32 MoM slot grid
const alifBarFills = [];
for (let l = 0; l < 18; l++) {
  const col = document.createElement('div');
  col.className = 'alif-bar-col';
  const fill = document.createElement('div');
  fill.className = 'alif-bar-fill';
  fill.style.height = '4%';
  const lbl = document.createElement('span');
  lbl.className = 'alif-bar-lbl';
  lbl.textContent = l % 2 === 0 ? `L${l}` : '';
  col.append(fill, lbl);
  $('alifBars').appendChild(col);
  alifBarFills.push(fill);
}

const momCells = [];
for (let b = 0; b < 9; b++) {
  const row = document.createElement('div');
  row.className = 'mom-row';
  const lbl = document.createElement('span');
  lbl.className = 'mom-row-lbl';
  lbl.textContent = `B${b}`;
  row.appendChild(lbl);
  const cells = [];
  for (let s = 0; s < 32; s++) {
    const c = document.createElement('div');
    c.className = s === 0 ? 'mom-cell shared' : 'mom-cell';
    c.title = s === 0 ? `Bank ${b} · Shared Slot 0` : `Bank ${b} · Episodic Slot ${s}`;
    row.appendChild(c);
    cells.push(c);
  }
  $('momGrid').appendChild(row);
  momCells.push(cells);
}

function setStatus(state, text) {
  $('statusPill').dataset.state = state;
  $('statusText').textContent = text;
}

function appendMessage(role, meta, text = '') {
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  const m = document.createElement('div');
  m.className = 'msg-meta';
  m.textContent = meta;
  const b = document.createElement('div');
  b.className = 'msg-body';
  b.textContent = text;
  div.append(m, b);
  $('messages').appendChild(div);
  $('messages').scrollTop = $('messages').scrollHeight;
  return { div, metaEl: m, bodyEl: b };
}

function updateTelemetry(tel, tps = null) {
  if (!tel) return;
  if (tps !== null) $('kpiTps').textContent = `${tps.toFixed(1)} tok/s`;
  $('kpiToks').textContent = String(tel.tokensProcessed);
  $('kpiSr').textContent = `${tel.meanSrPct.toFixed(1)}%`;
  // Comparable 18L GQA/MHA Transformer FP16 KV Cache (2 * 18 * 1280 * 2 bytes = 92 KB/tok)
  const kvMb = (tel.tokensProcessed * 2 * 18 * 1280 * 2) / (1024 * 1024);
  $('kvEst').textContent = `${kvMb.toFixed(1)} MB`;

  for (let l = 0; l < 18; l++) {
    const pct = Math.min(100, Math.max(4, tel.layerSr[l] * 320));
    alifBarFills[l].style.height = `${pct}%`;
    alifBarFills[l].title = `Layer ${l}: ${(tel.layerSr[l] * 100).toFixed(1)}% firing`;
  }
  for (let b = 0; b < 9; b++) {
    const { write, read } = tel.bankSlots[b];
    const wIdx = write + 1; // 1..31 (0 is always-on shared)
    const rIdx = read + 1;
    for (let s = 1; s < 32; s++) {
      let cls = 'mom-cell';
      if (s === wIdx && s === rIdx) cls = 'mom-cell both';
      else if (s === wIdx) cls = 'mom-cell write';
      else if (s === rIdx) cls = 'mom-cell read';
      momCells[b][s].className = cls;
    }
  }
}

async function loadTokenizer({ baseUrl, localFiles }) {
  if (localFiles) {
    const f = localFiles.get('tokenizer.json');
    if (f) return new PulserBPETokenizer(JSON.parse(await f.text()));
  }
  // Try weight URL first, then fallback to repo relative ../tokenizer_65k/tokenizer.json
  const candidates = [];
  if (baseUrl) candidates.push(`${baseUrl.replace(/\/$/, '')}/tokenizer.json`);
  candidates.push('./weights/tokenizer.json', '../../tokenizer_65k/tokenizer.json');
  for (const url of candidates) {
    try {
      const r = await fetch(url);
      if (r.ok) return new PulserBPETokenizer(await r.json());
    } catch (_) {}
  }
  throw new Error('未找到 tokenizer.json，请确保权重目录中包含 tokenizer.json');
}

async function doLoad({ baseUrl = null, localFiles = null }) {
  try {
    setStatus('loading', '初始化 WebGPU…');
    $('btnLoadUrl').disabled = true;
    $('progressWrap').hidden = false;
    $('progressFill').style.width = '2%';
    $('progressText').textContent = '请求 WebGPU 适配器…';

    if (!engine.device) {
      const info = await engine.initGPU();
      $('adapterLabel').textContent = info;
    }

    $('progressText').textContent = '加载 65,536 双语 BPE 词表…';
    tokenizer = await loadTokenizer({ baseUrl, localFiles });

    await engine.loadWeights({
      baseUrl,
      localFiles,
      onProgress: ({ loaded, total, text }) => {
        const pct = total > 0 ? Math.min(100, (loaded / total) * 100) : 0;
        $('progressFill').style.width = `${pct.toFixed(1)}%`;
        $('progressText').textContent = text;
      },
    });
    engine.resetState();
    loadedSource = { baseUrl, localFiles };

    setStatus('ready', '就绪 (WebGPU)');
    $('promptInput').disabled = false;
    $('btnSend').disabled = false;
    $('btnReset').disabled = false;
    $('btnVerifyRef').disabled = false;
    $('progressWrap').hidden = true;
    appendMessage('system', '系统就绪', `Pulser V6.1mom 已装载至本地 GPU（${engine.adapterInfo}），188.74 MB O(1) MoM v2 记忆池已归零待命！`);
  } catch (err) {
    setStatus('error', '加载失败');
    $('btnLoadUrl').disabled = false;
    $('progressText').textContent = `错误：${err.message}`;
    appendMessage('system', '加载错误', String(err.message || err));
  }
}

// Auto-detect local ./weights/manifest.json for instant zero-config local testing!
(async () => {
  const params = new URLSearchParams(location.search);
  const custom = params.get('weights');
  if (custom) {
    $('weightUrl').value = custom;
    return;
  }
  try {
    const r = await fetch('./weights/manifest.json', { method: 'HEAD' });
    if (r.ok) {
      $('weightUrl').value = new URL('./weights', location.href).href;
      $('gpuNote').textContent = '已自动检测到本地 ./weights/ 分片目录！点击「加载模型」即可 0 秒拉取本地实测。';
      return;
    }
  } catch (_) {}
  $('weightUrl').value = DEFAULT_REMOTE_URL;
})();

$('btnLoadUrl').addEventListener('click', () => {
  const u = $('weightUrl').value.trim();
  if (!u) return;
  doLoad({ baseUrl: u });
});

$('localDirInput').addEventListener('change', (e) => {
  const files = e.target.files;
  if (!files || !files.length) return;
  const map = new Map();
  for (const f of files) map.set(f.name, f);
  doLoad({ localFiles: map });
});

$('tempSlider').addEventListener('input', () => {
  $('tempVal').textContent = Number($('tempSlider').value).toFixed(2);
});

$('btnReset').addEventListener('click', () => {
  if (isGenerating) return;
  engine.resetState();
  $('kpiToks').textContent = '0';
  $('kvEst').textContent = '0.0 MB';
  appendMessage('system', '记忆已清空', '恒定 188.74 MB MoM v2 记忆矩阵与 18 层 ALIF 膜电位已归零。');
});

$('btnStop').addEventListener('click', () => { stopFlag = true; });

document.querySelectorAll('.chip').forEach((btn) => {
  btn.addEventListener('click', () => {
    $('promptInput').value = btn.dataset.prompt;
    if (!$('btnSend').disabled && !isGenerating) {
      $('chatForm').requestSubmit();
    }
  });
});

// Exact Golden-Reference Self-Test right inside WebGPU!
$('btnVerifyRef').addEventListener('click', async () => {
  if (isGenerating || !loadedSource) return;
  try {
    let refText = null;
    if (loadedSource.localFiles && loadedSource.localFiles.has('golden_ref.json')) {
      refText = await loadedSource.localFiles.get('golden_ref.json').text();
    } else if (loadedSource.baseUrl) {
      const r = await fetch(`${loadedSource.baseUrl.replace(/\/$/, '')}/golden_ref.json`);
      if (r.ok) refText = await r.text();
    }
    if (!refText) {
      appendMessage('system', '数值自检', '当前权重目录未附带 golden_ref.json，跳过对照。');
      return;
    }
    const ref = JSON.parse(refText);
    const jsIds = tokenizer.encode(ref.prompt);
    const tokMatch = jsIds.length === ref.token_ids.length && jsIds.every((v, i) => v === ref.token_ids[i]);

    setStatus('running', '运行数值自检…');
    engine.resetState();
    const { logits, telemetry } = await engine.prefill(jsIds, { needFullLogits: true });
    updateTelemetry(telemetry);

    // Check top-10 match & max abs diff on golden top-10 logits
    const top10 = [];
    for (let i = 0; i < ref.q4q8_top10_ids.length; i++) {
      const id = ref.q4q8_top10_ids[i];
      top10.push({ id, refV: ref.q4q8_top10_vals[i], gpuV: logits[id], diff: Math.abs(logits[id] - ref.q4q8_top10_vals[i]) });
    }
    const maxDiff = Math.max(...top10.map((x) => x.diff));
    let gpuArgmax = 0;
    for (let i = 1; i < logits.length; i++) if (logits[i] > logits[gpuArgmax]) gpuArgmax = i;
    const top1Ok = gpuArgmax === ref.q4q8_top10_ids[0];
    engine.resetState();
    setStatus('ready', '就绪 (WebGPU)');

    appendMessage(
      'system',
      'WebGPU vs PyTorch 逐位数值自检报告',
      `分词器 100% 严格对齐: ${tokMatch ? 'PASS' : 'DIFF'} (${jsIds.length} tokens)\n` +
      `WebGPU Top-1 ID: ${gpuArgmax} vs PyTorch Q4/Q8 Top-1 ID: ${ref.q4q8_top10_ids[0]} -> ${top1Ok ? 'EXACT MATCH!' : 'MISMATCH'}\n` +
      `Top-10 Logit 最大绝对误差: ${maxDiff.toExponential(2)} (FP32 vs Q4/Q8 参考余弦 = ${ref.fp32_vs_q4q8_cos})`
    );
  } catch (err) {
    setStatus('ready', '就绪 (WebGPU)');
    appendMessage('system', '自检失败', String(err.message || err));
  }
});

$('promptInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    if (!isGenerating && !$('btnSend').disabled) $('chatForm').requestSubmit();
  }
});

$('chatForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  if (isGenerating || !tokenizer) return;
  const userText = $('promptInput').value.trim();
  if (!userText) return;
  $('promptInput').value = '';

  isGenerating = true;
  stopFlag = false;
  $('btnSend').disabled = true;
  $('btnReset').disabled = true;
  $('btnStop').hidden = false;
  setStatus('running', '脉冲推理中…');

  appendMessage('user', 'User', userText);
  const reply = appendMessage('assistant', 'Pulser V6.1mom · 生成中…', '');

  try {
    const prompt = `<|im_start|>user\n${userText}<|im_end|>\n<|im_start|>assistant\n`;
    const promptIds = tokenizer.encode(prompt);
    const temperature = Number($('tempSlider').value);
    const maxNew = Math.max(16, Math.min(1024, Number($('maxTokInput').value) || 256));

    const tPrefill0 = performance.now();
    const excludePenaltyIds = [tokenizer.imEndId, tokenizer.eosId].filter((x) => typeof x === 'number');
    let res = await engine.prefill(promptIds, {
      needFullLogits: temperature > 0,
      temperature,
      topP: 0.9,
      excludePenaltyIds,
    });
    const prefillMs = performance.now() - tPrefill0;
    updateTelemetry(res.telemetry);

    const streamDec = tokenizer.createStreamDecoder();
    const recentIds = [];
    let genCount = 0;
    let turnClosed = false;
    const tGen0 = performance.now();

    while (genCount < maxNew && !stopFlag) {
      const tok = res.nextToken;
      if (tok === tokenizer.imEndId || tok === tokenizer.eosId) {
        // Close assistant turn inside O(1) MoM state for clean multi-turn continuity!
        const closeIds = [tokenizer.imEndId, ...tokenizer.encode('\n')];
        await engine.prefill(closeIds, { needFullLogits: false });
        turnClosed = true;
        break;
      }
      genCount++;
      recentIds.push(tok);
      if (recentIds.length > 96) recentIds.shift();

      const piece = streamDec.push(tok);
      if (piece) {
        reply.bodyEl.textContent += piece;
        $('messages').scrollTop = $('messages').scrollHeight;
      }
      const tps = genCount / Math.max(0.001, (performance.now() - tGen0) / 1000);
      updateTelemetry(res.telemetry, tps);

      res = await engine.stepDecode(tok, {
        temperature,
        topP: 0.9,
        repeatPenalty: temperature > 0 ? 1.12 : 1.08,
        recentIds,
        excludePenaltyIds,
      });
    }

    if (!turnClosed) {
      // Ensure truncated or user-stopped replies still close <|im_end|>\n cleanly in O(1) MoM state!
      const closeIds = [tokenizer.imEndId, ...tokenizer.encode('\n')];
      await engine.prefill(closeIds, { needFullLogits: false });
    }

    const tail = streamDec.flush();
    if (tail) reply.bodyEl.textContent += tail;
    const totalSec = Math.max(0.001, (performance.now() - tGen0) / 1000);
    const finalTps = genCount / totalSec;
    reply.metaEl.textContent = `Pulser V6.1mom · ${genCount} tok · ${finalTps.toFixed(1)} tok/s · prefill ${prefillMs.toFixed(0)} ms · 188.74 MB O(1)`;
  } catch (err) {
    reply.bodyEl.textContent += `\n[推理异常: ${err.message || err}]`;
  } finally {
    isGenerating = false;
    stopFlag = false;
    $('btnSend').disabled = false;
    $('btnReset').disabled = false;
    $('btnStop').hidden = true;
    setStatus('ready', '就绪 (WebGPU)');
  }
});
