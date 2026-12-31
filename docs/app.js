/* ==========================================================================
   juzhen-bench — Interactive Leaderboard, uvx Command Builder & Bilingual UI
   ========================================================================== */

const DEVICES = [
  {
    id: "rtx4090",
    name: "NVIDIA GeForce RTX 4090",
    backendLabel: "CUDA",
    badgeClass: "badge-cuda",
    type: "gpu",
    core_ops: 1641.3,
    classic_nets: 5525.8,
    generative: 6792.1,
    total: 13959.1,
    star: false,
  },
  {
    id: "l4",
    name: "NVIDIA L4",
    backendLabel: "CUDA",
    badgeClass: "badge-cuda",
    type: "gpu",
    core_ops: 613.0,
    classic_nets: 1954.8,
    generative: 3021.4,
    total: 5589.2,
    star: false,
  },
  {
    id: "rtx4060-laptop",
    name: "NVIDIA GeForce RTX 4060 Laptop",
    backendLabel: "CUDA",
    badgeClass: "badge-cuda",
    type: "gpu",
    core_ops: 393.8,
    classic_nets: 1155.1,
    generative: 2106.9,
    total: 3655.7,
    star: false,
  },
  {
    id: "m5-pro-gpu",
    name: "Apple M5 Pro",
    backendLabel: "Metal GPU",
    badgeClass: "badge-metal",
    type: "gpu",
    core_ops: 396.3,
    classic_nets: 572.5,
    generative: 2072.0,
    total: 3040.8,
    star: false,
  },
  {
    id: "t4",
    name: "NVIDIA Tesla T4",
    backendLabel: "CUDA",
    badgeClass: "badge-cuda",
    type: "gpu",
    core_ops: 318.7,
    classic_nets: 805.9,
    generative: 1524.3,
    total: 2648.9,
    star: false,
  },
  {
    id: "m5-pro-cpu",
    name: "Apple M5 Pro",
    backendLabel: "CPU · Accelerate",
    badgeClass: "badge-cpu",
    type: "cpu",
    core_ops: 89.2,
    classic_nets: 145.0,
    generative: 400.2,
    total: 634.4,
    star: true,
  },
  {
    id: "zen4-laptop",
    name: "AMD Zen 4 Laptop",
    backendLabel: "CPU · Windows",
    badgeClass: "badge-cpu",
    type: "cpu",
    core_ops: 28.1,
    classic_nets: 28.5,
    generative: 106.1,
    total: 162.7,
    star: false,
  },
  {
    id: "xeon-ref",
    name: "Intel Xeon @ 2.20GHz",
    backendLabel: "CPU · Colab Ref",
    badgeClass: "badge-cpu",
    type: "cpu",
    core_ops: 20.0,
    classic_nets: 20.0,
    generative: 60.0,
    total: 100.0,
    star: false,
  },
  {
    id: "xeon-2vcpu",
    name: "Intel Xeon 2-vCPU @ 2.00GHz",
    backendLabel: "CPU · Colab",
    badgeClass: "badge-cpu",
    type: "cpu",
    core_ops: 8.3,
    classic_nets: 12.4,
    generative: 46.2,
    total: 66.9,
    star: false,
  },
];

const PLATFORMS = {
  metal: {
    shell: "zsh · macOS (arm64)",
    prompt: "$",
    base: (refresh) => `uvx${refresh ? " --refresh" : ""} --from "juzhen-bench[cpu]" juzhen-bench`,
    extraArgs: [],
    colab: false,
  },
  cuda: {
    shell: "bash / powershell · Linux & Windows (CUDA 12)",
    prompt: "$",
    base: (refresh) => `uvx${refresh ? " --refresh" : ""} --from "juzhen-bench[cu12]" juzhen-bench`,
    extraArgs: [],
    colab: false,
  },
  cpu: {
    shell: "bash / powershell · Linux, Windows & macOS CPU",
    prompt: "$",
    base: (refresh) => `uvx${refresh ? " --refresh" : ""} --from "juzhen-bench[cpu]" juzhen-bench`,
    extraArgs: ["--device cpu"],
    colab: false,
  },
  rocm: {
    shell: "powershell · Windows x64 (ROCm 7.2.1)",
    prompt: "PS>",
    base: (refresh) =>
      `uvx${refresh ? " --refresh" : ""} --from "juzhen-bench[rocm7]" \`\n` +
      `  --with "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl" \`\n` +
      `  --with "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl" \`\n` +
      `  juzhen-bench`,
    extraArgs: [],
    colab: false,
  },
  colab: {
    shell: "Google Colab · Free T4 / L4 / A100 / CPU",
    prompt: "#",
    base: () => `# Zero local setup — run directly in your browser on Google Colab:\n# https://colab.research.google.com/github/anewgithubname/juzhen-bench/blob/main/colab_bench.ipynb`,
    extraArgs: [],
    colab: true,
  },
};

const I18N = {
  en: {
    nav_leaderboard: "Leaderboard",
    nav_run: "Run",
    nav_suite: "Benchmark Suite",
    nav_method: "Methodology",
    hero_eyebrow: "Cross-Platform ML Benchmark · FP32",
    hero_title: "One codebase.<br>Every accelerator.",
    hero_lead:
      '<strong>juzhen-bench</strong> is a lightweight, standalone machine learning benchmark suite built on <a href="https://github.com/anewgithubname/Juzhen" target="_blank" rel="noopener">Juzhen</a>. It runs the exact same 13 FP32 training and inference workloads across CPUs, NVIDIA CUDA, AMD ROCm, and Apple Metal, anchored to a 100-point reference CPU.',
    cta_run: "Run with uvx",
    cta_colab: "Open in Colab",
    cta_github: "GitHub Repo",
    ledger_tasks: "ML Workloads",
    ledger_backends: "Hardware Backends",
    ledger_ref: "Reference CPU Anchor",
    ledger_top: "RTX 4090 vs Ref CPU",
    emblem_credit_en: "Ouyang Xun (Tang) · CC0",
    lb_kicker: "01 · Performance Rankings",
    lb_title: "Cross-Platform Leaderboard",
    lb_subtitle:
      "Measured FP32 scores across desktop GPUs, laptop GPUs, Apple Silicon, and CPUs. Higher is faster.",
    filter_all: "All (9)",
    filter_gpu: "GPU (5)",
    filter_cpu: "CPU (4)",
    sort_total: "Sort: Total Score",
    sort_core: "Sort: Core Ops (20)",
    sort_classic: "Sort: Classic Nets (20)",
    sort_gen: "Sort: Generative (60)",
    scale_linear: "Linear",
    scale_log: "Log",
    view_chart: "Chart",
    view_table: "Table",
    lb_card_meta: "Reference CPU = 100 · Stacked by category weight",
    legend_core: "Core Ops (20)",
    legend_classic: "Classic Nets (20)",
    legend_gen: "Generative (60)",
    col_hw: "Hardware",
    col_score: "Score",
    col_ratio: "vs CPU",
    lb_footnote:
      "* Apple M5 Pro CPU is normalized over 90/100 active weight (macOS wheel binds Conv2d to Metal GPU). Powered by Juzhen FP32.",
    lb_download_png: "Download PNG Chart",
    lb_submit: "Submit Your Score →",
    run_kicker: "02 · Zero-Install Execution",
    run_title: "Run on your machine in one command",
    run_subtitle:
      "Powered by uvx — executes juzhen-bench in a clean, disposable sandbox without touching your global Python environment.",
    tab_metal: "Apple Silicon",
    tab_cuda: "NVIDIA GPU",
    tab_cpu: "CPU",
    tab_rocm: "AMD GPU",
    tab_colab: "Google Colab",
    btn_sample_out: "Sample Output",
    btn_show_cmd: "Show Command",
    btn_copy: "Copy",
    btn_copied: "Copied ✓",
    colab_desc: "No local GPU or Python needed — launch the interactive Colab notebook with one click.",
    colab_btn: "Launch Colab Notebook →",
    flags_label: "Optional flags:",
    uv_summary: "Don't have uv installed yet? Install in 5 seconds",
    suite_kicker: "03 · Workload Architecture",
    suite_title: "13 Benchmarks, 100 Total Weight",
    suite_subtitle:
      "Every device executes identical FP32 math — from dense GEMM and forward-mode JVP to ConvNets, Rectified Flow Diffusion, Discrete Diffusion, and Autoregressive Transformers.",
    suite_all: "All 13 Tasks",
    group_core_title: "Core Ops",
    group_core_meta: "20 pts · Linear Algebra & Automatic Differentiation",
    group_classic_title: "Classic Nets",
    group_classic_meta: "20 pts · 32×32 Synthetic Data · MLP & CNN",
    group_gen_title: "Generative",
    group_gen_meta: "60 pts · 3×32×32 Data · 4-Block Transformer (d=256, 4 heads)",
    method_kicker: "04 · Rigorous Measurement",
    method_title: "Testing Pipeline & Scoring",
    method_subtitle:
      "Designed to eliminate warm-up noise, async GPU timing illusions, and cross-task memory contamination.",
    m1_title: "Deterministic Setup",
    m1_desc:
      "Initializes Juzhen and NumPy with fixed seed (--seed 42) and synthesizes identical FP32 tensors and token sequences on the target device.",
    m2_title: "Synchronized Median",
    m2_desc:
      "Runs kernel warmup first, then adaptive timed iterations calling jz.synchronize() on every GPU step. Records median ms/step to filter jitter.",
    m3_title: "Memory Isolation",
    m3_desc:
      "Frees tensors and optimizers and invokes jz.empty_cache() between task groups so prior allocations never skew subsequent benchmarks.",
    m4_title: "Linear Reference Ratio",
    m4_desc:
      "Anchored to Google Colab Intel Xeon @ 2.20GHz = 100.0 with no artificial score ceiling. Unavailable ops skip cleanly with active-weight normalization.",
    formula_note:
      "Each task i with weight w_i and reference latency T_ref scores linearly with speedup. A machine 30× faster than the baseline CPU scores 3,000.0 (30.0×).",
    footer_credit:
      "Built on Juzhen · GPL-3.0 Open Source · Calligraphy 「矩」 from Tang master Ouyang Xun's Running-Script Thousand Character Classic (Liaoning Provincial Museum, CC0).",
  },
  zh: {
    nav_leaderboard: "天梯榜",
    nav_run: "一键运行",
    nav_suite: "测试项目",
    nav_method: "评分方法",
    hero_eyebrow: "跨平台机器学习基准测试 · FP32",
    hero_title: "一套代码。<br>横跨全平台算力。",
    hero_lead:
      '<strong>juzhen-bench</strong> 是基于轻量级独立框架 <a href="https://github.com/anewgithubname/Juzhen" target="_blank" rel="noopener">Juzhen</a> 构建的跨平台 ML 跑分套件。它用完全相同的 13 项 FP32 训练与推理任务评测 CPU、NVIDIA CUDA、AMD ROCm 与 Apple Metal，以基准 CPU = 100 分输出可横比总分。',
    cta_run: "一行命令开跑",
    cta_colab: "Colab 一键运行",
    cta_github: "GitHub 仓库",
    ledger_tasks: "项 ML 负载",
    ledger_backends: "大计算后端",
    ledger_ref: "基准 CPU 锚点",
    ledger_top: "RTX 4090 相对倍率",
    emblem_credit_en: "唐·欧阳询《行书千字文》· CC0",
    lb_kicker: "01 · 硬件性能天梯",
    lb_title: "跨平台性能天梯榜",
    lb_subtitle: "涵盖桌面显卡、笔记本显卡、Apple Silicon 与多平台 CPU 的实测 FP32 分数，越高越快。",
    filter_all: "全部 (9)",
    filter_gpu: "仅 GPU (5)",
    filter_cpu: "仅 CPU (4)",
    sort_total: "排序：总分",
    sort_core: "排序：Core Ops (20)",
    sort_classic: "排序：Classic Nets (20)",
    sort_gen: "排序：Generative (60)",
    scale_linear: "线性",
    scale_log: "对数",
    view_chart: "柱状图",
    view_table: "数据表",
    lb_card_meta: "基准 CPU = 100 · 按三大类别权重堆叠",
    legend_core: "Core Ops 核心算子 (20)",
    legend_classic: "Classic Nets 经典网络 (20)",
    legend_gen: "Generative 生成式模型 (60)",
    col_hw: "硬件与后端",
    col_score: "总分",
    col_ratio: "倍率",
    lb_footnote:
      "* Apple M5 Pro CPU 按 90/100 有效权重归一化（macOS 安装包将 Conv2d 绑定在 Metal GPU 上）。基于 Juzhen FP32 实测。",
    lb_download_png: "下载高清 PNG 天梯图",
    lb_submit: "提交你的硬件成绩 →",
    run_kicker: "02 · 零安装沙箱运行",
    run_title: "复制一行命令，立刻测试你的设备",
    run_subtitle: "基于 uvx 在隔离临时环境中自动拉取依赖并运行，不污染本机 Python 环境。",
    tab_metal: "Apple Silicon",
    tab_cuda: "NVIDIA 显卡",
    tab_cpu: "纯 CPU",
    tab_rocm: "AMD 显卡",
    tab_colab: "Google Colab",
    btn_sample_out: "查看输出示例",
    btn_show_cmd: "返回命令",
    btn_copy: "复制命令",
    btn_copied: "已复制 ✓",
    colab_desc: "无需本地显卡或配置环境，点击即可在浏览器中用 Google Colab 免费跑分。",
    colab_btn: "打开 Colab 笔记本 →",
    flags_label: "常用参数：",
    uv_summary: "还没有安装 uv？一行命令 5 秒装好",
    suite_kicker: "03 · 测试负载构成",
    suite_title: "13 项基准任务，满分基准 100 权重",
    suite_subtitle:
      "所有设备运行完全一致的 FP32 数学计算——涵盖稠密矩阵乘、前向 JVP、传统 MLP/CNN，以及连续扩散、离散扩散与自回归 Transformer。",
    suite_all: "全部 13 项",
    group_core_title: "Core Ops 核心算子",
    group_core_meta: "20 权重 · 稠密线性代数与前/反向自动微分",
    group_classic_title: "Classic Nets 经典网络",
    group_classic_meta: "20 权重 · 32×32 合成数据 · MLP 与 CNN 训练/推理",
    group_gen_title: "Generative 生成式模型",
    group_gen_meta: "60 权重 · 3×32×32 数据 · 4 层 Transformer (d=256, 4 heads)",
    method_kicker: "04 · 评测规范与公式",
    method_title: "测试流程与线性打分机制",
    method_subtitle: "严格消除冷启动抖动、异步 GPU 计时失真与跨任务显存干扰。",
    m1_title: "确定性输入初始化",
    m1_desc: "固定随机种子（--seed 42），在目标设备上生成完全一致的 FP32 合成张量与词元序列。",
    m2_title: "预热与同步中位数计时",
    m2_desc: "每项先执行预热迭代，再自适应运行多轮并每步调用 jz.synchronize()，取中位数耗时过滤系统抖动。",
    m3_title: "任务间显存隔离清理",
    m3_desc: "每组任务结束后释放张量与优化器并执行 jz.empty_cache()，防止前序负载影响后续表现。",
    m4_title: "基准倍率线性计分",
    m4_desc: "以 Colab Intel Xeon @ 2.20GHz 为 100.0 基准且不设上限；若个别算子跳过，则按有效权重自动归一化。",
    formula_note:
      "每项任务按基准耗时与实测耗时之比线性计分：比基准 CPU 快 30 倍即得 3,000.0 分（30.0×），直观反映真实端到端加速比。",
    footer_credit:
      "基于 Juzhen 构建 · GPL-3.0 开源 · 书法「矩」字取自唐·欧阳询《行书千字文》（辽宁省博物馆藏，CC0 公有领域）。",
  },
};

const state = {
  lang: "en",
  filter: "all",
  sort: "total",
  scale: "linear",
  view: "chart",
  platform: "metal",
  showOutput: false,
  suiteFilter: "all",
};

function fmtNum(val) {
  return val.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
}

function getFilteredSortedDevices() {
  let list = DEVICES.filter((d) => (state.filter === "all" ? true : d.type === state.filter));
  list = [...list].sort((a, b) => b[state.sort] - a[state.sort]);
  return list;
}

function barPercent(val, maxVal) {
  if (val <= 0 || maxVal <= 0) return 0;
  if (state.scale === "log") {
    const logMax = Math.log10(maxVal + 1);
    const logVal = Math.log10(val + 1);
    return Math.max(2, (logVal / logMax) * 100);
  }
  return Math.max(0.7, (val / maxVal) * 100);
}

function renderLeaderboard() {
  const rowsEl = document.getElementById("lb-rows");
  const tbodyEl = document.getElementById("lb-table-body");
  const watermarkEl = document.getElementById("lb-watermark");
  const devices = getFilteredSortedDevices();

  const sortKey = state.sort;
  const maxVal = Math.max(...devices.map((d) => d[sortKey]), 100);

  // Show calligraphy watermark cleanly when bottom-right open negative space exists
  const showWatermark =
    state.filter === "all" && state.sort === "total" && state.scale === "linear" && state.view === "chart";
  watermarkEl.classList.toggle("hidden", !showWatermark);

  let html = "";
  let prevType = null;

  devices.forEach((d, idx) => {
    const rank = idx + 1;
    const rankClass = rank <= 3 ? `rank-${rank}` : "";

    // Insert clean GPU / CPU hairline divider when showing all devices sorted by total
    if (state.filter === "all" && state.sort === "total" && prevType === "gpu" && d.type === "cpu") {
      html += `
        <div class="lb-divider" aria-hidden="true">
          <div class="lb-divider-line"></div>
          <span class="lb-divider-label">↑ GPU &nbsp;·&nbsp; ↓ CPU</span>
          <div class="lb-divider-line"></div>
        </div>
      `;
    }
    prevType = d.type;

    const totalPct = barPercent(d[sortKey], maxVal);
    let segHtml = "";
    if (sortKey === "total") {
      const sum = d.core_ops + d.classic_nets + d.generative;
      const pCore = (d.core_ops / sum) * 100;
      const pClassic = (d.classic_nets / sum) * 100;
      const pGen = (d.generative / sum) * 100;
      segHtml = `
        <span class="lb-seg lb-seg-core" style="width:${pCore.toFixed(2)}%"></span>
        <span class="lb-seg lb-seg-classic" style="width:${pClassic.toFixed(2)}%"></span>
        <span class="lb-seg lb-seg-gen" style="width:${pGen.toFixed(2)}%"></span>
      `;
    } else if (sortKey === "core_ops") {
      segHtml = `<span class="lb-seg lb-seg-core" style="width:100%"></span>`;
    } else if (sortKey === "classic_nets") {
      segHtml = `<span class="lb-seg lb-seg-classic" style="width:100%"></span>`;
    } else {
      segHtml = `<span class="lb-seg lb-seg-gen" style="width:100%"></span>`;
    }

    const displayScore =
      d.star && sortKey === "total" ? `~${Math.round(d.total)}*` : fmtNum(d[sortKey]);
    const refBase = sortKey === "total" ? 100 : sortKey === "generative" ? 60 : 20;
    const ratio = (d[sortKey] / refBase).toFixed(1) + "×";

    html += `
      <div class="lb-row" data-device-id="${d.id}" tabindex="0">
        <div class="lb-rank ${rankClass}">#${rank}</div>
        <div class="lb-hw">
          <span class="lb-hw-name" title="${d.name}">${d.name}</span>
          <span class="lb-badge ${d.badgeClass}">${d.backendLabel}</span>
        </div>
        <div class="lb-bar-cell">
          <div class="lb-bar-track">
            <div class="lb-bar-stack" style="width:${totalPct.toFixed(2)}%">${segHtml}</div>
          </div>
        </div>
        <div class="lb-score">${displayScore}</div>
        <div class="lb-ratio">${ratio}</div>
      </div>
    `;
  });

  rowsEl.innerHTML = html;

  // Bind tooltip listeners on rendered rows
  rowsEl.querySelectorAll(".lb-row").forEach((row) => {
    const dev = DEVICES.find((x) => x.id === row.dataset.deviceId);
    if (!dev) return;
    row.addEventListener("mouseenter", (e) => showTooltip(dev, e));
    row.addEventListener("mousemove", (e) => moveTooltip(e));
    row.addEventListener("mouseleave", hideTooltip);
    row.addEventListener("focus", (e) => {
      const rect = row.getBoundingClientRect();
      showTooltip(dev, { clientX: rect.left + rect.width * 0.55, clientY: rect.top });
    });
    row.addEventListener("blur", hideTooltip);
  });

  // Render table view
  tbodyEl.innerHTML = devices
    .map((d, idx) => {
      const rank = idx + 1;
      const totalStr = d.star ? `~${Math.round(d.total)}*` : fmtNum(d.total);
      const classicStr = d.star ? `~${Math.round(d.classic_nets)}*` : fmtNum(d.classic_nets);
      return `
        <tr>
          <td class="num"><strong>#${rank}</strong></td>
          <td>
            <div style="font-weight:600">${d.name}</div>
            <span class="lb-badge ${d.badgeClass}" style="margin-top:3px">${d.backendLabel}</span>
          </td>
          <td class="num">${fmtNum(d.core_ops)}</td>
          <td class="num">${classicStr}</td>
          <td class="num">${fmtNum(d.generative)}</td>
          <td class="num"><strong>${totalStr}</strong></td>
          <td class="num">${(d.total / 100).toFixed(1)}×</td>
        </tr>
      `;
    })
    .join("");
}

/* ---------- Hover Tooltip ---------- */

const tooltipEl = document.getElementById("lb-tooltip");

function showTooltip(d, e) {
  const classicStr = d.star ? `~${Math.round(d.classic_nets)}*` : fmtNum(d.classic_nets);
  const totalStr = d.star ? `~${Math.round(d.total)}*` : fmtNum(d.total);
  tooltipEl.innerHTML = `
    <div class="tt-title">${d.name}</div>
    <div class="tt-backend">${d.backendLabel} · ${(d.total / 100).toFixed(1)}× vs Ref CPU</div>
    <div class="tt-grid">
      <span class="tt-row-label"><span class="tt-dot core"></span>Core Ops (20)</span>
      <span>${fmtNum(d.core_ops)}</span>
      <span class="tt-row-label"><span class="tt-dot classic"></span>Classic Nets (20)</span>
      <span>${classicStr}</span>
      <span class="tt-row-label"><span class="tt-dot gen"></span>Generative (60)</span>
      <span>${fmtNum(d.generative)}</span>
      <div class="tt-divider"></div>
      <span style="font-weight:700">Total Score</span>
      <span style="font-weight:700;color:#F8F5EE">${totalStr}</span>
    </div>
  `;
  tooltipEl.classList.add("visible");
  moveTooltip(e);
}

function moveTooltip(e) {
  const pad = 16;
  const w = tooltipEl.offsetWidth || 240;
  const h = tooltipEl.offsetHeight || 150;
  let x = e.clientX + pad;
  let y = e.clientY + pad;
  if (x + w > window.innerWidth - 12) x = e.clientX - w - pad;
  if (y + h > window.innerHeight - 12) y = e.clientY - h - pad;
  tooltipEl.style.left = `${Math.max(10, x)}px`;
  tooltipEl.style.top = `${Math.max(10, y)}px`;
}

function hideTooltip() {
  tooltipEl.classList.remove("visible");
}

/* ---------- Interactive uvx Command Builder ---------- */

function buildCommand() {
  const p = PLATFORMS[state.platform];
  const refresh = document.getElementById("flag-refresh").checked;
  const verbose = document.getElementById("flag-verbose").checked;
  const quick = document.getElementById("flag-quick").checked;
  const saveJson = document.getElementById("flag-json").checked;

  if (p.colab) {
    return p.base(false);
  }

  const args = [...p.extraArgs];
  if (verbose) args.push("--verbose");
  if (quick) args.push("--quick");
  if (saveJson) args.push("--json result.json");

  const base = p.base(refresh);
  return args.length ? `${base} ${args.join(" ")}` : base;
}

function renderRunner() {
  const p = PLATFORMS[state.platform];
  const cmd = buildCommand();

  document.getElementById("terminal-shell-label").textContent = p.shell;
  const codeEl = document.getElementById("terminal-code");
  const sampleEl = document.getElementById("sample-output");
  const colabCallout = document.getElementById("colab-callout");
  const flagsRow = document.getElementById("runner-flags-row");
  const copyBtn = document.getElementById("copy-cmd-btn");
  const modeBtn = document.getElementById("toggle-sample-btn");

  codeEl.innerHTML = p.colab
    ? escapeHtml(cmd)
    : `<span class="prompt-sym">${p.prompt}</span>${escapeHtml(cmd)}`;

  colabCallout.classList.toggle("active", p.colab && !state.showOutput);
  flagsRow.style.opacity = p.colab ? "0.45" : "1";
  flagsRow.style.pointerEvents = p.colab ? "none" : "auto";
  copyBtn.style.display = state.showOutput ? "none" : "inline-flex";

  codeEl.classList.toggle("hidden", state.showOutput);
  sampleEl.classList.toggle("active", state.showOutput);

  const dict = I18N[state.lang];
  modeBtn.textContent = state.showOutput ? dict.btn_show_cmd : dict.btn_sample_out;
}

function escapeHtml(str) {
  return str
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

/* ---------- Suite Category Filter ---------- */

function renderSuiteFilter() {
  document.querySelectorAll(".suite-group").forEach((g) => {
    const cat = g.dataset.category;
    const hide = state.suiteFilter !== "all" && state.suiteFilter !== cat;
    g.classList.toggle("hidden", hide);
  });
}

/* ---------- Bilingual Translation ---------- */

function applyLanguage(lang) {
  state.lang = lang;
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  const dict = I18N[lang];

  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n;
    if (dict[key] !== undefined) {
      el.textContent = dict[key];
    }
  });

  document.querySelectorAll("[data-i18n-html]").forEach((el) => {
    const key = el.dataset.i18nHtml;
    if (dict[key] !== undefined) {
      el.innerHTML = dict[key];
    }
  });

  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.lang === lang);
  });

  renderRunner();
}

/* ---------- Event Wiring ---------- */

function init() {
  // Language toggle
  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyLanguage(btn.dataset.lang));
  });

  // Leaderboard filter buttons
  document.querySelectorAll("[data-lb-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.filter = btn.dataset.lbFilter;
      document.querySelectorAll("[data-lb-filter]").forEach((b) => b.classList.toggle("active", b === btn));
      renderLeaderboard();
    });
  });

  // Leaderboard sort select
  document.getElementById("lb-sort").addEventListener("change", (e) => {
    state.sort = e.target.value;
    renderLeaderboard();
  });

  // Leaderboard scale buttons
  document.querySelectorAll("[data-lb-scale]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.scale = btn.dataset.lbScale;
      document.querySelectorAll("[data-lb-scale]").forEach((b) => b.classList.toggle("active", b === btn));
      renderLeaderboard();
    });
  });

  // Leaderboard view toggle (Chart / Table)
  document.querySelectorAll("[data-lb-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.view = btn.dataset.lbView;
      document.querySelectorAll("[data-lb-view]").forEach((b) => b.classList.toggle("active", b === btn));
      document.getElementById("lb-chart-wrap").classList.toggle("hidden", state.view !== "chart");
      document.getElementById("lb-table-wrap").classList.toggle("active", state.view === "table");
      renderLeaderboard();
    });
  });

  // Platform tabs
  document.querySelectorAll(".platform-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      state.platform = tab.dataset.platform;
      state.showOutput = false;
      document.querySelectorAll(".platform-tab").forEach((t) => t.classList.toggle("active", t === tab));
      renderRunner();
    });
  });

  // Flag checkboxes
  document.querySelectorAll(".flag-chip input").forEach((cb) => {
    cb.addEventListener("change", () => {
      cb.closest(".flag-chip").classList.toggle("checked", cb.checked);
      state.showOutput = false;
      renderRunner();
    });
  });

  // Sample output toggle
  document.getElementById("toggle-sample-btn").addEventListener("click", () => {
    state.showOutput = !state.showOutput;
    renderRunner();
  });

  // Copy command button
  const copyBtn = document.getElementById("copy-cmd-btn");
  copyBtn.addEventListener("click", async () => {
    const cmd = buildCommand();
    try {
      await navigator.clipboard.writeText(cmd);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = cmd;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    copyBtn.classList.add("copied");
    copyBtn.textContent = I18N[state.lang].btn_copied;
    setTimeout(() => {
      copyBtn.classList.remove("copied");
      copyBtn.textContent = I18N[state.lang].btn_copy;
    }, 1800);
  });

  // Suite filter tabs
  document.querySelectorAll(".suite-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      state.suiteFilter = tab.dataset.suite;
      document.querySelectorAll(".suite-tab").forEach((t) => t.classList.toggle("active", t === tab));
      renderSuiteFilter();
    });
  });

  renderLeaderboard();
  renderRunner();
  renderSuiteFilter();
}

document.addEventListener("DOMContentLoaded", init);
