/* ==========================================================================
   juzhen-bench — Interactive Runner, Leaderboard, Click-to-Code Tasks & i18n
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

const TASK_GROUPS = [
  {
    key: "core",
    swatch: "swatch-core",
    headClass: "",
    title_en: "Core Ops",
    title_zh: "Core Ops 核心算子",
    wt: "20 pts",
    tasks: [
      {
        id: "gemm_5000",
        name: "GEMM 5000×5000",
        brief: "FP32 5000×5000 matmul (250 GFLOPs)",
        wt: 10,
        lines: "L128-L141",
        code: `A = jz.randn(5000, 5000, device=device)
B = jz.randn(5000, 5000, device=device)

# Timed step
C = A @ B`,
      },
      {
        id: "jvp_fwd",
        name: "JVP Forward",
        brief: "Forward-mode AD · 4-block Transformer (B=16, L=64, d=256)",
        wt: 5,
        lines: "L144-L163",
        code: `net = nn.Sequential(
    nn.Dense(48, 256, activation="relu"),
    nn.PositionEmbedding(64),
    *[nn.Transformer(256, 256, 1024, 64, 16, heads=4, causal=False) for _ in range(4)],
    nn.LayerNorm(),
    nn.Linear(48),
    device=device,
)
x = jz.randn(16 * 64, 48, device=device)
tangent = jz.randn(16 * 64, 48, device=device)

# Timed step: forward-mode Jacobian-vector product
out, jvp = net.jvp(x, tangent)`,
      },
      {
        id: "jvp_bwd",
        name: "VJP Backward",
        brief: "Reverse-mode AD + MSE · 4-block Transformer",
        wt: 5,
        lines: "L164-L172",
        code: `# Same 4-block bidirectional Transformer (B=16, L=64, d=256)
y = net(x)
loss = nn.mse(y, target)
net.backward(loss.grad)`,
      },
    ],
  },
  {
    key: "classic",
    swatch: "swatch-classic",
    headClass: "cat-classic",
    title_en: "Classic Nets",
    title_zh: "Classic Nets 经典网络",
    wt: "20 pts",
    tasks: [
      {
        id: "mlp_train",
        name: "MLP Train",
        brief: "1024→1024→1024→512→10 · B=256 · AdamW",
        wt: 5,
        lines: "L186-L206",
        code: `net = nn.Sequential(
    nn.Dense(1024, 1024, activation="relu"),
    nn.Dense(1024, activation="relu"),
    nn.Dense(512, activation="relu"),
    nn.Linear(10),
    device=device,
)
opt = optim.AdamW(net.parameters(), lr=1e-3)

# Timed step
opt.zero_grad()
loss = nn.softmax_cross_entropy(net(x), y)
net.backward(loss.grad)
opt.step()`,
      },
      {
        id: "mlp_infer",
        name: "MLP Inference",
        brief: "net.predict · 32×32 · B=256",
        wt: 5,
        lines: "L207-L212",
        code: `# Same 3-hidden-layer MLP (B=256, dim=1024)
logits = net.predict(x)`,
      },
      {
        id: "cnn_train",
        name: "CNN Train",
        brief: "Conv2d 1→64→128→128 (3×3) · B=128 · AdamW",
        wt: 5,
        lines: "L222-L249",
        code: `net = nn.Sequential(
    nn.Conv2d(1, 64, 3, image_size=32, batch_size=128, padding=1, stride=1, relu=True),
    nn.Conv2d(64, 128, 3, image_size=32, batch_size=128, padding=1, stride=2, relu=True),
    nn.Conv2d(128, 128, 3, image_size=16, batch_size=128, padding=1, stride=2, relu=True),
    nn.Dense(256, activation="relu"),
    nn.Linear(10),
    device=device,
)
opt = optim.AdamW(net.parameters(), lr=1e-3)

# Timed step
opt.zero_grad()
loss = nn.softmax_cross_entropy(net(x), y)
net.backward(loss.grad)
opt.step()`,
      },
      {
        id: "cnn_infer",
        name: "CNN Inference",
        brief: "net.predict · 1×32×32 · B=128",
        wt: 5,
        lines: "L250-L255",
        code: `# Same 3-layer ConvNet (B=128, 1x32x32)
logits = net.predict(x)`,
      },
    ],
  },
  {
    key: "gen",
    swatch: "swatch-gen",
    headClass: "cat-gen",
    title_en: "Generative",
    title_zh: "Generative 生成式模型",
    wt: "60 pts",
    tasks: [
      {
        id: "cont_diff_train",
        name: "Continuous Diffusion Train",
        brief: "DiT Rectified Flow · 4×4 patches (L=64) · B=16",
        wt: 10,
        lines: "L270-L299",
        code: `net = nn.Sequential(
    nn.Dense(48 + 1, 256, activation="relu"),
    nn.PositionEmbedding(64),
    *[nn.Transformer(256, 256, 1024, 64, 16, heads=4, causal=False) for _ in range(4)],
    nn.LayerNorm(),
    nn.Linear(48),
    device=device,
)

# Timed step: Rectified Flow velocity matching
xt = x0 * (1.0 - t_col) + x1 * t_col
opt.zero_grad()
pred = net(jz.hstack([xt, t_col]))
loss = nn.mse(pred, x1 - x0)
net.backward(loss.grad)
opt.step()`,
      },
      {
        id: "cont_diff_infer",
        name: "Continuous Diffusion Infer",
        brief: "8-step Euler ODE denoising · B=16",
        wt: 10,
        lines: "L300-L308",
        code: `# 8-step Euler integration along learned velocity field
x = x0
dt = 1.0 / 8
for s in range(8):
    v = net.predict(jz.hstack([x, t_grid[s]]))
    x = x + v * dt`,
      },
      {
        id: "disc_diff_train",
        name: "Discrete Diffusion Train",
        brief: "Masked Diffusion (MDLM) · L=128, V=256+MASK · B=16",
        wt: 10,
        lines: "L321-L355",
        code: `net = nn.Sequential(
    nn.Embedding(256 + 1, 256),
    nn.PositionEmbedding(128),
    *[nn.Transformer(256, 256, 1024, 128, 16, heads=4, causal=False) for _ in range(4)],
    nn.LayerNorm(),
    nn.Linear(256),
    device=device,
)

# Timed step: masked cross-entropy on corrupted tokens
opt.zero_grad()
logits = net(corrupted_ids)
loss = nn.masked_softmax_cross_entropy(logits, clean_flat, weights_jz)
net.backward(loss.grad)
opt.step()`,
      },
      {
        id: "disc_diff_infer",
        name: "Discrete Diffusion Infer",
        brief: "8-step parallel confidence unmasking · B=16",
        wt: 10,
        lines: "L358-L371",
        code: `# 8-step parallel confidence-based unmasking
cur = np.full((16, 128), mask_id, dtype=np.int64)
for step in range(8):
    logits = net.predict(cur)
    probs = jz.softmax(logits, axis=1)
    conf = jz.max(probs, axis=1).numpy().reshape(16, 128)
    preds = jz.argmax(logits).reshape(16, 128)
    conf = np.where(cur == mask_id, conf, -1.0)
    pick = np.argpartition(conf, -k, axis=1)[:, -k:]
    cur[rows, pick] = preds[rows, pick]`,
      },
      {
        id: "ar_lm_train",
        name: "Autoregressive CharLM Train",
        brief: "Causal Transformer · L=128, V=256 · B=16",
        wt: 10,
        lines: "L384-L413",
        code: `net = nn.Sequential(
    nn.Embedding(256, 256),
    nn.PositionEmbedding(128),
    *[nn.Transformer(256, 256, 1024, 128, 16, heads=4, causal=True) for _ in range(4)],
    nn.LayerNorm(),
    nn.Linear(256),
    device=device,
)

# Timed step: causal next-token prediction
opt.zero_grad()
logits = net(x_in)
loss = nn.softmax_cross_entropy(logits, y_tgt)
net.backward(loss.grad)
opt.step()`,
      },
      {
        id: "ar_lm_infer",
        name: "Autoregressive CharLM Infer",
        brief: "16-token sequential decode · B=1, window=128",
        wt: 10,
        lines: "L414-L424",
        code: `gen = net.copy(batch_size=1)
window = init_window.copy()

# Timed step: 16-token autoregressive decode
for _ in range(16):
    logits = gen.predict(window)
    next_id = int(jz.argmax(logits[-1])[0])
    window[0, :-1] = window[0, 1:]
    window[0, -1] = next_id`,
      },
    ],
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
    shell: "Google Colab · T4 / L4 / A100 / CPU",
    prompt: "#",
    base: () =>
      `# https://colab.research.google.com/github/anewgithubname/juzhen-bench/blob/main/colab_bench.ipynb`,
    extraArgs: [],
    colab: true,
  },
};

const I18N = {
  en: {
    nav_run: "Run",
    nav_leaderboard: "Leaderboard",
    nav_tasks: "Tasks",
    nav_scoring: "Scoring",
    hero_tldr:
      'Lightweight, cross-platform ML benchmark built on <a href="https://github.com/anewgithubname/Juzhen" target="_blank" rel="noopener">Juzhen</a> — CPU · CUDA · ROCm · Metal.',
    cta_run: "Run",
    cta_colab: "Open in Colab",
    cta_github: "GitHub",
    sec_run: "How to Run",
    sec_run_hint: "Zero install via uvx",
    tab_metal: "Apple Silicon",
    tab_cuda: "NVIDIA",
    tab_cpu: "CPU",
    tab_rocm: "AMD",
    tab_colab: "Colab",
    btn_sample_out: "Output",
    btn_show_cmd: "Command",
    btn_copy: "Copy",
    btn_copied: "Copied ✓",
    colab_desc: "Run in browser on free Colab GPU/CPU.",
    colab_btn: "Launch Colab →",
    uv_summary: "Install uv",
    sec_lb: "Leaderboard",
    sec_lb_hint: "FP32 · Ref CPU = 100 · Higher is faster",
    filter_all: "All (9)",
    filter_gpu: "GPU (5)",
    filter_cpu: "CPU (4)",
    sort_total: "Sort: Total",
    sort_core: "Sort: Core Ops",
    sort_classic: "Sort: Classic Nets",
    sort_gen: "Sort: Generative",
    scale_linear: "Linear",
    scale_log: "Log",
    view_chart: "Chart",
    view_table: "Table",
    lb_card_meta: "Ref CPU = 100",
    legend_core: "Core Ops (20)",
    legend_classic: "Classic Nets (20)",
    legend_gen: "Generative (60)",
    col_hw: "Hardware",
    col_score: "Score",
    col_ratio: "vs CPU",
    lb_footnote: "* M5 Pro CPU normalized over 90/100 active weight (macOS wheel binds Conv2d to Metal).",
    lb_download_png: "PNG",
    lb_submit: "Submit score →",
    btn_submit_score: "+ Submit Score",
    modal_title: "Submit Score",
    modal_label: "Paste your juzhen-bench output (or JSON)",
    modal_note: "Opens a pre-filled GitHub Issue",
    modal_submit: "Submit on GitHub →",
    sec_tasks: "Benchmark Tasks",
    sec_tasks_hint: "Click any task to view Juzhen implementation",
    code_label: "Code",
    sec_scoring: "Scoring",
    sec_scoring_hint: "Linear reference ratio",
    formula_meta_1: "Ref CPU = Intel Xeon @ 2.20GHz (100.0)",
    formula_meta_2: "Median latency · warmup + jz.synchronize()",
    formula_meta_3: "FP32 · seed = 42 · Σ w_i = 100",
    footer_credit: "GPL-3.0 · 「矩」唐·欧阳询 (CC0)",
  },
  zh: {
    nav_run: "跑分方法",
    nav_leaderboard: "天梯榜",
    nav_tasks: "跑分项目",
    nav_scoring: "分数计算",
    hero_tldr:
      '轻量级跨平台机器学习跑分软件，基于 <a href="https://github.com/anewgithubname/Juzhen" target="_blank" rel="noopener">Juzhen</a> —— 支持 CPU · CUDA · ROCm · Metal。',
    cta_run: "一键跑分",
    cta_colab: "Colab 运行",
    cta_github: "GitHub",
    sec_run: "跑分方法",
    sec_run_hint: "通过 uvx 零安装运行",
    tab_metal: "Apple Silicon",
    tab_cuda: "NVIDIA",
    tab_cpu: "CPU",
    tab_rocm: "AMD",
    tab_colab: "Colab",
    btn_sample_out: "输出示例",
    btn_show_cmd: "查看命令",
    btn_copy: "复制",
    btn_copied: "已复制 ✓",
    colab_desc: "浏览器一键在免费 Colab 上运行。",
    colab_btn: "打开 Colab →",
    uv_summary: "安装 uv",
    sec_lb: "天梯榜",
    sec_lb_hint: "FP32 · 基准 CPU = 100 · 分数越高越快",
    filter_all: "全部 (9)",
    filter_gpu: "GPU (5)",
    filter_cpu: "CPU (4)",
    sort_total: "排序：总分",
    sort_core: "排序：Core Ops",
    sort_classic: "排序：Classic Nets",
    sort_gen: "排序：Generative",
    scale_linear: "线性",
    scale_log: "对数",
    view_chart: "柱状图",
    view_table: "表格",
    lb_card_meta: "基准 CPU = 100",
    legend_core: "Core Ops (20)",
    legend_classic: "Classic Nets (20)",
    legend_gen: "Generative (60)",
    col_hw: "硬件",
    col_score: "总分",
    col_ratio: "倍率",
    lb_footnote: "* M5 Pro CPU 按 90/100 有效权重归一化（macOS 版 Conv2d 绑定在 Metal GPU）。",
    lb_download_png: "下载 PNG",
    lb_submit: "提交成绩 →",
    btn_submit_score: "+ 提交成绩",
    modal_title: "提交跑分成绩",
    modal_label: "粘贴你的 juzhen-bench 终端输出（或 JSON）",
    modal_note: "将打开预填好的 GitHub Issue",
    modal_submit: "通过 GitHub 提交 →",
    sec_tasks: "跑分项目",
    sec_tasks_hint: "点击任意项目查看 Juzhen 关键实现",
    code_label: "实现",
    sec_scoring: "分数计算方法",
    sec_scoring_hint: "线性基准倍率",
    formula_meta_1: "基准 CPU = Intel Xeon @ 2.20GHz (100.0)",
    formula_meta_2: "预热 + jz.synchronize() 取中位数耗时",
    formula_meta_3: "FP32 · seed = 42 · Σ w_i = 100",
    footer_credit: "GPL-3.0 · 「矩」唐·欧阳询 (CC0)",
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
  openTaskIds: new Set(),
};

function fmtNum(val) {
  return val.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
}

function escapeHtml(str) {
  return str.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

function highlightPython(code) {
  const lines = code.split("\n");
  return lines
    .map((line) => {
      const cmIdx = line.indexOf("#");
      const main = cmIdx >= 0 ? line.slice(0, cmIdx) : line;
      const comment = cmIdx >= 0 ? line.slice(cmIdx) : "";
      let h = escapeHtml(main);
      h = h.replace(/"([^"]*)"/g, '<span class="tok-str">"$1"</span>');
      h = h.replace(
        /\b(for|in|range|def|return|import|from|as|True|False|None|int)\b/g,
        '<span class="tok-kw">$1</span>'
      );
      h = h.replace(
        /\b(jz|nn|optim|np)\.([A-Za-z_][A-Za-z0-9_]*)/g,
        '$1.<span class="tok-fn">$2</span>'
      );
      h = h.replace(
        /\b(net|opt|gen)\.(jvp|backward|predict|zero_grad|step|parameters|copy)\b/g,
        '$1.<span class="tok-fn">$2</span>'
      );
      if (comment) {
        h += `<span class="tok-cm">${escapeHtml(comment)}</span>`;
      }
      return h;
    })
    .join("\n");
}

/* ---------- Leaderboard ---------- */

function getFilteredSortedDevices() {
  return DEVICES.filter((d) => (state.filter === "all" ? true : d.type === state.filter)).sort(
    (a, b) => b[state.sort] - a[state.sort]
  );
}

function barPercent(val, maxVal) {
  if (val <= 0 || maxVal <= 0) return 0;
  if (state.scale === "log") {
    return Math.max(2, (Math.log10(val + 1) / Math.log10(maxVal + 1)) * 100);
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

  const showWatermark =
    state.filter === "all" && state.sort === "total" && state.scale === "linear" && state.view === "chart";
  watermarkEl.classList.toggle("hidden", !showWatermark);

  let html = "";
  let prevType = null;

  devices.forEach((d, idx) => {
    const rank = idx + 1;
    const rankClass = rank <= 3 ? `rank-${rank}` : "";

    if (state.filter === "all" && state.sort === "total" && prevType === "gpu" && d.type === "cpu") {
      html += `
        <div class="lb-divider" aria-hidden="true">
          <div class="lb-divider-line"></div>
          <span class="lb-divider-label">↑ GPU · ↓ CPU</span>
          <div class="lb-divider-line"></div>
        </div>
      `;
    }
    prevType = d.type;

    const totalPct = barPercent(d[sortKey], maxVal);
    let segHtml = "";
    if (sortKey === "total") {
      const sum = d.core_ops + d.classic_nets + d.generative;
      segHtml = `
        <span class="lb-seg lb-seg-core" style="width:${((d.core_ops / sum) * 100).toFixed(2)}%"></span>
        <span class="lb-seg lb-seg-classic" style="width:${((d.classic_nets / sum) * 100).toFixed(2)}%"></span>
        <span class="lb-seg lb-seg-gen" style="width:${((d.generative / sum) * 100).toFixed(2)}%"></span>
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

  rowsEl.querySelectorAll(".lb-row").forEach((row) => {
    const dev = DEVICES.find((x) => x.id === row.dataset.deviceId);
    if (!dev) return;
    row.addEventListener("mouseenter", (e) => showTooltip(dev, e));
    row.addEventListener("mousemove", moveTooltip);
    row.addEventListener("mouseleave", hideTooltip);
    row.addEventListener("focus", () => {
      const r = row.getBoundingClientRect();
      showTooltip(dev, { clientX: r.left + r.width * 0.55, clientY: r.top });
    });
    row.addEventListener("blur", hideTooltip);
  });

  tbodyEl.innerHTML = devices
    .map((d, idx) => {
      const totalStr = d.star ? `~${Math.round(d.total)}*` : fmtNum(d.total);
      const classicStr = d.star ? `~${Math.round(d.classic_nets)}*` : fmtNum(d.classic_nets);
      return `
        <tr>
          <td class="num"><strong>#${idx + 1}</strong></td>
          <td>
            <div style="font-weight:600">${d.name}</div>
            <span class="lb-badge ${d.badgeClass}" style="margin-top:2px">${d.backendLabel}</span>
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
      <span style="font-weight:700">Total</span>
      <span style="font-weight:700;color:#F8F5EE">${totalStr}</span>
    </div>
  `;
  tooltipEl.classList.add("visible");
  moveTooltip(e);
}

function moveTooltip(e) {
  const pad = 14;
  const w = tooltipEl.offsetWidth || 230;
  const h = tooltipEl.offsetHeight || 145;
  let x = e.clientX + pad;
  let y = e.clientY + pad;
  if (x + w > window.innerWidth - 10) x = e.clientX - w - pad;
  if (y + h > window.innerHeight - 10) y = e.clientY - h - pad;
  tooltipEl.style.left = `${Math.max(10, x)}px`;
  tooltipEl.style.top = `${Math.max(10, y)}px`;
}

function hideTooltip() {
  tooltipEl.classList.remove("visible");
}

/* ---------- Click-to-Inspect Benchmark Tasks ---------- */

function renderTasks() {
  const container = document.getElementById("tasks-container");
  const dict = I18N[state.lang];
  const ghBase = "https://github.com/anewgithubname/juzhen-bench/blob/main/juzhen_bench/tasks.py#";

  container.innerHTML = TASK_GROUPS.map((g) => {
    const title = state.lang === "zh" ? g.title_zh : g.title_en;
    const rowsHtml = g.tasks
      .map((t) => {
        const isOpen = state.openTaskIds.has(t.id);
        return `
          <div class="task-row ${isOpen ? "open" : ""}" data-task-id="${t.id}">
            <button
              type="button"
              class="task-trigger"
              aria-expanded="${isOpen ? "true" : "false"}"
              aria-controls="code-${t.id}"
              id="btn-${t.id}"
            >
              <span class="task-title">${t.name}</span>
              <span class="task-brief">${t.brief}</span>
              <span class="task-wt-pill">wt ${t.wt}</span>
              <span class="task-code-toggle">${dict.code_label} <span class="task-chevron">▾</span></span>
            </button>
            <div class="task-code-panel" id="code-${t.id}">
              <div class="task-code-bar">
                <span>juzhen_bench/tasks.py · ${t.lines}</span>
                <a href="${ghBase}${t.lines}" target="_blank" rel="noopener">GitHub ↗</a>
              </div>
              <pre class="task-code-pre"><code>${highlightPython(t.code)}</code></pre>
            </div>
          </div>
        `;
      })
      .join("");

    return `
      <div class="suite-group">
        <div class="suite-group-head ${g.headClass}">
          <h3 class="suite-group-title">
            <span class="legend-swatch ${g.swatch}"></span>
            <span>${title}</span>
          </h3>
          <span class="suite-group-wt">${g.wt}</span>
        </div>
        <div class="task-accordion">${rowsHtml}</div>
      </div>
    `;
  }).join("");

  container.querySelectorAll(".task-trigger").forEach((btn) => {
    btn.addEventListener("click", () => {
      const row = btn.closest(".task-row");
      const id = row.dataset.taskId;
      if (state.openTaskIds.has(id)) {
        state.openTaskIds.delete(id);
        row.classList.remove("open");
        btn.setAttribute("aria-expanded", "false");
      } else {
        state.openTaskIds.add(id);
        row.classList.add("open");
        btn.setAttribute("aria-expanded", "true");
      }
    });
  });
}

/* ---------- uvx Runner ---------- */

function buildCommand() {
  const p = PLATFORMS[state.platform];
  const refresh = document.getElementById("flag-refresh").checked;
  const verbose = document.getElementById("flag-verbose").checked;
  const quick = document.getElementById("flag-quick").checked;
  const saveJson = document.getElementById("flag-json").checked;

  if (p.colab) return p.base(false);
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
  const dict = I18N[state.lang];

  document.getElementById("terminal-shell-label").textContent = p.shell;
  const codeEl = document.getElementById("terminal-code");
  const sampleEl = document.getElementById("sample-output");
  const colabCallout = document.getElementById("colab-callout");
  const flagsRow = document.getElementById("flag-chips");
  const copyBtn = document.getElementById("copy-cmd-btn");
  const modeBtn = document.getElementById("toggle-sample-btn");

  codeEl.innerHTML = p.colab
    ? escapeHtml(cmd)
    : `<span class="prompt-sym">${p.prompt}</span>${escapeHtml(cmd)}`;

  colabCallout.classList.toggle("active", p.colab && !state.showOutput);
  flagsRow.style.opacity = p.colab ? "0.4" : "1";
  flagsRow.style.pointerEvents = p.colab ? "none" : "auto";
  copyBtn.style.display = state.showOutput ? "none" : "inline-flex";

  codeEl.classList.toggle("hidden", state.showOutput);
  sampleEl.classList.toggle("active", state.showOutput);
  modeBtn.textContent = state.showOutput ? dict.btn_show_cmd : dict.btn_sample_out;
}

/* ---------- Language Switch ---------- */

function applyLanguage(lang) {
  state.lang = lang;
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  const dict = I18N[lang];

  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const k = el.dataset.i18n;
    if (dict[k] !== undefined) el.textContent = dict[k];
  });
  document.querySelectorAll("[data-i18n-html]").forEach((el) => {
    const k = el.dataset.i18nHtml;
    if (dict[k] !== undefined) el.innerHTML = dict[k];
  });
  document.querySelectorAll(".lang-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.lang === lang);
  });

  renderRunner();
  renderTasks();
}

/* ---------- Init ---------- */

function init() {
  document.querySelectorAll(".lang-btn").forEach((b) => {
    b.addEventListener("click", () => applyLanguage(b.dataset.lang));
  });

  document.querySelectorAll("[data-lb-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.filter = btn.dataset.lbFilter;
      document.querySelectorAll("[data-lb-filter]").forEach((b) => b.classList.toggle("active", b === btn));
      renderLeaderboard();
    });
  });

  document.getElementById("lb-sort").addEventListener("change", (e) => {
    state.sort = e.target.value;
    renderLeaderboard();
  });

  document.querySelectorAll("[data-lb-scale]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.scale = btn.dataset.lbScale;
      document.querySelectorAll("[data-lb-scale]").forEach((b) => b.classList.toggle("active", b === btn));
      renderLeaderboard();
    });
  });

  document.querySelectorAll("[data-lb-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.view = btn.dataset.lbView;
      document.querySelectorAll("[data-lb-view]").forEach((b) => b.classList.toggle("active", b === btn));
      document.getElementById("lb-chart-wrap").classList.toggle("hidden", state.view !== "chart");
      document.getElementById("lb-table-wrap").classList.toggle("active", state.view === "table");
      renderLeaderboard();
    });
  });

  document.querySelectorAll(".platform-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      state.platform = tab.dataset.platform;
      state.showOutput = false;
      document.querySelectorAll(".platform-tab").forEach((t) => t.classList.toggle("active", t === tab));
      renderRunner();
    });
  });

  document.querySelectorAll(".flag-chip input").forEach((cb) => {
    cb.addEventListener("change", () => {
      cb.closest(".flag-chip").classList.toggle("checked", cb.checked);
      state.showOutput = false;
      renderRunner();
    });
  });

  document.getElementById("toggle-sample-btn").addEventListener("click", () => {
    state.showOutput = !state.showOutput;
    renderRunner();
  });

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
    }, 1600);
  });

  // Submit Score modal
  const modal = document.getElementById("submit-modal");
  const textarea = document.getElementById("submit-output");
  const detectedBox = document.getElementById("modal-detected");
  const detectedHw = document.getElementById("detected-hw");
  const detectedScore = document.getElementById("detected-score");

  function parseBenchOutput(text) {
    const trimmed = text.trim();
    if (!trimmed) return null;
    // Try JSON first
    if (trimmed.startsWith("{")) {
      try {
        const obj = JSON.parse(trimmed);
        const sys = obj.system || {};
        const devType = (sys.device || "").toUpperCase();
        const hw = devType === "GPU" ? sys.gpu || sys.cpu : sys.cpu || sys.gpu;
        const backend = sys.backend || devType.toLowerCase();
        const total = obj.summary?.total_score;
        if (hw || total) {
          return {
            hw: hw || "Unknown Hardware",
            backend: backend || "",
            total: typeof total === "number" ? fmtNum(total) : "",
          };
        }
      } catch {
        // Fall back to text regex
      }
    }
    let hw = "";
    let backend = "";
    let total = "";
    const headerMatch = trimmed.match(/juzhen-bench\s*\|\s*(GPU|CPU):\s*(.+?)\s*\(([^)]+)\)/i);
    if (headerMatch) {
      hw = headerMatch[2].trim();
      backend = headerMatch[3].trim();
    } else {
      const gpuLine = trimmed.match(/^\s*GPU\s*:\s*(.+)$/m);
      const cpuLine = trimmed.match(/^\s*CPU\s*:\s*(.+)$/m);
      const devLine = trimmed.match(/Device tested\s*:\s*(GPU|CPU)\s*\(backend:\s*([^,)]+)/i);
      if (devLine) {
        backend = devLine[2].trim();
        hw = devLine[1].toUpperCase() === "GPU" ? (gpuLine?.[1] || "").trim() : (cpuLine?.[1] || "").trim();
      }
    }
    const totalMatch = trimmed.match(/(?:Total|FINAL SCORE[^:]*):\s*([0-9,]+(?:\.[0-9]+)?)/i);
    if (totalMatch) total = totalMatch[1];
    if (!hw && !total) return null;
    return { hw, backend, total };
  }

  function updateDetectedPreview() {
    const parsed = parseBenchOutput(textarea.value);
    if (!parsed) {
      detectedBox.classList.remove("visible");
      return;
    }
    detectedHw.textContent = parsed.hw
      ? `${parsed.hw}${parsed.backend ? ` (${parsed.backend})` : ""}`
      : parsed.backend || "juzhen-bench";
    detectedScore.textContent = parsed.total ? `Total: ${parsed.total}` : "";
    detectedBox.classList.add("visible");
  }

  function openSubmitModal() {
    modal.classList.add("open");
    textarea.focus();
  }

  function closeSubmitModal() {
    modal.classList.remove("open");
  }

  document.getElementById("open-submit-btn").addEventListener("click", openSubmitModal);
  document.getElementById("footer-submit-btn").addEventListener("click", openSubmitModal);
  document.getElementById("close-submit-btn").addEventListener("click", closeSubmitModal);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) closeSubmitModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && modal.classList.contains("open")) closeSubmitModal();
  });
  textarea.addEventListener("input", updateDetectedPreview);

  document.getElementById("confirm-submit-btn").addEventListener("click", () => {
    const raw = textarea.value.trim();
    const parsed = parseBenchOutput(raw);
    const title = parsed?.hw
      ? `[Score] ${parsed.hw}${parsed.backend ? ` (${parsed.backend})` : ""}${parsed.total ? ` — ${parsed.total}` : ""}`
      : "[Score] Add my hardware result";
    const body = raw
      ? `### Hardware Score Submission\n\n\`\`\`\n${raw.slice(0, 6000)}\n\`\`\`\n`
      : "Paste your `juzhen-bench` output below:\n\n```\n\n```\n";
    const issueUrl =
      "https://github.com/anewgithubname/juzhen-bench/issues/new?" +
      new URLSearchParams({ title, body }).toString();
    window.open(issueUrl, "_blank", "noopener");
  });

  renderLeaderboard();
  renderRunner();
  renderTasks();
}

document.addEventListener("DOMContentLoaded", init);
