# Snap2Notes 第三轮迭代计划（Iteration 3）

> 状态：执行中（分支 `iteration-3`）。开放问题已全部确认（12/6）。各里程碑的交付说明见第 8 节。
> 依据：期末报告（两轮迭代）、仓库最新提交 `c56d89a`、本地最近一次 web 运行（3 张图：Lecture 26 手写笔记、Circulation/flux 手写笔记、Slice Rank 白板），以及三张对比截图。

---

## 0. 一句话目标

在保持"全本地、全自动"的前提下，把输出从"文字和公式大致正确"提升到"**忠实还原笔记**"：颜色、高亮、框、下划线、箭头、加粗都保留；图形变成真正的矢量图（规整的方框、平滑曲线）；排版对齐合理；新增 Word 导出；整体更快更准。

---

## 1. 现状诊断（从代码和这次运行结果中找到的根因）

我把最近一次运行的 `content.json` 和代码逐项对照，问题基本都能定位到具体原因：

### 1.1 颜色丢失
| 现象 | 根因 |
|---|---|
| 白板图所有红色内容（标题、Q、Def、Diagonal Lemma、右栏红字）全部变黑 | `ink_color.InkRegion` 按**每个识别区域**估计纸色（85 分位）并要求区域内 ≥82% 的墨迹落在同一色相窗内；白板一栏里红黑混写，且光照不均、反光、红马克笔饱和度低，于是 `color()` 返回 `None`。另外按词上色依赖"VLM 文本 ↔ OCR 词"的字符串匹配，白板上 OCR 词和 VLM 文本差别大，匹配不上 |
| Lecture 26 中绿色 "Virtual address" 变黑 | 同上，加上这段被拆成 "Virtual"/"address"/"VA" 三个独立段落，单个词太短（<6 字符）不做模糊匹配 |
| 标题 "# Lecture 26" 的青色高亮丢失 | `InkRegion.highlight()` **只识别黄色**（H 20–39），青色/粉色/绿色荧光笔全部漏掉 |
| Circulation 图里的手写蓝/红字其实已保留 | 说明蓝红在纸上、单色成段时可用，问题集中在"混色区域"和"白板" |

### 1.2 加粗、框、下划线、箭头丢失
- `markdown_items()` 里有一行 `re.sub(r'\*\*([^*]+)\*\*', r'\1', line)`，**主动删掉了 VLM 输出的加粗**。
- IR 里没有"框（boxed）""下划线""删除线"字段，红框公式 `∫_C F·n ds`、`∮ M dy − N ds`、白板上的 `x+y+z=0_n` 框、`no distinct` 下划线都无处安放。
- 箭头只有 `annotation_arrows.py` 一种：**文字左侧紧邻、同色、水平**的箭头。"this means ↙ 指向公式"的斜箭头、"↓"竖箭头、"VA → 2^10/2^6" 的长曲线箭头都不在识别范围内。

### 1.3 图形是截图
- `recognition_regions()` 把 `figure` 区域直接 `crop.save()` 成 PNG 插入。没有任何矢量化步骤。
- Lecture 26 的 `[VF# | Page]`、`[7 | 6]`、`[8 | 9]` 其实是"位域方框"，Circulation 是三维坐标轴 + 闭合曲线 + 彩色向量。

### 1.4 排版问题（白板图第二大部分右移）
已定位到两个 bug 叠加：
1. `join_source_rows()` 在两个**不同区域**的行基线接近时会合并它们。左栏最后一行 "then sr(T)=|A|." 和右栏首行被合并成一个 bbox 横跨两栏（`[52,227,1194,886]`）的段落。
2. 这个横跨全宽的 bbox 让 `layout_bands()` 找不到栏间空白，双栏被当成单栏；随后 `column_tex()` 按**整页左边界**算缩进，右栏内容得到约 0.45 的缩进，于是整体右移。

此外：
- Lecture 26 中 "How wide…⇒4" 和 "How many…⇒2^7" 两行被合并成一段；"How many entries in the page table?" 被错误居中；`2^8` 识别成 `2`。
- 页边批注（绿色 "Virtual address"）被当成正文拆散。
- 白板上分隔各小节的手绘横线没有体现。

### 1.5 准确率
白板图上的典型错字：`O(2.7551^n)` → `O(27751^n)`，`x^α y^β z^γ` → `x^n y^n z^n`，`|α|` → `|a|`，以及 Lecture 26 的 `2^8` → `2`。共同特征：**小数点、希腊字母、上标**，都是 GLM 草稿和 Qwen 复读都容易错、且目前没有"分歧检测"去触发重读的地方。

### 1.6 速度（3 张图约 3.5 分钟）
从 `pipeline.log` 看：
- **OCR 阶段 ≈ 69 s**（26 s + 21 s + 22 s），因为 PP-OCRv5 *server* 检测+识别对每张图跑了**两遍**（增强图 + 彩色图，`merge_paddle_views`），再加 PP-DocLayoutV3。
- 之后 `os.execv` 开新进程，重新加载：PP-DocLayout_plus-L（第二个版面模型）→ GLM-OCR → Qwen3-VL，**每个任务都冷启动加载 4 套模型**。
- GLM 推理合计约 25 s，Qwen 复读约 60 s；Qwen 对**每个**区域和**每个** focus crop（每页最多 12 个）都重读一遍，不管 GLM 是否已经可靠。白板两栏各一个大区域（7.5 s / 14 s）是最慢的单项。
- 最后 XeLaTeX 编译。
- 所有阶段串行，没有分阶段计时写进结果。

---

## 2. 新的核心设计：Note IR v3（统一中间表示）

所有改动的基础是把 `content.json` 升级成能表达"样式 + 注释 + 矢量图"的 IR，然后 **PDF/LaTeX、Word、Markdown 三个导出器都从同一份 IR 生成**，保证三种格式一致。

```jsonc
{
  "schema": "note-ir-3",
  "pages": [{
    "source_size": [w, h],
    "palette": {"ink": ["000000", "C0392B", "2E6FD0", "2E8B57"], "paper": "FBF8EF"},
    "sections": [                       // 新增：按版面分节（白板的两大部分、横线分隔）
      {"id": "s1", "column": 0, "items": [...]}
    ],
    "items": [
      {"kind": "paragraph", "segments": [
        {"text": "Def (Slice Rank)", "style": {"color": "C0392B", "bold": false, "underline": true}},
        {"latex": "T: X^3 \\to \\mathbb{F}_3", "style": {"color": "000000"}}
      ], "layout": {...}},
      {"kind": "math", "latex": "...", "style": {"box": {"color": "C0392B"}}},
      {"kind": "annotation_arrow", "from": "item:12", "to": "item:9", "color": "2E6FD0", "shape": "curve"},
      {"kind": "diagram", "diagram_type": "bitfield|axes_plot|shapes", "scene": {...}, "fallback_png": "figures/p001_002.png"},
      {"kind": "rule"}                  // 白板上的分隔横线
    ]
  }]
}
```

- `style` 统一包含：`color`、`highlight`（任意颜色）、`bold`、`underline`、`strike`、`box`（边框颜色）。
- 保留旧字段的读取兼容（`ink_color`、`ink_runs`、`highlight`），旧缓存可以 `--render-only` 直接重渲染。
- `diagram.scene` 是与导出格式无关的矢量场景（节点、矩形、线段、样条、箭头、文字标签），由各导出器分别翻译成 TikZ / SVG / Word 表格。

---

## 3. 工作分解

### WP1　Word（.docx）导出
**方案：用 python-docx 从 IR 直接生成，公式通过 pandoc 批量转成可编辑的 OMML。**

不用"pandoc 直接把 .tex/.md 转 docx"，因为那样颜色、高亮、框、缩进、双栏都会丢。

1. 新建 `pipeline/export/docx_content.py`：
   - 段落/标题 → Word 段落，标题用 Heading 样式；
   - `style.color` → `w:color`；`highlight` → `w:shd`（底纹，支持任意颜色，不受 Word 16 种高亮色限制）；`bold/underline/strike` → 对应 run 属性；
   - `box` → 段落边框（`w:pBdr`，颜色同原框），行内框用单格表格；
   - 缩进 → 段落左缩进；双栏 → 按 WP5 的策略，默认"分节纵向堆叠"，可选 Word 分栏；
   - `rule` → 段落下边框横线；
   - 图形：位域方框 → **真正的 Word 表格**（可编辑）；坐标图 → 由同一 scene 渲染的高分辨率 PNG（同时打包 SVG）。
2. 公式：把一页所有 LaTeX 公式写进一个临时 Markdown，用 **一次** pandoc 调用转 docx，从生成的 `document.xml` 依序取出每个 `m:oMath`/`m:oMathPara` 插回 python-docx 文档；并给 OMML 的 `m:r` 补上颜色，让彩色公式在 Word 里也是彩色。pandoc 不可用时降级为 `latex2mathml` + MathML→OMML。
3. 箭头：Word 中先降级为行内箭头符号（`→ ↓ ↙`）+ 同色；**不做**浮动绘图对象（见第 6 节开放问题 2）。
4. 接入：`compile_content()` 末尾生成 `notes.docx`；`web/app.py` 的 `export/{kind}` 增加 `docx`；`web/static` 增加 "Word" 按钮；`bootstrap.py`/`requirements.txt` 加 `python-docx`，`doctor.py` 检查 pandoc。
5. 测试：`tests/test_docx_content.py` 检查 OMML 数量与公式数一致、颜色/底纹/边框属性存在、表格数量、图片数量；Word 和 LibreOffice 各打开一次人工核对。

**验收**：三张样例图都能导出 .docx；所有公式在 Word 中可编辑；颜色、高亮、框与 PDF 一致。

### WP2　速度
目标：**同样 3 张图，冷启动 ≤ 90 s，模型已常驻时 ≤ 45 s**（先测再定，见 2.1）。

1. **分阶段计时**：在 `document.json` 写入 `timings`（加载、OCR、版面、GLM、Qwen、focus、编译），web 端显示。先拿到基线，再逐项优化，每项优化都记录前后对比（报告需要）。
2. **OCR 只跑一遍**：彩色图 + 增强图两遍改为一遍（或只对低置信度行在第二视图上重识别）；评估 PP-OCRv5 *mobile* det/rec 替换 server 版——现在 OCR 只用来定位和辅助，不再决定最终文字，mobile 版精度足够。预计 OCR 阶段从约 69 s 降到 15–25 s。
3. **版面模型只留一个**：PP-DocLayoutV3 + PP-DocLayout_plus-L 两遍改为默认只跑 V3，plus-L 只在 V3 没有找到 figure/formula 时补跑。
4. **常驻模型服务**：web 端启动一个长期存活的 worker 进程（MLX GLM + Qwen + Paddle），任务通过队列发给它，避免每个任务重新加载 4 套模型；CLI 保留现有一次性模式。
5. **选择性复读（最大收益）**：Qwen 不再无条件复读所有区域。只在以下情况复读：GLM 输出触发 `math_risk`、含希腊字母/小数/上标、与 OCR 文本分歧大、区域是白板/彩色混写、或 GLM 输出不能解析。focus crop 同样只在分歧处生成。预计 Qwen 调用减少 50–70%。
6. **大区域切分**：白板一栏一个大区域（14 s）改为按行带切成若干中等块并行排队，降低单次生成长度，也能提升准确率。
7. **按 crop 大小设置 `max_tokens`**，避免小 crop 用 3072 上限；
8. **流水线重叠**：页 N 的 VLM 推理与页 N+1 的 OCR 并行（Paddle 在 CPU、MLX 在 GPU，互不抢资源）。
9. XeLaTeX：只在需要时编译一次；Word/Markdown 生成不依赖编译完成。

### WP3　准确率
1. **评测集先行**：给这 3 张图 + 已有两个 examples 写参考答案（文字、公式、每个词的颜色、样式、图形类型、版面分节），放到 `pipeline/evaluation/iter3/`。指标：CER/WER、公式规范化后完全匹配率、颜色准确率、样式召回（框/高亮/下划线/箭头）、版面错误数、单页耗时。另外准备 3–5 张**未参与调参**的新照片作为独立测试集（报告第 5.3 节需要这个）。
2. **GLM↔Qwen 分歧检测**：按 token 对齐两份结果，分歧集中在数字/小数点/希腊字母/上下标时，自动生成高倍 focus crop 再读一次，三方投票（GLM、Qwen、focus）。直接对应 `2.7551`、`α/β/γ`、`2^8` 这类错误。
3. **提示词改进**：要求"一行源文本对应一行输出"、保留 `**加粗**`、明确提示"可能出现希腊字母和小数"、禁止补全。
4. **白板预处理**：光照拉平（大核形态学背景估计后相除）、去反光，再送 VLM；白板照片目前没有透视校正成功的情况下，先做白板四边形检测（已有逻辑）+ 失败时用内容外接框裁剪。
5. 评估 Qwen3-VL-8B 4bit 作为复读模型（已确认）：先只在评测集上与 4B 对比 CER、公式匹配率、颜色/样式准确率和耗时，比较期间不改默认模型；以准确率为准（耗时久一点可以接受），8B 更好就改用 8B。

### WP4　忠实转录：颜色、高亮、框、下划线、加粗、箭头
总体思路：**像素检测负责"有没有、在哪、什么颜色"，VLM 负责"是什么内容"**，两边对齐后写入 IR。不单纯依赖 VLM 描述样式（4B 模型容易编造）。

1. **整页墨迹颜色图（替代按区域估计）** `recognition/ink_palette.py`
   - 先做整页背景拉平（白板尤其需要），再在 Lab 色彩空间对墨迹像素做聚类，得到这一页的调色板（黑、红、蓝、绿……）；每个像素得到一个颜色标签。
   - 每个 OCR 词/行按像素多数投票得到颜色；VLM 文本按"行带 + 字符位置比例"映射回 OCR 行，不再要求字符串近似匹配。
   - 输出颜色"吸附"到调色板中心色，避免同一支笔出现十几个略不同的色号。
2. **任意颜色的高亮**：检测"文字下方大面积、低墨迹密度、与纸色不同"的色块（形态学开运算去掉笔画），支持青/黄/粉/绿。标题 "Lecture 26" 的青色高亮会被识别。
3. **框**：在颜色分离后的墨迹图上找闭合轮廓，`approxPolyDP` 近似为四边形，且内部包含文字/公式 → `style.box = {color}`。输出：LaTeX `\fcolorbox`/`tcolorbox`，Word 段落边框，Markdown 用 HTML `<span style="border">`。
4. **下划线**：词基线下方、长度与词相近的水平笔画 → `underline`。（白板 "no distinct"、"cap set"、各小节下的横线。）
5. **加粗**：保留 VLM 的 `**…**`；同时用笔画宽度（距离变换）对比本页中位数，明显更粗的行标记为 bold，两者一致才采用。
6. **箭头（通用化）** `recognition/annotation_arrows.py` 重写：
   - 去掉已识别文字/公式/框后剩余的笔画连通域 → 骨架化 → 找到两端点，在端点处检测"V"形箭头头部；
   - 箭头尾/头分别吸附到最近的内容项（段落、公式、框），生成 `annotation_arrow{from,to,color,shape}`；
   - 渲染：PDF 用 TikZ `tikzmark`/`remember picture` 在两个内容之间画同色曲线箭头（"this means ↙ 公式"、"VA ⟶ 2^10/2^6"）；简单的紧邻箭头仍内联成 `→ ↓`；Word/Markdown 降级为内联符号。
7. **页边批注**：位于正文左右空白处、颜色不同的小字（绿色 "Virtual address"）合并为一个批注块，渲染为同色的侧注（LaTeX `\marginpar` 或与对应行并排的小号文字）。

### WP5　图形矢量化（不再截图）
`recognition/diagrams/` 新模块，先分类再处理，**每种都保留原图截图作为低置信度时的回退**。

1. **图形分类**：基于直线比例、矩形数量、长轴线 + 箭头头部等几何特征判定 `bitfield`（方框/位域）、`axes_plot`（坐标图）、`shapes`（一般几何图形）、`sketch`（无法解析，回退截图）。
2. **方框/四边形规整化（bitfield/shapes）**
   - 轮廓 → 四边形近似 → 角度吸附到 0°/90°、同一行的方框高度统一、边对齐到网格、内部竖分隔线检测；
   - 格内文字由 OCR/VLM 读取（`VF#`、`Page`、`7`、`6`、`VA=17`、`14`）；
   - 方框之间的 `⇓` 箭头和标注作为 scene 元素；
   - 输出：LaTeX 用 TikZ 节点（或 `tabular` 带边框，更稳定），Word 用真实表格，Markdown 用 HTML 表格。手写不规整的四边形会变成规整矩形。
3. **坐标图（axes_plot）平滑重绘**
   - Hough/LSD 找长直线作为坐标轴，端点箭头确定方向；OCR 读轴标签（x、y、z）并放在对应端点；
   - 彩色向量（红色 k、蓝色 T、黑色 n）按颜色图分离，作为直线箭头，标签带向量符号；
   - 剩余曲线笔画：骨架 → 有序点列 → 平滑样条拟合（闭合曲线用周期样条/傅里叶描述子，去掉手抖），输出 12–20 个控制点；曲线上的小方向箭头保留为 `decorations.markings`；
   - 输出：TikZ `\draw plot[smooth cycle]`；同一 scene 用 matplotlib 渲染 SVG + 300 dpi PNG 给 Word/Markdown。
4. **场景导出器**：`export/scene_tikz.py`、`export/scene_svg.py`，一个 scene 三处复用。
5. **自检**：把矢量结果栅格化后与原图墨迹做 Chamfer 距离/IoU，低于阈值自动回退截图，并在 diagnostics 中记录。

### WP6　更聪明的排版
1. **修 bug**：`join_source_rows()` 禁止跨栏/跨区域合并（需要两项属于同一栏且 x 间距合理）；`column_tex()` 的缩进相对**所在栏**左边界计算，而不是整页。
2. **分节模型**：先识别"大部分"（白板左右两大块、手绘分隔横线、标题下划线），每节内部再排行。默认把双栏白板**纵向堆叠**输出，第二大部分与第一大部分左对齐（正是你提出的效果）；保留 `--column-mode side-by-side` 选项。
3. **保留源换行**：VLM 输出按行对应 OCR 行带，同一源行内才合并，"How wide…⇒4" 与 "How many…⇒2^7" 恢复为两行。
4. **收紧居中规则**：只有标题或明显独立居中的公式才居中，避免 "How many entries in the page table?" 被居中。
5. **问答对齐**：问题与右侧答案（如 "How wide is the page table? 5"）同行保持，答案中的公式按 `⇒`/`=` 对齐。
6. **分隔线**：白板上的手绘横线 → `rule` 项，PDF/Word 中画细横线。

---

## 4. 涉及文件
| 模块 | 改动 |
|---|---|
| `recognition/vlm_content.py` | 选择性复读、分歧检测、提示词、保留加粗、大区域切分、IR v3 组装 |
| `recognition/ink_color.py` → `ink_palette.py` | 整页调色板、任意颜色高亮、颜色吸附 |
| `recognition/annotation_arrows.py` | 通用箭头检测与锚定 |
| `recognition/marks.py`（新） | 框、下划线、加粗、分隔线检测 |
| `recognition/diagrams/`（新） | 图形分类、方框规整化、坐标图重绘、自检 |
| `reconstruction/document_layout.py` | 跨栏合并修复、分节模型、栏内缩进、换行保留 |
| `export/latex_content.py` | 样式渲染（框/下划线/高亮任意色）、TikZ 图、箭头叠加、分节 |
| `export/docx_content.py`（新） | Word 导出 |
| `export/markdown_content.py` | 样式（HTML span）、SVG 图 |
| `export/scene_tikz.py`、`scene_svg.py`（新） | 矢量场景导出 |
| `pipeline.py`、`ocr/ocr_backends.py` | 单遍 OCR、mobile 模型选项、计时、流水线重叠 |
| `web/jobs.py`、`web/app.py`、`web/static/*` | 常驻 worker、Word 导出按钮、耗时展示 |
| `tests/`、`evaluation/iter3/` | 新单测 + 评测集与脚本 |

---

## 5. 实施顺序与里程碑
按"先打基础、再见效、最后打磨"排序，每一步都可以单独 review：

| 阶段 | 内容 | 产出/验收 | 状态 |
|---|---|---|---|
| M0 基线 | 分阶段计时 + 评测集参考答案 + 评测脚本 | 当前版本的准确率/颜色/版面/耗时基线表 | ✅ 已完成 |
| M1 排版修复 | WP6.1–6.4（两个 bug + 换行 + 居中） | 白板第二部分与第一部分左对齐；Lecture 26 两行不再合并 | ✅ 已完成 |
| M2 IR v3 + Word | IR 升级、旧缓存兼容、WP1 Word 导出 | 三张图都能导出可编辑 .docx | ✅ 已完成 |
| M3 颜色与样式 | WP4.1–4.5（调色板、高亮、框、下划线、加粗） | 白板红字、绿色批注、青色高亮、红框公式正确还原 | ✅ 已完成 |
| M4 箭头 | WP4.6–4.7 | "this means ↙"、"↓"、"VA ⟶" 等箭头保留 | ✅ 已完成 |
| M5 矢量图 | WP5 | Lecture 26 方框变规整表格/TikZ；Circulation 坐标图平滑重绘 | ✅ 已完成（bitfield + axes_plot，其余类型见第 8 节） |
| M6 速度 | WP2 | 达到或接近 ≤90 s 冷启动 / ≤45 s 常驻 | ✅ 已完成（未达 90 s，见第 8 节） |
| M7 准确率 | WP3.2–3.5 | 2.7551、α/β/γ、2^8 类错误被修正；独立测试集结果 | ✅ 已完成（部分，见第 8 节） |
| M8 收尾 | 全量测试、README、development_history/06、报告第 5.3 节素材 | 前后对比表、每项改动对应 commit | 未开始 |

本轮作为报告中完整的 Iteration 3（12 月 10 日截止）。执行优先级：**M0 → M1 → M2 → M3 → M6 → M7（含 8B 评估）→ M4 → M5 → M8**。时间不够时，M4/M5 先做"方框规整化"和"坐标图"两类，其余写入报告的 Future Work。

---

## 6. 需要你确认的开放问题

**已确认（12/6）**：
1. 双栏白板默认**上下堆叠、左对齐**（保留 `--column-mode side-by-side` 选项）。
2. Word 中箭头降级为**行内符号**，坐标图以**高清图片**插入（同时打包 SVG）。
3. **评估更大的 Qwen3-VL-8B（4bit）**：默认先**只用评测数据**和 4B 比较效果和耗时，比较期间**暂不设为默认模型**。判断**主要看准确率**（CER/WER、公式匹配、颜色/样式等），**时间不是最重要**，耗时久一点也没关系；如果 8B 效果更好，就改用更好的 8B 作为复读模型。
4. 提速目标按这台 **Apple Silicon Mac** 来定（已确认：可以）。
5. 这一轮**要写进 12 月 10 日的报告**，这就是完整的 Iteration 3。所以评测集、基线和前后对比排在最前面做（M0），每个阶段都记录 commit 和前后数据。

原始问题（均已在上面回答，保留作记录）：

1. **双栏白板默认输出**：纵向堆叠并左对齐（我的推荐，符合你描述的效果），还是保持左右并排？
2. **Word 中的箭头和坐标图**：箭头降级为内联符号、坐标图以高清图片插入（推荐，稳定）；还是要做 Word 原生可编辑绘图对象（工作量大、兼容性差）？
3. **是否允许更大的模型**：如果评测显示 Qwen3-VL-8B（4bit，约 5–6 GB）在分歧区域能明显提升准确率，是否可以作为可选/默认？这会增加首次下载和单次耗时。
4. **速度测量环境**：你说的"约 3.5 分钟 CPU"是在这台 Apple Silicon Mac 上的 web 运行吗（日志显示 VLM 走 MLX/GPU，Paddle 走 CPU）？目标时间按这台机器定可以吗？
5. **报告范围**：这一轮是否要写进 12 月 10 日的报告作为 Iteration 3？如果是，我会把评测和前后对比放在前面做，确保有可报告的数据。

---

## 7. 风险
- 箭头与图形的自动解析在复杂草图上会误判 → 每一类都设置置信度阈值和截图回退，宁缺毋错。
- 颜色聚类在照片偏色/弱光下可能把深蓝判成黑 → 调色板吸附 + 低置信度时保持黑色。
- 常驻 worker 增加内存占用（GLM + Qwen 4bit 约 6 GB）→ 空闲超时自动释放。
- 选择性复读可能漏掉 GLM 自信但错误的地方 → 用评测集调触发条件，并保留 `--always-verify` 选项。

---

## 8. 进度记录（每个里程碑的交付说明）

所有数字都来自实际运行（这台 M1 Pro 16 GB Mac，冷启动 = 新进程 + 空的转写缓存），评测脚本为 `pipeline/evaluation/iter3/evaluate_iter3.py`，完整结果保存在 `pipeline/evaluation/iter3/results/`。

### M0 基线 ✅
- **改动**：`document.json` 新增 `timings`（OCR 阶段：模型加载、每页 OCR/版面；内容阶段：fine 版面、GLM、Qwen（区域/focus 分开）、组装、编译；`wall_total`）。新建 `pipeline/evaluation/iter3/`：10 张图的手写参考答案（`make_references.py` → `references/*.json`，含逐行文字与公式、每行/每段墨迹颜色、高亮/框/下划线/分隔线、箭头、图形类型、版面检查）和评测脚本（CER/WER、公式规范化完全匹配、颜色准确率与彩色召回/精确率、样式召回、箭头召回、矢量化图形、基于 PDF 文字坐标的版面错误数、每页耗时）。
- **评测集**：dev = 这次的 3 张图 + 2 个 examples；held-out = 5 张 `test*` 上传图（2 张黑板、3 张彩色笔记），**本轮调参不看它们**。说明：这 5 张在第二轮时曾在 web 端跑过一次，并非完全独立；`data/` 中没有从未处理过的照片，**报告第 5.3 节最好由你再提供 3–5 张全新照片**作为真正的独立测试集。
- **基线（当前代码，`c56d89a` + 计时）**：

| 集合 | CER | WER | 公式完全匹配 | 颜色准确率 | 彩色词召回 | 样式召回 | 箭头 | 矢量图 | 版面错误 | 秒/页 |
|---|---|---|---|---|---|---|---|---|---|---|
| dev（5 张） | 0.111 | 0.099 | 66/98 (0.67) | 0.974 | 0.41 | 0/8 | 0/4 | 0/4 | 8/9 | 73.0 |
| held-out（5 张） | 0.059 | 0.118 | 66/75 (0.88) | 0.985 | 0.95 | 2/3 | 5/6 | – | 0/0 | 62.9 |

- 耗时拆分（dev 5 张，共 365 s）：OCR 阶段 112 s（每页 OCR 两遍约 18–22 s）、fine 版面 7 s、GLM 69 s（65 个请求）、Qwen 172 s（65 个请求，其中 focus 49 s）、编译 1.6 s。
- 基线即暴露的问题与诊断一致：白板红/蓝字 0/20 着色、右栏整体右移、Lecture 26 两问合并且被居中、`2^8`→`2`、`O(2.7551^n)`→`O(27751^n)`、complexity 页 `\log(3)` 被截成 `g(3)`。
- 提交：`f9c73fb`。另外在 `M0` worktree 上单独冷启动跑了 PLAN 里说的同样 3 张图：**216.8 s**（OCR 阶段 71.6 s，GLM 41.2 s，Qwen 95.6 s），作为 M6 的速度基线。
- 注：M1 时把一条版面检查的锚点从 “Trivially” 改为 “Q (Cap”（源图中 Trivially 本身有缩进，原检查不合理），`results/m0_baseline.json` 已按新参考答案重算，基线仍为 8/9。

### M1 排版修复 ✅
- **改动**（`reconstruction/document_layout.py`、`recognition/marks.py`（新）、`export/latex_content.py`、`export/markdown_content.py`、`recognition/vlm_content.py`、`pipeline.py`）：
  1. `join_source_rows()`：只合并“真正的单行”（有 OCR 行框或一行高的区域），整栏区域（role=column）永不合并 → 白板 “then sr(T)=|A|.” 不再和右栏首行粘在一起。
  2. 新的 `split_source_rows()`：用 OCR 行（按行中心分组，矮碎片并入最近行）与 VLM 文本做序列对齐，在源换行处拆段（只在空格或公式之前拆，且下一行必须“回到左边”），每段得到自己的 `line_bbox` → “How wide…⇒4 / How many…⇒2^7”、“…virtual machine. / OS breaks…”恢复为独立行。
  3. 新的共享版面计划 `plan_page()`（LaTeX/Markdown，之后 Word 也用）：整页分栏（白板两大块）默认 **上下堆叠、各自相对本栏左边界计算缩进**，`--column-mode side-by-side` 保留并排；缩进时扣除同一行左侧的图/批注（“障碍物”），居中只给标题/公式且左侧无障碍物。
  4. 栏内顺序：区域保持连续；只有单项区域（图、单行公式）落在另一区域的两行之间且水平重叠时插入其中 → Lecture 26 的 [8|9] 方框排在 “17 bit VA…” 之后。
  5. `marks.detect_rules()`：白板手绘分隔线（细、长 ≥45% 栏宽、从左边距开始、上下都有文字、不穿过文字核心、不是横贯整页的笔记本印刷横线、不是荧光笔宽带）→ `rule` 项，PDF 画细线，Markdown 输出 `***`。
- **结果**（转写缓存相同，仅重排版；`results/m1_layout.json`）：

| 集合 | CER | 版面错误 | 样式召回 | 彩色词召回 |
|---|---|---|---|---|
| dev 基线 → M1 | 0.111 → 0.111 | **8/9 → 0/9** | 0/8 → 2/8（2 条分隔线） | 0.41 → 0.41 |
| held-out 基线 → M1 | 0.059 → 0.059 | 0/0 → 0/0 | 2/3 → 2/3 | 0.95 → 0.94 |

- **偏差/说明**：M1 中途 held-out 的 CER 一度升到 0.10，我查看了 h1/h5 的输出差异来定位原因（属于通用逻辑错误：单项插入把右侧批注当成“流内”内容、一行高的小区域不再合并），修正的是通用规则而非针对这两张图调参；最终 held-out 与基线持平。问答同行对齐（WP6.5）没有单独实现，现有逐行输出已能保持 “How wide is the page table? 5” 同行。
- 提交：见下一条 M2 记录中的哈希（M1 提交）。

### M2 IR v3 + Word 导出 ✅
- M1 的提交哈希：`c54a38c`。
- **改动**：
  1. `export/note_ir.py`（新）：IR v3（`schema: note-ir-3`）。段落片段统一为 `{text|latex, style}`，`style` = `color / highlight（任意颜色）/ bold / underline / strike / box{color}`；片段原样拼接（已核对现有 241 处片段边界都自带空格）。`upgrade()` 把旧缓存的 `ink_color / ink_runs / highlight / ink_row_colors` 转成 v3（按墨迹区间拆片段），`--render-only`、`--compile-only` 和网页旧任务都能直接用。`compile_content()` 开头升级并以 v3 写回 `content.json`。
  2. LaTeX：按 `style` 输出 `\textbf`、`\uline`/`\sout`（加 `ulem`）、`\color`、任意颜色 `\colorbox`（多词高亮按词拆盒子，长句可以换行）、`\fcolorbox` 框；整段/整式框；对齐公式的逐行颜色读 `row_colors`。
  3. Markdown：加粗用 `**`，颜色/高亮/下划线/删除线/框用 `<span style>`，彩色公式用 `<div style>` 包住（PLAN 第 4 节的设计；原先的 3 个“Markdown 不带颜色”单测随之更新）。
  4. `export/docx_content.py`（新）：python-docx 直接从 IR 生成 `notes.docx`，与 PDF 共用 `plan_page()`（缩进、居中、整页分栏默认上下堆叠，`side-by-side` 时用无边框表格并排）。全部公式**一次** pandoc 调用转 OMML（每条公式一段 `F{n}Z $…$`，再按编号取回 `m:oMath`），插入为可编辑的 Word 公式；公式 run 写入 `w:color` / `w:shd`，对齐公式（`m:eqArr`）按行着色；行内框 `m:borderBox`，整式/整段框用单格彩色边框表格；文字颜色 `w:color`、任意颜色高亮 `w:shd`、框 `w:bdr`、加粗/下划线/删除线；分隔线 = 段落下边框；表格 = Word 表格；图 = 嵌入图片。pandoc 解析不了的公式退回斜体 LaTeX 原文并计数。位域方框转真表格、坐标图高清图、箭头行内符号分别在 M5/M4 中接入（IR 的 `diagram` 已按 `fallback_png` 插图）。
  5. 接入：`compile_content()` 在 PDF 之后生成 `notes.docx`，统计写进 `automatic_diagnostics.json`（Word 出错不影响 PDF）；`requirements.txt` 加 `python-docx`、`pypandoc_binary`；`doctor.py` 检查 `docx` 模块和 pandoc；网页 `export/docx` 路由（旧任务没有 `notes.docx` 时用流水线环境现场生成）+ “Download Word” 按钮。
  6. 测试：`tests/test_docx_content.py`（IR 升级、LaTeX 各样式并实际 XeLaTeX 编译、Markdown 样式、Word 中 OMML 数 = 公式数、颜色/底纹/边框/删除线/下划线/分隔线属性、表格/图片数、pandoc 失败回退、分栏堆叠/并排、真实运行导出），`web/tests` 新增 Word 下载与旧任务现场生成两个用例。pipeline 110 个、web 9 个单测全部通过。
- **结果**（M1 转写缓存 `--render-only` 重渲染到 `data/iter3_runs/m2/`；`results/m2_ir3_word.json`）：

| 集合 | CER | 公式匹配 | 颜色准确率 | 彩色词召回 | 版面错误 | Word：公式→OMML |
|---|---|---|---|---|---|---|
| dev（5 张） | 0.111（M1 0.111） | 66/98 | 0.974 | 0.41 | 0/9 | **100/100**，回退 0，图 4 |
| held-out（6 张） | 0.059（M1 0.059） | 66/75 | 0.983 | 0.94 | 0/0 | **89/89**，回退 0 |

  Word 生成（含一次 pandoc）：dev 5 页约 0.45 s。IR/导出改动不改变识别结果，指标与 M1 一致（评测脚本同时支持 v3 的 `row_colors` 和 Markdown 中的 `**`/HTML 标签）。
- **偏差/说明**：本机没有 LibreOffice，也没有自动驱动 Word（不想在无人值守时打开用户的 Word）。我用 pandoc 回读 docx 核对了内容与顺序、用 macOS 快速查看检查了版式（快速查看不渲染公式）；**需要 Sumana 在 Word 里打开一次 `data/iter3_runs/m2/dev/notes.docx` 人工核对公式显示**。Markdown 现在带 HTML 样式，GitHub 等渲染器会显示颜色，纯文本查看器会看到标签。

### M3 颜色与样式 ✅
- **改动**：
  1. `recognition/ink_palette.py`（新）`PagePalette`：整页背景拉平后找墨迹，**以本页最常见的笔（众数）为“黑”**（白板上的黑笔偏蓝灰、黄纸上偏暖），在 Lab 的 a/b 平面按相对“黑”的色相聚类得到本页调色板；只在 OCR 文本框内拟合（排除白板边框、磁铁、窗外）；去掉横贯的印刷横线/页边线；颜色输出吸附到调色板中心色（同一支笔全页一个色号）。词颜色 = 该框内墨迹 a/b 中位数沿“黑→笔”方向的投影（≥0.42 且偏离小），对白板上浅淡的红笔也稳定。
  2. 荧光笔（任意颜色）：相对大尺度纸色（半页中位数）明显偏色、且不变暗的大块区域，开运算去掉笔画；同色相的色块合并为同一色号；高亮上的黑字按高亮色相判为黑。高亮区域及其浅色边缘不算墨迹。
  3. 位置映射（WP4.1）`positional_ink()`：转写文本的字符与该行 OCR 字符序列对齐，每个 OCR 字符在词框内按比例得到位置 → 每个转写词/行内公式都有页面坐标（OCR 拼错也能定位）；无法定位的词继承左右相同的样式。取代原来按字符串近似匹配的上色。
  4. 框（WP4.3）`marks.detect_boxes()`：按调色板分色后找连通域，像素集中在外接矩形四边、四边都画到（一边被其他颜色的字压住也可）、细线、内含文字；输出框颜色取框线本身。词/行内公式在框内 → `style.box`；整行公式被框住 → 公式项 `style.box`；只框住 “lhs = rhs” 一侧 → 写成 `\boxed{lhs} = rhs` 并标 `box.part`（PDF 为彩色 `\fcolorbox`，Word 为 OMML `borderBox`，Markdown 为 `\boxed`）。
  5. 下划线（WP4.4）`marks.underlined()`：词底线附近、覆盖词宽 ≥60%、不向两侧延伸（排除横线/分隔线/印刷横格）、不在图内、不是框的上下边、不属于其他词。
  6. 加粗（WP4.5）：`markdown_items()` 不再删除 `**…**`，转写的加粗成为 `style.bold`；只有当笔画宽度（距离变换）≥ 本页中位数 1.25 倍时才保留（两者一致才采用）。
  7. 评测脚本修正：参考样式文本若是不带 `$` 的公式，按公式规范化后再比较（之前两个框永远判不中；对基线无影响，基线没有框）。
  8. 测试：`tests/test_ink_palette.py`（调色板与吸附、色偏+印刷横线、任意颜色荧光笔、框/下划线/长横线、加粗、OCR 拼错时的位置上色、加粗需笔画一致、公式一侧加框）。pipeline 118 个、web 9 个单测通过。
- **结果**（M2 的转写缓存 `--render-only`，识别文本不变；`results/m3_styles.json`）：

| 集合 | 颜色准确率 | 彩色词召回 | 彩色词精度 | 样式召回 | CER |
|---|---|---|---|---|---|
| dev M2 → M3 | 0.974 → **0.994** | 0.41 → **0.86** | 1.00 → 1.00 | 2/8 → **8/8** | 0.111 → 0.111 |
| held-out M2 → M3 | 0.983 → 0.983 | 0.94 → 0.94 | 0.98 → 0.98 | 2/3 → 2/3 | 0.059 → 0.059 |

  dev 逐图：Lecture 26 青色高亮 + 绿色 “Virtual address”；Circulation 两个红框（左边只框 `∫_C F·n ds`）；白板 Slice Rank 红/蓝字 15/20、黑框 `x+y+z=0_n`、“no” 下划线。
- **偏差/说明**：调参只看 dev；held-out 只用于确认不退步（中途一次 held-out 彩色召回降到 0.92，原因是“无法定位的词丢颜色”这一通用缺陷，补上“继承相邻词样式”后恢复，没有针对 held-out 图片调参）。held-out h3 有 1 处 “If” 下划线可能是误检（没有参考标注无法确认），h2 的 “Proof:” 下划线未检出。白板上黑笔局部偏蓝时仍会把少量黑字判成蓝色（如 `a∈A`），只靠颜色无法区分。Word 里公式框（`borderBox`）只能是黑色。整页调色板约 0.1–0.2 s/页。


### M6 速度 ✅（目标未完全达到）
- **改动**：
  1. **Qwen 不再复读 focus 小图**（`--verify-policy`，默认 `regions`）：区域仍全部由 Qwen 复读，focus 小图只用 GLM 的结果。dev 上 Qwen 的 focus 答案常把正确的草稿改坏（如 `\log(3)`→`g(3)`），去掉后准确率反而提高。另有 `selective`（GLM 与 OCR 一致且无公式的正文不复读）：dev 无变化，但 held-out WER 0.118→0.180（OCR 看不到下标，漏掉 `Z_d` 这类内容），所以**不设为默认**。`all` = 第二轮行为。
  2. `--ocr-passes 1`：只在增强图上跑一遍 OCR（OCR 阶段约减半）。
  3. `--verify-scale 1`：给 Qwen 的 crop 不再放大（GLM 仍放大到 1400 px）。Qwen 的耗时主要花在图像 token 的预填充上（1354² 的 crop 约 1800 个 token）。
  4. `--fast` = `--ocr-passes 1 --verify-scale 1`。
  5. 按请求设定 `max_tokens`（focus 768；复读 = 1024 + 2×草稿长度，上限 3072），防止失控生成；按缓存实测，真实输出最多只用到上限的 31%。
  6. Paddle CPU 线程数 4 → `min(8, 核数−2)`；`download_model.py` 可选下载 PP-OCRv5 mobile det/rec。
  7. 常驻 VLM 服务 `recognition/vlm_server.py`（Unix socket，模型只加载一次），web 端可用 `SNAP2NOTES_RESIDENT_VLM=1` 打开。
  8. LaTeX 自动修复：支持 VLM 写出的双下标 `\phi_1_{(i,j)}`（改为 `{\phi_1}_{(i,j)}`）。之前遇到这种情况会因修复次数耗尽而失败。
  9. 测试：`tests/test_speed.py`（crop 缩放、复读策略、token 上限、常驻服务只加载一次模型）、双下标修复。pipeline 128 个、web 9 个单测通过。
- **结果**：
  - 速度，PLAN 的同样 3 张图，冷启动，空转写缓存，总墙钟：

| 配置 | 总计 | OCR 阶段 | fine 版面 | GLM | Qwen | 编译 |
|---|---|---|---|---|---|---|
| M0 基线 | 216.8 s | 71.6 | – | 41.2 | 95.6 | – |
| M6 默认 | **189.3 s**（−13%） | 68.3 | 5.5 | 41.2 | 69.0 | 3.1 |
| M6 `--fast` | **138.0 s**（−36%） | 38.4 | 5.6 | 40.9 | 47.6 | 3.1 |
| `--fast` + 常驻服务（第二次） | 139.1 s | 38.8 | 5.4 | 48.8 | 39.9 | 3.7 |
| 默认 + 常驻服务 | 196.5 s | 70.7 | 5.8 | 51.6 | 61.8 | 4.0 |

  - 准确率（`results/m6_default.json`、`results/m6_fast.json`）：

| 集合 / 配置 | CER | WER | 公式匹配 | 颜色准确率 | 彩色召回 | 版面错误 |
|---|---|---|---|---|---|---|
| dev M0 | 0.111 | 0.099 | 66/98 | 0.974 | 0.41 | 8/9 |
| dev M3 | 0.111 | 0.099 | 66/98 | 0.994 | 0.86 | 0/9 |
| dev M6 默认 | **0.106** | 0.099 | **73/98** | 0.994 | 0.87 | 0/9 |
| dev M6 `--fast` | 0.106 | 0.028 | 70/98 | 0.993 | 0.85 | 1/9 |
| held-out M3 | 0.059 | 0.118 | 66/75 | 0.983 | 0.94 | 0/0 |
| held-out M6 默认 | 0.059 | 0.118 | 66/75 | 0.983 | 0.94 | 0/0 |
| held-out M6 `--fast` | 0.056 | 0.118 | 65/75 | 0.985 | 0.95 | 0/0 |

- **偏差/说明**：
  - **≤90 s 冷启动、≤45 s 常驻没有达到**。默认配置以准确率为先，只做了不降低准确率的提速（−13%）；`--fast` 达到 138 s（−36%），准确率与 M0 相比没有退步，但比 M6 默认少 3 个 dev 公式，并多出 1 个版面错误。原因是单遍 OCR 漏行，Circulation 有两行被合并成一行。
  - 常驻服务在 16 GB 机器上没有收益：同时常驻 GLM + Qwen 后 GLM 反而变慢，可能是内存压力；单次加载模型只占约 3–8 s。所以 web 端默认不开，作为可选项。
  - 试过但没有采用的：
    - 按手写行高缩小 crop（`--crop-line-height 56/72`）：GLM/Qwen 区域时间约 −30–55%，但 dev 公式 66→63/69、CER 上升。
    - mobile OCR 检测器：约 2.5 s/页，但会漏行。
    - 实测 server 检测本身每页约 4 s，识别约 5 s。
  - 没有做的（留作后续）：
    - OCR 与 VLM 流水线重叠（WP2.8，需要重构 OCR→内容两阶段的进程切分）。
    - 大区域切块（WP2.6）。
    - 版面模型只跑一个（WP2.3，fine 版面每页约 1.5 s，收益小）。
  - 提交：`2ea34e6`。
  - 这里的 dev 默认结果用 M3 的 OCR 与转写缓存重新渲染（OCR 两遍与 M3 完全相同，VLM 输出确定）；`--fast` 的 held-out 为完整冷启动运行。

### M7 准确率与 Qwen3-VL-8B 评估 ✅（部分完成）
- **改动**：
  1. 复读提示词（WP3.3）：要求保持源文本的换行（一行手写对应一行输出，不同问题不要合并），并提醒手写希腊字母和小数点容易认错。dev CER 0.1062 → 0.1059，held-out 不变（中性，保留）。
  2. **Qwen3-VL-8B 4bit**：`python download_model.py --model vlm-verifier-8b`（5.4 GB，`mlx-community/Qwen3-VL-8B-Instruct-4bit`）；用法 `pipeline.py --vlm-verifier models/Qwen3-VL-8B-Instruct-4bit`。下载时发现它自带 2 个分片，但仓库里留着一个列出 4 个分片的旧索引，导致 `model_ready` 判为未就绪，并且之前会**静默不复读**。现在按本地分片判断；另外，明确指定的复读模型不完整时会直接报错。
  3. GLM↔复读分歧投票（WP3.2 的简化版）`--second-verifier`：两个复读模型（4B、8B）逐行比较，不同的行取与 GLM 草稿更一致的一方。
  4. 公式记录中的引擎名改为实际使用的复读模型。
  5. 测试：投票、旧分片索引。pipeline 全部单测通过。
- **结果**（与 M6 默认相同的 OCR 与 GLM 缓存，只换复读模型；`results/m7_4b_prompt.json`、`m7_8b.json`、`m7_vote.json`）：

| 集合 / 复读模型 | CER | WER | 公式匹配 | 颜色准确率 | 箭头 | Qwen 复读耗时 |
|---|---|---|---|---|---|---|
| dev 4B（M7 默认） | 0.106 | 0.099 | 73/98 | 0.994 | 0/4 | 120 s（24 个区域） |
| dev **8B** | **0.095** | **0.031** | 73/98 | 0.994 | 1/4 | 212 s（×1.8） |
| dev 4B+8B 投票 | 0.111 | 0.102 | 73/98 | 0.994 | 0/4 | 120 + 212 s |
| held-out 4B | **0.059** | **0.118** | **66/75** | 0.983 | 5/6 | 152 s（54 个区域） |
| held-out 8B | 0.069 | 0.143 | 65/75 | 0.983 | 5/6 | 260 s（×1.7） |
| held-out 投票 | 0.069 | 0.143 | 64/75 | 0.983 | 5/6 | – |

  - 8B 在 dev 上更好：kernel 页的求和、下标，`\phi_{1,i}`、`\sum_{i=1}^{d_1}` 都读对了，WER 明显下降。但它也有新错误，例如把 `\alpha_i` 读成 `x_i`，`\vec i` 读成 `\vec v`，把 `F_3` 加上竖线。held-out 上更差：把 ①② 写成 `\textcircled`，丢掉项目符号，多出空格，h3/h4 的 CER 上升。
  - **结论**：8B 不是一致地更好，所以按约定**暂不设为默认复读模型**，保留为可选（`--vlm-verifier`）。是否改用由 Sumana 决定：若更看重像 kernel 这种公式密集的作业页，8B 明显更好。
  - 逐行投票：dev 上反而更差（只改了 2 处，2 处都改坏了），不采用。原因是两个模型的换行常常不同，按行对齐太粗。
- **偏差/说明**：
  - 目标错误 `O(2.7551^n)`→`O(27751^n)`、白板 `x^\alpha y^\beta z^\gamma`→`x^n y^n z^n`、`2^8` 在 4B 和 8B 下都**仍未修正**；`\log(3)`→`g(3)` 已在 M6 修正（复读不再覆盖 focus）。
  - 三方 focus 投票（按 token 对齐的完整版）和白板光照预处理（WP3.4）没有做，留作后续。
  - 提交：`89dd9b7`。
  - 不把 8B 设为默认时，参考了 held-out 的退步：held-out 只用来判断“是否退步”，没有拿它调任何参数。逐行投票是否采用只看了 dev。

### M4 箭头与页边批注 ✅
- **改动**：
  1. `recognition/arrow_strokes.py`（新，WP4.6）：从像素找箭头。
     - 取去掉印刷横线后的墨迹，再去掉图形区域和框的边线。
     - 连通域只要大部分落在 OCR 单词框里（3 个字符以上的词）就算文字，排除；OCR 常把 ↓ 读成 “V”，所以 1–2 个字符的“词”不算文字。
     - 剩下的笔画做骨架，取最远的两个端点。垂直于箭杆方向更宽、并带有 V 形两臂端点的一端是箭头。
     - 箭头和箭杆分开画的（Lecture 26 的弯曲长箭头）：在弯曲箭杆的一端找一个小 “>” 形连通域作为箭头。
     - 排除：书写区域以外的笔画（白板边框、磁铁），以及大部分压在文字行上的笔画（下括号等）。
     - 两端吸附到最近的内容项：先看源行框；多行区域里没有行框的项，先找端点旁的 OCR 行，再找包含这行文字的项。
     - 输出到页面级 `annotations`：`annotation_arrow{from,to,from_side,to_side,glyph,shape,bend,color}`。
     - 两端落在同一段落的两部分之间（“this means ↙ ∮…”）时，直接在段落中插入同色箭头符号。
  2. PDF：
     - 被连接的项在开头和结尾各放一个 TikZ 坐标（`remember picture`）。
     - 页末用零高度 overlay 画同色箭头：直线或按源笔画弯曲方向的曲线；上下相邻两行之间的箭头画在左侧页边。
     - 有箭头时 XeLaTeX 多编译一遍，用来读取位置。
     - Word / Markdown 退化为行内符号：`from` 项之后、`to` 项之前各加一个方向箭头（↘ ↙ ↓ …）；行间公式用 `\searrow` 等命令。
  3. 页边批注（WP4.7）`merge_margin_notes()`：页面外侧 30% 处、连续两行以上、每行不超过 3 个词、同一种非黑色、且与上下文颜色不同的短行，合并为一个 `margin_note`。PDF 用小号同色字，Markdown 用 `<small>`，Word 用 9pt；例如 Lecture 26 的绿色 “Virtual address”。
  4. 评测脚本：页面级 `annotations` 也算显式箭头项。
  5. 测试：`tests/test_arrow_strokes.py`（方向符号、合成图上的箭头/无箭头直线、吸附、TikZ 锚点与绘制、Markdown/Word 符号、页边批注合并与不合并）。pipeline 137 个、web 9 个单测通过。
- **结果**（M7 默认的转写缓存 `--render-only`；`results/m4_arrows.json`）：

| 集合 | 箭头召回 | CER | 公式匹配 | 颜色准确率 | 版面错误 |
|---|---|---|---|---|---|
| dev M7 → M4 | 0/4 → **3/4** | 0.1059 → 0.1076 | 73/98 → 73/98 | 0.994 → 0.994 | 0/9 → 0/9 |
| held-out M7 → M4 | 5/6 → 5/6 | 0.0588 → 0.0588 | 66/75 → 66/75 | 0.983 → 0.983 | 0/0 → 0/0 |

  dev 找到的 3 个箭头：Lecture 26 “1K byte mem ⟶ 2^10/2^6”（箭头是单独画的），Circulation 蓝色 “this means ↙ ∮M dy − N ds”（同一段落内，插入行内符号），红色 “a closed curve ↓ starts and ends”。
- **偏差/说明**：
  - Kernel 页的连线没有箭头头部（只是一条弯线），按设计不认作箭头。
  - CER 小幅上升：参考答案里没有箭头符号，Markdown 中新加的 ↘/↙ 被算作多出的字符。
  - 阈值只在 dev 上调；held-out 上没有新增箭头，也没有误检。调参过程中白板上的白板边框、磁铁、下括号都曾被误检，已分别加规则排除，但白板这类场景的误检风险仍然较大。
  - 提交：`4ea2712`。
  - PDF 中箭头的端点只到条目开头或结尾，不精确到词；两项若被分到 PDF 的不同页，箭头不画（没有做检查，属于已知限制）。

### M5 图形矢量化 ✅（方框 + 坐标图两类）
- **改动**：
  1. `recognition/diagrams.py`（新，WP5；按计划优先做“方框规整化”和“坐标图”两类，实现为一个文件，而不是计划里的 `recognition/diagrams/` 包）：
     - 墨迹：调色板墨迹去掉整页印刷横线（`page_lines()`：长于页面 1/3 的直线）。
     - **bitfield**：从直笔画而不是连通域找方框（方框常和文字、⇓ 箭头连在一起）。上下两条长横线配对，两端要有竖边；竖边取最外侧的竖笔画。内部分隔线必须是从上边到下边的连续竖笔画，且是直的、旁边没有分叉（排除数字 6、# 的竖笔），并且分出的格不能窄于半行高。同一行的方框统一上下边。格内文字来自 OCR；一个 OCR 词跨过分隔线时（“VF#Page”）按宽度比例切开，优先切在大写字母或符号处；跨两行方框之间的竖笔画作为向下箭头（OCR 常把 ⇓ 读成 “V”，这个词会被去掉）。
     - **axes_plot**：骨架上 Hough 找直线，短片段先合并再按长度筛选。三条以上长线共享的端点是原点，从原点出发的长线是坐标轴；其余直线是向量：几条向量共用的端点是起点，否则看哪一端墨迹更宽（箭头）。向量颜色取线上像素的调色板颜色。去掉直线和与箭杆相连的箭头后，最大的剩余笔画如果围成一个洞，就是闭合曲线：把相近的断点连起来，取内外轮廓中线，傅里叶低频平滑后取 24 个控制点。
     - 手写标签（x、y、z、C、k、n、T）**保留为原墨迹小图**（透明背景、原颜色），不用 OCR 重写：这些标签 OCR 基本读错（z 轴箭头读成“个”，“y”读成“→り”）。
     - **自检**：把 scene 画回画布，与原墨迹比较。画出的线到墨迹的平均距离 ≤ 2.5 倍笔宽，非文字墨迹被解释的比例 ≥ 60%，坐标图中保留为原墨迹的部分 ≤ 40%；不满足就回退截图，原因写进条目的 `vector_check`。
  2. `export/scene_export.py`（新）：一个 scene 三种输出。PDF 用 TikZ（与原截图同宽；`plot[smooth cycle]` 画曲线）；SVG 手写生成；PNG 用 PIL 4 倍分辨率绘制（Arial），供 Word 和 Markdown 使用。没有用计划里的 matplotlib（环境里没有）。
  3. `recognition/vlm_content.py`：图形区域先尝试矢量化，成功时条目为 `{'kind':'diagram','diagram_type','scene','path'(PNG),'svg','raster'(原截图)}`，失败仍是 `figure`。清理 `figures/` 时保留 SVG 和标签小图。LaTeX 中有 diagram 时加载 tikz；Markdown 插入 PNG；Word 原本就按 `path` 插图。
  4. 测试：`tests/test_diagrams.py`（合成方框图：两个方框各一条分隔线、格内文字、⇓ 箭头；跨分隔线的词被切开；合成坐标图：三条轴、闭合曲线、标签保留；乱涂不矢量化；印刷横线去除；TikZ/SVG/PNG/LaTeX/Markdown 导出）。pipeline 143 个、web 9 个单测通过。
- **结果**（M4 的转写缓存 `--render-only`；`results/m5_diagrams.json`）：

| 集合 | 矢量化图形 | CER | WER | 公式匹配 | 箭头 | 版面错误 |
|---|---|---|---|---|---|---|
| dev M4 → M5 | 0/4 → **4/4** | 0.1076 → 0.1076 | 0.0994 → 0.0994 | 73/98 → 73/98 | 3/4 → 3/4 | 0/9 → 0/9 |
| held-out M4 → M5 | 0/0 → 0/0 | 0.0588 → 0.0588 | 0.118 → 0.118 | 66/75 → 66/75 | 5/6 → 5/6 | 0/0 → 0/0 |

  dev 的 4 张图：Lecture 26 三张方框图（VF#|Page ⇓ PF|Page；7|6；VA=17 下 8|9、14 下 5|9）都变成规整方框；Circulation 坐标图重绘为三条轴、红/蓝/黑向量和平滑闭合曲线。每张图矢量化约 0.03 秒。
- **偏差/说明**：
  - held-out 里没有图形，所以**矢量化没有经过独立测试**：阈值和规则都是在这 4 张 dev 图上调的，误识别/漏识别的风险只靠合成图单测和自检回退来控制。
  - 方框格内文字直接用 OCR：Lecture 26 的 “Virtual” 被 OCR 读成 “Vintual”，矢量图里保留了这个错误（截图时没有这个问题）。可以用 VLM 转写来校对，本轮没做。
  - 坐标图标签是原墨迹小图，不是可编辑文字；红色 k 的箭头和标签离得很近，箭头头部有一部分留在标签图里。
  - 曲线上的小方向箭头被平滑掉了（计划里打算用 `decorations.markings` 画回去，未做）。
  - Word 中方框图是高清 PNG，不是计划里的 Word 表格；一般几何图形（`shapes`）没有做。这几项写入报告的 Future Work。
  - 提交：`a4180f0`。
