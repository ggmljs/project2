"""Generate the report and figures directly from the integrated run's recorded results."""
from pathlib import Path
import json
import html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image as PILImage
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.lib.pagesizes import A4
from config import ROOT


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def frame(path):
    return pd.read_csv(path)


def pct(x):
    return f"{float(x) * 100:.2f}%"


def figures(base):
    out = base / "figures"
    out.mkdir(exist_ok=True)
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False, "font.size": 9, "savefig.dpi": 180})

    def export(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf", "svg"):
            fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)

    d = frame(base / "task2/ablation_validation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for metric, label in [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")]:
        axes[0].plot(np.arange(4), d[metric], marker="o", label=label)
    axes[0].set(xticks=np.arange(4), xticklabels=["D0", "D1", "D2", "D3"], ylabel="验证指标")
    axes[0].legend(frameon=False)
    axes[1].bar(np.arange(4), d.fit_seconds, color="#436b8e")
    axes[1].set(xticks=np.arange(4), xticklabels=["D0", "D1", "D2", "D3"], ylabel="特征处理 + 训练 / s")
    export(fig, "digits_ablation")

    d = frame(base / "task2/strategy_comparison.csv")
    d = d[d.group == "strategy"]
    fig, ax = plt.subplots(figsize=(8, 3))
    labels = [s.replace("strategy_", "") for s in d.model]
    ax.plot(np.arange(len(d)), d.accuracy, marker="o", color="#436b8e")
    ax.set(xticks=np.arange(len(d)), xticklabels=labels, ylabel="验证 Accuracy")
    ax.tick_params(axis="x", rotation=20)
    export(fig, "digits_strategies")

    d = frame(base / "task3/strategy_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    labels = [s.replace("strategy_", "") for s in d.model]
    axes[0].plot(np.arange(len(d)), d.accuracy, marker="o", label="Accuracy")
    axes[0].plot(np.arange(len(d)), d.macro_f1, marker="s", label="Macro-F1")
    axes[0].set(xticks=np.arange(len(d)), xticklabels=labels, ylabel="验证指标")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(frameon=False)
    axes[1].bar(np.arange(len(d)), d.fit_seconds, color="#436b8e")
    axes[1].set(xticks=np.arange(len(d)), xticklabels=labels, ylabel="特征处理 + 训练 / s")
    axes[1].tick_params(axis="x", rotation=20)
    export(fig, "fashion_strategies")

    val = frame(base / "ratios/validation.csv")
    test = frame(base / "ratios/test_results.csv")
    for dataset in ["digits", "fashion"]:
        v = val[val.dataset == dataset].sort_values("n_train")
        t = test[test.dataset == dataset].sort_values("n_train")
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        for a, k, label in [(v, "accuracy", "验证 Accuracy"), (t, "accuracy", "测试 Accuracy")]:
            axes[0].plot(a.n_train, a[k], marker="o", label=label)
        axes[0].plot(v.n_train, v.train_accuracy, marker="s", linestyle="--", label="训练 Accuracy")
        axes[0].set(xlabel="实际训练样本数", ylabel="Accuracy")
        axes[0].legend(frameon=False, fontsize=8)
        axes[1].plot(v.n_train, v.fit_seconds, marker="o", color="#436b8e")
        axes[1].set(xlabel="实际训练样本数", ylabel="特征处理 + 训练 / s")
        export(fig, f"ratios_{dataset}")
    return out


def build_report(base):
    base = Path(base).resolve()
    for task in (2, 3):
        if not (base / f"task{task}/test_manifest.json").exists():
            raise FileNotFoundError("完整报告需要主实验最终测试记录")
    figs = figures(base)
    pdfdir = ROOT / "output/pdf"
    pdfdir.mkdir(parents=True, exist_ok=True)
    pdf = pdfdir / "project2_report.pdf"
    fontfile = Path("C:/Windows/Fonts/simhei.ttf")
    if fontfile.exists():
        pdfmetrics.registerFont(TTFont("ReportCJK", str(fontfile)))
    else:
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    font = "ReportCJK" if fontfile.exists() else "STSong-Light"
    normal = ParagraphStyle("Body", fontName=font, fontSize=9.4, leading=15,
                            spaceAfter=7, wordWrap="CJK", textColor=colors.HexColor("#23313d"))
    title = ParagraphStyle("Title", parent=normal, fontSize=22, leading=29, spaceAfter=15)
    heading = ParagraphStyle("Heading", parent=normal, fontSize=14, leading=21, spaceAfter=10)
    small = ParagraphStyle("Small", parent=normal, fontSize=7.4, leading=11, spaceAfter=4)
    caption = ParagraphStyle("Caption", parent=normal, fontSize=8, leading=12, spaceAfter=8)
    story, md = [], []

    def p(text, style=normal):
        story.append(Paragraph(html.escape(str(text)).replace("\n", "<br/>"), style))
        md.append(str(text) + "\n")

    def section(text):
        if story:
            story.append(PageBreak())
        p(text, heading)
        md.append("## " + text + "\n")

    def table(headers, rows, widths=None):
        cells = [[Paragraph(html.escape(str(c)), small) for c in row] for row in [headers] + rows]
        if widths is None:
            widths = [510 / len(headers)] * len(headers)
        obj = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        obj.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e7eef4")),
                                 ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 5),
                                 ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                                 ("TOPPADDING", (0, 0), (-1, -1), 5),
                                 ("LINEBELOW", (0, 0), (-1, 0), .6, colors.HexColor("#aabac7")),
                                 ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7f9")])]))
        story.append(obj)
        story.append(Spacer(1, 8))
        md.append("| " + " | ".join(map(str, headers)) + " |")
        md.append("|" + "---|" * len(headers))
        md.extend("| " + " | ".join(map(str, r)) + " |" for r in rows)
        md.append("")

    def image(path, width=490, maxheight=300):
        path = Path(path)
        if not path.exists():
            return
        with PILImage.open(path) as im:
            w, h = im.size
        factor = min(width / w, maxheight / h)
        return Image(str(path), width=w * factor, height=h * factor)

    def figure(path, text, height=300):
        obj = image(path, maxheight=height)
        if obj:
            story.append(KeepTogether([obj, Paragraph(html.escape(text), caption)]))
            md.append(f"![{text}](../{Path(path).relative_to(ROOT).as_posix()})\n")

    def paired(a, b, text, height=220):
        aa, bb = image(a, width=245, maxheight=height), image(b, width=245, maxheight=height)
        if aa and bb:
            story.append(Table([[aa, bb]], colWidths=[255, 255]))
            p(text, caption)
            md.extend(f"![{text}](../{Path(path).relative_to(ROOT).as_posix()})\n" for path in (a, b))

    d0 = frame(base / "task1/validation.csv").iloc[0]
    dt, ft = frame(base / "task2/test_results.csv"), frame(base / "task3/test_results.csv")
    dc, fc = read(base / "task2/selected_config.json"), read(base / "task3/selected_config.json")
    env = read(base / "task3/environment_validate.json")
    names = read(base / "task3/data_source.json")["names"]
    p("支持向量机图像分类实验报告", title)
    p("手写数字、Fashion-MNIST 与数据集划分比例对照", heading)
    p("小组成员：李逸俊、孟令泉、王子天、张艺、葛丰硕。")
    p("完成范围：Task 1 基线、Task 2 三组对照与数字自主策略、Task 3 特征对照与服装自主策略，以及两个数据集的划分比例实验。所有本报告表格均读取本次统一运行的结果文件。")
    table(["数据", "训练", "验证", "测试", "输入"],
          [["digits", 1077, 360, 360, "8×8 / 64维"],
           ["Fashion-MNIST", 8000, 2000, 2000, "28×28 / 784维"]])
    rows = []
    for name, data in [("digits", dt), ("Fashion", ft)]:
        for model in ("baseline", "selected"):
            r = data[data.model == model].iloc[0]
            rows.append([name, model, pct(r.accuracy), f"{r.macro_f1:.4f}", int(r.dimensions)])
    table(["数据", "模型", "测试 Accuracy", "测试 Macro-F1", "维数"], rows)
    p("评价准确率与宏平均 F1，同时记录特征处理和模型训练的墙钟耗时。主实验先用验证集锁定方案，再合并训练与验证样本重训，最后评价固定测试集。比例实验保留各自训练样本量，不进行合并重训。")
    p(f"运行环境：{env['platform']}；CPU {env['processor'] or '见 environment_validate.json'}；数值库计算线程固定为2。Python {env['python'].split()[0]}；" + "，".join(f"{k} {v}" for k, v in env["libraries"].items()) + "。", small)

    section("1  实验环境、数据和证据边界")
    p("digits 使用 sklearn.datasets.load_digits()，共1797张、10类、像素取值0至16。Fashion-MNIST 使用本地官方四个 IDX.gz 文件，官方训练60000张、测试10000张；随机种子42，分层抽取训练来源开发样本10000张与官方测试来源2000张。服装输入统一除以255。")
    p("标准化与 PCA 均放入 sklearn Pipeline，只在当前训练数据上拟合。最终重训时可在训练+验证的开发数据上重新拟合。验证预测均包含原始数据索引，图表中混淆矩阵统一以真实类别为行、预测类别为列。")
    p("模型选择规则：验证 Macro-F1 最大，并列取候选表中首先出现者。耗时不参与选型，避免毫秒级噪声改变配置。两项自主策略均固定参照模型的核、C和实际数值gamma，调参结果另表记录。")
    p("上游仓库已经公开过数字最终测试成绩，本次重跑不能宣称这批数字测试数据从未被观察。本次新增候选与服装策略的选择只读取验证数据，测试指标不进入选型函数，也不据测试成绩增加候选。")
    p("比例实验使用固定开发样本池和同一批测试图像，只改变训练/验证样本分配。各比例均预先约定，测试结果仅作最终比较，不据此反向挑选主实验配置。单一种子与单次划分只支持本次现象，不能证明稳定统计优势。")
    table(["职责", "对应交付"], [["李逸俊", "Task 1及数字/服装比例对照"], ["孟令泉", "数字常规对照与选参"],
          ["王子天", "数字自主策略及最终评价"], ["张艺", "服装特征、方法迁移与常规选参"],
          ["葛丰硕", "服装自主策略、最终评价与全组整合"]], [90, 420])
    p("成员名称对应约定分工；本次整合在已有代码和结果基础上补齐、修订并统一重跑，原成员报告和上游结果单独保留作历史资料。")

    section("2  Task 1：手写数字线性基线")
    p(f"原始8×8图像展开为64维，不增加标准化或PCA，SVC(kernel=linear,C=1)。固定1077/360/360分层划分，验证 Accuracy={pct(d0.accuracy)}，Macro-F1={d0.macro_f1:.4f}，特征处理与训练耗时{d0.fit_seconds:.4f}s。Task 1 不使用测试成绩。")
    figure(base / "task1/samples.png", "图1  各数字类别的训练样例。", 230)
    paired(base / "task1/baseline_validation/confusion_matrix.png", base / "task1/baseline_validation/errors.png",
           "图2  数字基线验证混淆矩阵与错分图（真实/预测类别均标注；不足规定数量时展示全部）。", 245)
    p("低分辨率下，局部闭合区域、笔画末端和整体朝向可能接近其他数字。后续策略据验证错例选择，不根据测试错例设计。实际错分样本与原始索引可在 baseline_validation/predictions.csv 中逐一追溯。")

    section("3  Task 2：核函数、标准化和 PCA 的单变量对照")
    d = frame(base / "task2/ablation_validation.csv")
    table(["组", "处理", "维数", "Accuracy", "Macro-F1", "耗时/s"],
          [[f"D{i}", label, int(r.dimensions), pct(r.accuracy), f"{r.macro_f1:.4f}", f"{r.fit_seconds:.4f}"]
           for i, (r, label) in enumerate(zip(d.itertuples(), ["像素+Linear", "像素+RBF", "+StandardScaler", "+PCA95"]))],
          [35, 155, 45, 85, 90, 100])
    figure(figs / "digits_ablation.png", "图3  固定数值gamma的数字对照；处理与SVM拟合均纳入计时。", 230)
    p("D0→D1只改变核；D1→D2只增加标准化；D2→D3只增加PCA。D1至D3固定C=1，并保留由原始训练像素计算的同一个数值gamma，因此可以讨论固定核参数条件下的处理差异。")
    p("标准化后出现下降并不说明标准化普遍有害：改变特征尺度而保持gamma，会改变样本间的核距离。固定参数对照和在新特征空间重新调参回答不同的问题。本次PCA压缩维数，但精度收益和训练耗时需结合实际记录解释。")

    section("4  Task 2：常规选参与数字自主策略")
    p("常规搜索48组：线性C三组、原始像素RBF九组、标准化/PCA/RBF三十六组；C={0.1,1,10}，gamma={scale,0.01,0.1}，PCA={无,90%,95%,99%方差}。搜索与上述固定条件对照分表。")
    p("自主策略包括重心对齐、反剪切去倾斜（全/半强度）、局部2×2块均值、行列强度投影，以及只对训练集应用的上下左右平移增强。8×8边界很窄，几何处理可能裁剪笔画；这些候选通过实际验证，不预设为有效。")
    d = frame(base / "task2/strategy_comparison.csv")
    table(["策略", "模型", "维数", "Accuracy", "Macro-F1", "耗时/s"],
          [[r.model.replace("strategy_", "").replace("linear_", ""), r.group.replace("linear_strategy", "Linear").replace("strategy", "参照核"),
            int(r.dimensions), pct(r.accuracy), f"{r.macro_f1:.4f}", f"{r.fit_seconds:.3f}"] for r in d.itertuples()],
          [125, 65, 45, 90, 90, 95])
    p(f"RBF策略对照固定数值gamma={dc['strategy_numeric_gamma']:.9g}；扩展特征维数时也不重算。局部特征的C搜索另表保存，最终方案为 {dc['selected_name']}。未超过参照的策略也完整保留。")

    section("5  Task 2：最终测试与计算代价")
    table(["模型", "Accuracy", "Macro-F1", "维数", "重训/s"],
          [[r.model, pct(r.accuracy), f"{r.macro_f1:.4f}", int(r.dimensions), f"{r.fit_seconds:.4f}"] for r in dt.itertuples()])
    paired(base / "task2/baseline_test/confusion_matrix.png", base / "task2/selected_test/confusion_matrix.png",
           "图4  在1437张开发样本重训后，线性基线（左）与最终模型（右）的360张测试混淆矩阵。", 230)
    paired(base / "task2/baseline_test/errors.png", base / "task2/selected_test/errors.png", "图5  数字测试错例；仅用于最终解释。", 155)
    gain = dt[dt.model == "selected"].iloc[0].accuracy - dt[dt.model == "baseline"].iloc[0].accuracy
    p(f"相对线性基线，测试准确率变化为{gain*100:+.2f}个百分点。最终模型若仍使用原始像素，收益应归于核与参数选择，不能归于落选的自主特征。360张样本中一张约0.28个百分点；结果不支持声称某种几何处理在所有数字数据上普遍有害或有效。")

    section("6  Task 3：服装像素与 HOG 固定条件对照")
    d = frame(base / "task3/feature_comparison.csv")
    table(["特征", "维数", "Accuracy", "Macro-F1", "耗时/s"],
          [[r.model, int(r.dimensions), pct(r.accuracy), f"{r.macro_f1:.4f}", f"{r.fit_seconds:.2f}"] for r in d.itertuples()])
    p("两组使用同一8000/2000划分、同一线性核和C=1，唯一改变特征。HOG固定9方向、4×4像素单元、2×2单元块和L2-Hys归一化，输出1296维；像素为784维。")
    figure(base / "task3/samples.png", "图6  Fashion-MNIST十类训练样例。", 255)
    p("HOG把局部边缘方向作为表示，能够描述服装轮廓与局部结构，但提取成本和维数上升。该固定C对照不代表两种特征各自的最优性能，常规调参另行完成。")
    paired(base / "task3/baseline_validation/confusion_matrix.png", base / "task3/routine_validation/confusion_matrix.png", "图7  像素基线（左）与常规验证参照（右）。", 190)

    section("7  Task 3：方法迁移与常规选参")
    d = frame(base / "task3/migration_validation.csv")
    table(["模型", "维数", "Accuracy", "Macro-F1", "耗时/s"],
          [[r.model, int(r.dimensions), pct(r.accuracy), f"{r.macro_f1:.4f}", f"{r.fit_seconds:.2f}"] for r in d.itertuples()])
    p("严格迁移链保留相同数值gamma，观察标准化、PCA的单变量作用。另一方面，常规搜索允许gamma=scale随进入SVC的训练特征变化，这属于参数适配，不能把搜索后的全部提升归因于单独的标准化或PCA。")
    d = frame(base / "task3/search_validation.csv").sort_values("macro_f1", ascending=False, kind="stable").head(7)
    table(["验证候选", "维数", "Accuracy", "Macro-F1", "耗时/s"],
          [[r.model, int(r.dimensions), pct(r.accuracy), f"{r.macro_f1:.4f}", f"{r.fit_seconds:.2f}"] for r in d.itertuples()],
          [230, 50, 80, 80, 70])
    p(f"常规候选先按验证Macro-F1确定参照：{fc['routine_name']}。随后固定它的核、C、标准化/PCA设置及实际数值gamma={fc['strategy_numeric_gamma']:.9g}，再进行下一节自主策略。")

    section("8  葛丰硕部分：针对上装错分的服装自主策略")
    fixed = read(base / "task3/fixed_confusion_pairs.json")
    p("两组目标类别在运行自主策略之前，从常规参照的验证混淆矩阵选定并锁定：" + "；".join(f"{names[a]} / {names[b]}" for a, b in fixed["pairs"]) + "。后续比较与测试均保留这两组，不按结果重新换组。")
    table(["策略", "构造与目的", "原始特征维数"],
          [["hog_shape", "HOG + 行列均值56 + 4×4块均值49 + 前景行跨度28；补充衣身/袖部比例与内部强度", 1429],
           ["hog_multiscale", "HOG(4×4单元)与HOG(7×7单元)拼接；兼顾细边缘和粗轮廓", 1620],
           ["hog_multiscale_shape", "上述多尺度特征再与133维形状/强度特征融合", 1753]], [110, 340, 60])
    p("图像先固定除以255。前景阈值0.10预先约定；跨度取每行最右与最左前景像素的距离，无前景行记0。新增特征不读取标签或测试统计量，StandardScaler/PCA仍只在训练集拟合。PCA的保留方差比例保持不变，实际输出维数可能随表示而变化。")
    d = frame(base / "task3/strategy_comparison.csv")
    table(["策略", "PCA后维数", "Accuracy", "Macro-F1", "耗时/s"],
          [[r.model.replace("strategy_", ""), int(r.dimensions), pct(r.accuracy), f"{r.macro_f1:.4f}", f"{r.fit_seconds:.2f}"] for r in d.itertuples()],
          [210, 70, 80, 80, 70])
    figure(figs / "fashion_strategies.png", "图8  三种自主策略与固定参数参照的验证结果和计算代价。", 215)

    section("9  自主策略：类别收益与易混类别变化")
    changes = frame(base / "task3/strategy_class_changes.csv")
    strategies = frame(base / "task3/strategy_comparison.csv")
    autonomous = strategies[strategies.model != "strategy_reference"]
    best_strategy = autonomous.sort_values("macro_f1", ascending=False, kind="stable").iloc[0].model
    c = changes[changes.model == best_strategy]
    table(["类别", "Precision", "Recall", "F1", "F1变化"],
          [[r.label, f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", f"{r.delta_f1_vs_reference:+.3f}"] for r in c.itertuples()])
    p(f"表中比较对象为自主候选中验证Macro-F1最高的 {best_strategy}，变化量相对于同参数参照。")
    benefit = c[c.delta_f1_vs_reference > 1e-10].label.tolist()
    decline = c[c.delta_f1_vs_reference < -1e-10].label.tolist()
    p("受益类别：" + ("、".join(benefit) or "无") + "。退步类别：" + ("、".join(decline) or "无") + "。总体指标上升不代表每一类都受益，目标类别与其他类别的代价应同时报告。")
    pairs = frame(base / "task3/confusion_pair_comparison.csv")
    pairs = pairs[pairs.model.isin(["strategy_reference", best_strategy])]
    table(["模型", "类别对", "A→B", "B→A", "双向合计"],
          [[r.model.replace("strategy_", ""), f"{r.class_a} / {r.class_b}", r.a_to_b, r.b_to_a, r.both_directions] for r in pairs.itertuples()],
          [150, 180, 60, 60, 60])
    p("上装类别在领部、袖口、衣身宽度与局部纹理上可能接近；单通道28×28图像限制了细节。轮廓与多尺度融合能否减轻目标错分，以表中验证计数为准。错分图支持这些形态观察，但不能据此断言所有剩余错误都是不可避免的标签歧义。")
    for pair in fixed["pairs"]:
        before = pairs[(pairs.model == "strategy_reference") & (pairs.class_a_id == pair[0]) & (pairs.class_b_id == pair[1])].iloc[0]
        after = pairs[(pairs.model == best_strategy) & (pairs.class_a_id == pair[0]) & (pairs.class_b_id == pair[1])].iloc[0]
        p(f"{before.class_a}/{before.class_b} 的双向验证错分由{before.both_directions}变为{after.both_directions}。"
          + ("这一组退步，说明总体提升没有同时解决所有目标混淆。" if after.both_directions > before.both_directions else "这一组有所改善；仍需结合各类F1和总体指标判断。"))

    section("10  Task 3：锁定方案后的最终测试")
    p(f"验证集锁定方案：{fc['selected_name']}。基线、常规参照和最终方案均在同一10000张开发样本上重新拟合，再评价固定2000张官方测试子集。测试阶段只加载模型与预测，不执行fit。")
    table(["模型", "Accuracy", "Macro-F1", "维数", "重训/s"],
          [[r.model, pct(r.accuracy), f"{r.macro_f1:.4f}", int(r.dimensions), f"{r.fit_seconds:.2f}"] for r in ft.itertuples()])
    selected_result, routine_result = ft[ft.model == "selected"].iloc[0], ft[ft.model == "routine"].iloc[0]
    p(f"相对常规参照，测试Accuracy变化{(selected_result.accuracy-routine_result.accuracy)*100:+.2f}个百分点，"
      f"本次重训耗时为其{selected_result.fit_seconds/routine_result.fit_seconds:.2f}倍。"
      "这是本划分下的小幅收益与成本交换，不构成统计显著性结论。")
    paired(base / "task3/baseline_test/confusion_matrix.png", base / "task3/selected_test/confusion_matrix.png", "图9  服装基线（左）与最终模型（右）的测试混淆矩阵。", 235)
    figure(base / "task3/selected_test/errors.png", "图10  最终服装模型的至少8张测试错分图；标注真实和预测类别。", 205)

    section("11  Task 3：分类报告与固定类别对的测试表现")
    preds = frame(base / "task3/selected_test/predictions.csv")
    from sklearn.metrics import precision_recall_fscore_support
    pr, re, f1, sup = precision_recall_fscore_support(preds.true, preds.predicted, labels=np.arange(10), zero_division=0)
    table(["服装类别", "Precision", "Recall", "F1", "Support"],
          [[names[k], f"{pr[k]:.4f}", f"{re[k]:.4f}", f"{f1[k]:.4f}", int(sup[k])] for k in range(10)],
          [170, 90, 90, 90, 70])
    pairs = frame(base / "task3/fixed_pairs_test.csv")
    table(["模型", "验证阶段固定类别对", "A→B", "B→A", "合计"],
          [[r.model, f"{r.class_a} / {r.class_b}", r.a_to_b, r.b_to_a, r.both_directions] for r in pairs.itertuples()],
          [90, 240, 60, 60, 60])
    p("上表类别对在验证阶段已经固定。测试图像只用于解释锁定方案的泛化表现，不据测试的易混排名回头修改策略。完整逐样本预测包含官方测试来源和原始IDX行号，可用其还原任一错例。")

    section("12  新增实验：训练、验证和测试比例对照")
    rv, rt = frame(base / "ratios/validation.csv"), frame(base / "ratios/test_results.csv")
    rows = []
    for dataset in ("digits", "fashion"):
        for r in rv[rv.dataset == dataset].sort_values("n_train").itertuples():
            t = rt[rt.model == r.model].iloc[0]
            rows.append([dataset, f"{r.n_train}/{r.n_validation}/{r.n_test}", pct(r.accuracy), pct(t.accuracy), f"{t.macro_f1:.4f}", f"{r.fit_seconds:.3f}"])
    table(["数据", "训练/验证/测试", "验证Acc", "测试Acc", "测试F1", "耗时/s"], rows,
          [65, 135, 80, 80, 80, 70])
    p("数字固定360张测试样本，分配其余1437张开发样本，约为5:3:2、6:2:2、7:1:2。服装固定10000张开发池与2000张测试子集，开发池内比较6000/4000、7000/3000、8000/2000。各组都固定像素线性C=1。")
    figure(figs / "ratios_digits.png", "图11  数字比例对照：同一批测试样本，各模型保留自己的训练子集。", 215)
    p("验证集样本身份和大小随比例变化，因此验证分数不能单独用于判断最优比例。固定测试集的曲线减少了测试样本变化的干扰，但一次种子仍不足以估计稳定性。")

    section("13  比例实验解释与项目总结")
    figure(figs / "ratios_fashion.png", "图12  服装比例对照：样本量、泛化指标与训练成本。", 230)
    p("比例模型不合并训练+验证重训，否则不同训练比例最后都会使用同一个开发集，无法体现样本分配的影响。主实验的最终模型则按任务书合并重训；两类结果不能混为同一训练规模。")
    p("总体结论：核函数、特征和样本规模的作用依赖数据与参数；HOG增加局部结构表达，也增加处理成本。自主策略应从验证错分出发，并同时检查总体指标与目标类别得失；未超过常规模型的方案也应完整报告。模型是否保留，以预先约定的验证规则决定。")
    p("局限：只有一个固定种子；验证候选较多，可能存在验证集选择偏差；耗时为同机单次墙钟值，受系统负载影响；两个数据集的像素尺度和样本规模不同，不能直接跨数据集比较秒数。报告不声称统计显著或普遍优于其他方法。")

    section("14  运行、校验与提交材料")
    p("安装：python -m pip install -r requirements.txt。将官方四个Fashion-MNIST IDX.gz文件放入datasets/fashion/；digits由sklearn提供，无需读取额外digits.csv.gz。")
    p("完整复现：python run_project.py --stage all --output results/reproduced。正式结果已测试的目录禁止重新validate覆盖；请使用新的输出目录，避免新候选与旧测试混用。")
    p("分阶段：先 --stage validate（所有主实验、策略和比例计划锁定），再 --stage refit，随后 --stage test，最后 --stage report。main.py的三个Task入口也使用统一实验schema，支持validate/refit/test；Task 1只允许validate。")
    p("校验：python verify_project.py。检查训练/验证边界、测试无fit、锁定配置变更拒绝、特征模型保存加载、样本身份与预测对应，以及比例实验同一测试样本。源代码、索引、配置、模型文件、CSV、预测、图表、PDF与报告文本共同组成提交包。")
    p("修订记录：修复服装索引与预测顺序；统一选参/重训/测试配置；固定数值gamma的策略消融与调参分表；测试保留验证阶段选出的类别对；补齐Task 1、两份比例实验、服装自主策略与最终结果；原成员历史材料单独保留，不与本次耗时混用。")
    p("数据与实现参考：sklearn.datasets.load_digits；Fashion-MNIST官方仓库 https://github.com/zalandoresearch/fashion-mnist；scikit-learn SVC/StandardScaler/PCA；scikit-image HOG。上游项目 https://github.com/ggmljs/project2，基于提交61150ab修订。", small)
    p("结果目录：" + str(base), small)
    p("依赖精确版本另见requirements-lock.txt；运行设备与每阶段配置见environment_*.json和run_config_*.json。报告生成时不训练或重新选参。", small)

    def footer(canvas, doc):
        canvas.setFont(font, 7.5)
        canvas.setFillColor(colors.HexColor("#667681"))
        canvas.drawString(42, 23, "SVM 图像分类实验  |  完整结果与复现说明")
        canvas.drawRightString(A4[0] - 42, 23, str(doc.page))
    document = SimpleDocTemplate(str(pdf), pagesize=A4, leftMargin=42, rightMargin=42,
                                 topMargin=36, bottomMargin=38,
                                 title="SVM图像分类实验报告", author="项目二小组")
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "final_report.md").write_text("\n".join(md), encoding="utf-8")
    # A separate, editable-source-grounded excerpt for member 5 is part of every rebuild.
    import pymupdf
    full = pymupdf.open(pdf)
    start = end = None
    bounds_issues = []
    for i, page in enumerate(full):
        compact = "".join(page.get_text().split())
        if "8葛丰硕部分" in compact:
            start = i
        if "12新增实验" in compact:
            end = i - 1
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    x0, y0, x1, y1 = span["bbox"]
                    if x0 < 20 or x1 > page.rect.width - 20 or y1 > page.rect.height - 12:
                        bounds_issues.append({"page": i + 1, "text": span["text"]})
    if start is None or end is None or bounds_issues:
        raise ValueError(f"Report layout/section check failed: {bounds_issues}")
    excerpt = pymupdf.open()
    excerpt.insert_pdf(full, from_page=start, to_page=end)
    excerpt.set_metadata({"title": "葛丰硕：服装自主改进、易混类别与最终评价", "author": "项目二小组"})
    excerpt.save(pdfdir / "member5_report.pdf")
    excerpt.close()
    save = {"pages": len(full), "page_bounds_issues": bounds_issues, "member5_pages": [start + 1, end + 1]}
    (base / "pdf_qa.json").write_text(json.dumps(save, ensure_ascii=False, indent=2), encoding="utf-8")
    full.close()
    print(f"Report generated: {pdf}", flush=True)
    return pdf
