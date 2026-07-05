import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "deliverables"
FIGURE_DIR = ROOT / "outputs" / "figures"
CSV_PATH = ROOT / "outputs" / "training_curve_data.csv"
AUDIT_LOG = ROOT / "checkpoints" / "audit_log.jsonl"
MODEL_PATH = ROOT / "checkpoints" / "weights_crack500.model"

OUTPUT_DIR.mkdir(exist_ok=True)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_text(cell, text, bold=False):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    run = paragraph.add_run(text)
    run.bold = bold
    for p in cell.paragraphs:
        p.paragraph_format.space_after = Pt(0)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_table_borders(table):
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = "w:{}".format(edge)
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "6")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "D9E2EC")


def init_doc(title):
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.49)
    section.footer_distance = Inches(0.49)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1

    for style_name, size, color in [
        ("Heading 1", 16, "2E74B5"),
        ("Heading 2", 13, "2E74B5"),
        ("Heading 3", 12, "1F4D78"),
    ]:
        style = styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.font.bold = True
        style.paragraph_format.space_before = Pt(10)
        style.paragraph_format.space_after = Pt(6)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    run = p.add_run(title)
    run.bold = True
    run.font.size = Pt(18)
    run.font.color.rgb = RGBColor.from_string("1F4D78")
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    return doc


def add_meta_table(doc, rows):
    table = doc.add_table(rows=len(rows), cols=2)
    table.autofit = True
    set_table_borders(table)
    for idx, (label, value) in enumerate(rows):
        set_cell_text(table.cell(idx, 0), label, bold=True)
        set_cell_shading(table.cell(idx, 0), "F2F4F7")
        set_cell_text(table.cell(idx, 1), value)
    doc.add_paragraph()
    return table


def add_simple_table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = True
    set_table_borders(table)
    for idx, header in enumerate(headers):
        set_cell_text(table.cell(0, idx), header, bold=True)
        set_cell_shading(table.cell(0, idx), "E8EEF5")
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            set_cell_text(cells[idx], value)
    doc.add_paragraph()
    return table


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(item)


def add_numbered(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.add_run(item)


def add_figure(doc, image_path, caption, width_inches=5.7):
    if not image_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    for run in cap.runs:
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor.from_string("555555")


def read_training_summary():
    rows = []
    if CSV_PATH.exists():
        with CSV_PATH.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

    best = None
    for row in rows:
        if row.get("val_loss"):
            val = float(row["val_loss"])
            if best is None or val < best["val_loss"]:
                best = {
                    "val_loss": val,
                    "global_epoch": int(row["global_epoch"]),
                    "run_id": row["run_id"],
                    "epoch": row["epoch"],
                    "lr": row["lr"],
                }

    last_position = "未记录"
    if AUDIT_LOG.exists():
        last_train = None
        with AUDIT_LOG.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("event") == "train_progress":
                    last_train = record
        if last_train:
            last_position = "第{}轮，step {}/{}，进度 {}%".format(
                last_train.get("epoch"),
                last_train.get("step"),
                last_train.get("total_steps"),
                last_train.get("percent"),
            )

    return {
        "best": best,
        "last_position": last_position,
        "model_exists": MODEL_PATH.exists(),
    }


SUMMARY = read_training_summary()


def add_common_experiment_table(doc):
    best = SUMMARY["best"]
    best_text = "0.301910（全局第 50 个有效 epoch；最近训练段第 18 轮）"
    if best:
        best_text = "{:.6f}（global_epoch={}，run={}，epoch={}）".format(
            best["val_loss"], best["global_epoch"], best["run_id"], best["epoch"]
        )
    add_simple_table(
        doc,
        ["项目", "当前记录"],
        [
            ["数据集", "Crack500：训练 1896，验证 348，测试 1124"],
            ["模型", "CT-CrackSeg，参数量 22.88M，FLOPs 38.9 GMac"],
            ["训练配置", "lr=0.0001，epochs=30，batch_size_tr=2，batch_size_va=1"],
            ["加速设置", "AMP=True，cudnn_benchmark=True"],
            ["最佳验证损失", best_text],
            ["最佳模型", "checkpoints/weights_crack500.model"],
            ["最后日志位置", SUMMARY["last_position"]],
            ["U-Net baseline", "待训练；后续补充相同数据集下的训练曲线和指标"],
        ],
    )


def build_task_book():
    doc = init_doc("课程设计任务书")
    add_meta_table(
        doc,
        [
            ["题目", "基于 CT-CrackSeg 与 U-Net 的路面裂缝分割实验研究"],
            ["学生姓名", "__________"],
            ["专业班级", "__________"],
            ["指导教师", "__________"],
            ["起止时间", "2026 年 7 月"],
        ],
    )

    doc.add_heading("一、设计目的", level=1)
    doc.add_paragraph(
        "本课程设计围绕路面裂缝图像分割任务展开，完成 Crack500 数据集整理、CT-CrackSeg 模型训练、"
        "训练日志审计和结果可视化，并预留 U-Net baseline 对比实验。目标是掌握深度学习语义分割实验的完整流程。"
    )

    doc.add_heading("二、主要任务", level=1)
    add_numbered(
        doc,
        [
            "完成 Crack500 数据集目录整理，保持训练、验证、测试划分一致。",
            "运行 CT-CrackSeg 模型训练，记录训练损失、验证损失、学习率和 checkpoint 信息。",
            "加入进度条与 JSONL 审计日志，保证训练过程可追踪、可复盘。",
            "使用 Matplotlib 绘制训练曲线、学习率变化、最佳验证损失和训练段分界图。",
            "后续补充 U-Net baseline，在相同数据集划分下完成训练与对比。",
        ],
    )

    doc.add_heading("三、技术要求", level=1)
    add_common_experiment_table(doc)
    doc.add_paragraph(
        "说明：当前日志只能支持 loss、学习率、耗时和训练过程图。Precision、Recall、F1、IoU、ROC 等指标需在模型评估阶段"
        "对验证集或测试集进行阈值扫描后补充，不能由 loss 曲线直接反推。"
    )

    doc.add_heading("四、进度安排", level=1)
    add_simple_table(
        doc,
        ["阶段", "工作内容", "状态"],
        [
            ["第 1 阶段", "环境配置、数据集整理、脚本检查", "已完成"],
            ["第 2 阶段", "CT-CrackSeg 训练、加速、日志审计", "已完成主体训练"],
            ["第 3 阶段", "训练曲线可视化与结果分析", "已生成图像，待写入报告"],
            ["第 4 阶段", "U-Net baseline 训练与对比", "待补充"],
            ["第 5 阶段", "完善报告、整理答辩材料", "进行中"],
        ],
    )

    doc.add_heading("五、提交成果", level=1)
    add_bullets(
        doc,
        [
            "课程设计任务书、答辩记录表和课程设计报告。",
            "CT-CrackSeg 训练日志、审计日志、最佳模型权重和训练曲线图。",
            "U-Net baseline 训练结果与对比分析（后续补充）。",
        ],
    )

    doc.save(OUTPUT_DIR / "1-课程设计-任务书-路面裂缝分割.docx")


def build_defense_record():
    doc = init_doc("课程设计答辩记录表")
    add_meta_table(
        doc,
        [
            ["题目", "基于 CT-CrackSeg 与 U-Net 的路面裂缝分割实验研究"],
            ["学生姓名", "__________"],
            ["专业班级", "__________"],
            ["答辩时间", "__________"],
            ["答辩地点", "__________"],
            ["指导教师", "__________"],
        ],
    )

    doc.add_heading("一、设计完成情况", level=1)
    add_bullets(
        doc,
        [
            "已完成 Crack500 数据集整理，训练/验证/测试数量分别为 1896、348、1124。",
            "已完成 CT-CrackSeg 训练记录和最佳模型保存，最佳验证损失为 0.301910。",
            "已新增进度条、审计日志和 Matplotlib 可视化脚本，便于复盘训练过程。",
            "U-Net baseline 尚未完成，报告中保留对应章节和对比表格。"
        ],
    )

    doc.add_heading("二、答辩问题与回答记录", level=1)
    add_simple_table(
        doc,
        ["序号", "教师提问", "学生回答要点"],
        [
            ["1", "为什么选择 CT-CrackSeg 作为主模型？", "该模型结合卷积特征、Transformer 表达和边界感知分支，适合裂缝细长结构分割。"],
            ["2", "如何保证训练过程可追踪？", "通过 loss_log.txt 和 audit_log.jsonl 同时记录 epoch、loss、lr、进度、耗时和 checkpoint 事件。"],
            ["3", "当前结果能否直接说明 F1 较高？", "不能。当前已有验证损失曲线，F1/IoU 需后续使用模型推理并统计 TP/FP/TN/FN。"],
            ["4", "U-Net baseline 的作用是什么？", "作为经典分割网络对照组，在相同数据集上评估 CT-CrackSeg 的改进效果。"],
            ["5", "补充问题", "__________"],
        ],
    )

    doc.add_heading("三、答辩评价", level=1)
    add_simple_table(
        doc,
        ["评价项目", "记录"],
        [
            ["工作量", "完成主模型训练、日志改造和可视化；U-Net 对比待补充。"],
            ["方法掌握", "能够说明数据集划分、模型结构、训练配置和结果曲线含义。"],
            ["存在不足", "尚需完成测试集指标计算和 U-Net baseline 对比。"],
            ["教师评语", "__________"],
            ["成绩", "__________"],
        ],
    )

    doc.save(OUTPUT_DIR / "2-课程设计答辩记录表-路面裂缝分割.docx")


def build_report():
    doc = init_doc("课程设计报告")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("基于 CT-CrackSeg 与 U-Net 的路面裂缝分割实验研究")
    run.bold = True
    run.font.size = Pt(16)
    p = doc.add_paragraph("学生姓名：__________    专业班级：__________    指导教师：__________")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    doc.add_heading("摘要", level=1)
    doc.add_paragraph(
        "本文围绕 Crack500 路面裂缝数据集开展图像分割实验。当前已完成 CT-CrackSeg 模型训练、训练进度可视化和审计日志记录，"
        "最佳验证损失达到 0.301910。实验中保留了断电和重启前后的日志记录，并使用 Matplotlib 生成训练损失、验证损失、"
        "学习率和训练段分界图。后续将补充 U-Net baseline，并在相同数据集划分下完成指标对比。"
    )

    doc.add_heading("1 课题背景", level=1)
    doc.add_paragraph(
        "路面裂缝检测是道路养护和交通基础设施管理中的重要任务。传统人工巡检效率较低，深度学习语义分割方法能够对裂缝区域进行像素级识别，"
        "为后续病害评估提供基础。CT-CrackSeg 是一种包含卷积、Transformer 和边界感知思想的裂缝分割模型，适合处理细长、边界复杂的裂缝目标。"
    )

    doc.add_heading("2 数据集与实验配置", level=1)
    add_common_experiment_table(doc)

    doc.add_heading("3 方法设计", level=1)
    doc.add_paragraph(
        "本实验主模型采用 CT-CrackSeg。模型训练阶段使用 Dice+BCE 类损失，并保留边界分支损失；训练过程加入 tqdm 进度条、"
        "AMP 混合精度和 cudnn benchmark，以提升观察性和训练速度。"
    )
    add_figure(doc, ROOT / "figures" / "model.png", "图 1  CT-CrackSeg 网络结构示意图", 5.9)
    doc.add_paragraph(
        "U-Net baseline 将作为第二个算法进行补充。后续训练时应使用同一 Crack500 划分、相同输入预处理和统一评估指标，"
        "以保证对比公平。"
    )

    doc.add_heading("4 日志审计与可视化", level=1)
    doc.add_paragraph(
        "训练过程保留两类日志：loss_log.txt 用于记录每轮训练/验证损失，audit_log.jsonl 用于机器可读审计，记录时间、阶段、"
        "epoch、step、loss、val_loss、lr、耗时和事件类型。日志显示多次训练启动后数据持续追加，没有覆盖原有记录。"
    )
    add_figure(doc, FIGURE_DIR / "training_validation_loss.png", "图 2  训练损失与验证损失变化曲线", 5.9)
    add_figure(doc, FIGURE_DIR / "best_val_loss.png", "图 3  累计最佳验证损失变化曲线", 5.8)
    add_figure(doc, FIGURE_DIR / "learning_rate.png", "图 4  学习率变化曲线", 5.8)
    add_figure(doc, FIGURE_DIR / "run_segments_loss.png", "图 5  按训练段划分的验证损失曲线", 5.8)
    add_figure(doc, FIGURE_DIR / "epoch_time.png", "图 6  验证阶段耗时统计", 5.8)

    doc.add_heading("5 当前实验结果分析", level=1)
    doc.add_paragraph(
        "从训练曲线看，模型验证损失由初期 0.689278 逐步下降，最近训练段第 18 轮达到当前最佳验证损失 0.301910。"
        "第 19 轮后验证损失出现小幅波动，说明模型已经进入较稳定的收敛阶段，继续训练的收益可能有限。"
    )
    add_simple_table(
        doc,
        ["观察项", "结论"],
        [
            ["收敛趋势", "训练损失和验证损失整体下降，说明模型已学到裂缝分割特征。"],
            ["最佳点", "当前最佳验证损失为 0.301910，对应最佳权重已保存。"],
            ["断电影响", "日志保留了断电/重启前后的训练段，可用于复盘。"],
            ["指标限制", "当前 loss 不能直接替代 F1、IoU、Precision、Recall。"],
        ],
    )

    doc.add_heading("6 U-Net baseline 预留内容", level=1)
    doc.add_paragraph("本节用于后续补充 U-Net 训练和对比结果。建议保持与 CT-CrackSeg 相同的数据集划分。")
    add_simple_table(
        doc,
        ["模型", "训练状态", "最佳验证损失", "Precision", "Recall", "F1", "IoU", "备注"],
        [
            ["CT-CrackSeg", "已训练", "0.301910", "待测试集评估", "待测试集评估", "待测试集评估", "待测试集评估", "最佳模型已保存"],
            ["U-Net", "待训练", "待补充", "待补充", "待补充", "待补充", "待补充", "使用相同 Crack500 划分"],
        ],
    )

    doc.add_heading("7 总结", level=1)
    doc.add_paragraph(
        "本阶段已完成 CT-CrackSeg 的主要训练、日志审计和可视化分析，形成了可用于计划书和报告的过程证据。"
        "后续重点是补充 U-Net baseline，并通过测试集阈值扫描计算 Precision、Recall、F1、IoU 和 ROC/PR 曲线，完成两种算法的定量对比。"
    )

    doc.add_heading("参考资料", level=1)
    add_bullets(
        doc,
        [
            "Huaqi Tao 等：A Convolutional-Transformer Network for Crack Segmentation with Boundary Awareness, ICIP 2023.",
            "开源项目：HqiTao/CT-crackseg。",
            "数据集来源：fyangneil/pavement-crack-detection，Crack500 数据集。",
        ],
    )

    doc.save(OUTPUT_DIR / "3-课程设计-课程设计报告-路面裂缝分割.docx")


def main():
    build_task_book()
    build_defense_record()
    build_report()
    print("Created documents in {}".format(OUTPUT_DIR))


if __name__ == "__main__":
    main()
