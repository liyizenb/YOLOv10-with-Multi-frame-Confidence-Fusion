import sys
import os
import pandas as pd
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QHBoxLayout,
    QVBoxLayout, QListWidget, QListWidgetItem, QMessageBox, QProgressBar,
    QStatusBar, QMainWindow
)
from PyQt5.QtGui import QPixmap, QIcon
from PyQt5.QtCore import Qt, QSize

import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import warnings
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ── 中文字体设置 ──────────────────────────────────────────────
def setup_chinese_font():
    """设置 matplotlib 中文字体，三级回退方案"""
    chinese_font_names = [
        'SimHei', 'Microsoft YaHei', 'KaiTi', 'SimSun', 'FangSong',
        'STHeiti', 'PingFang SC', 'Heiti SC',
        'WenQuanYi Micro Hei', 'Noto Sans CJK SC',
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in chinese_font_names:
        if name in available:
            plt.rcParams["font.family"] = name
            print(f"[字体] 使用: {name}")
            return True
    try:
        fm._load_fontmanager(try_read_cache=False)
        available = {f.name for f in fm.fontManager.ttflist}
        for name in chinese_font_names:
            if name in available:
                plt.rcParams["font.family"] = name
                print(f"[字体] 重扫后使用: {name}")
                return True
    except Exception as e:
        print(f"[字体] 重扫失败: {e}")
    for path in ["C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc",
                 "C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/simkai.ttf"]:
        if os.path.exists(path):
            try:
                fm.fontManager.addfont(path)
                prop = fm.FontProperties(fname=path)
                plt.rcParams["font.family"] = prop.get_name()
                print(f"[字体] 直接加载: {path}")
                return True
            except Exception as e:
                print(f"[字体] 加载失败 {path}: {e}")
    warnings.warn("未找到中文字体，图表中文可能乱码")
    return False

setup_chinese_font()
plt.rcParams['axes.unicode_minus'] = False

# ── 常量 ─────────────────────────────────────────────────────
SPECIAL    = "?"       # pred 未标注占位符（无机器结果时使用）
CONFIRMED  = "confirmed"   # df 中标记"已人工确认"的列名
LABELS     = ["layer-0", "layer-1", "layer-2"]
DATASETS   = ["type1", "type2", "type3"]
DATA_DIR   = "data"
MACHINE_DIR = "machine_recognized"
RETURN_DIR = "return"


# ── 数据构建 ──────────────────────────────────────────────────
def build_csv_for_dataset_with_machine(dataset_name, data_dir=DATA_DIR, machine_dir=MACHINE_DIR):
    """
    构建初始 DataFrame，包含三列：
      folder  : 文件夹编号 (int)
      pred    : 机器识别结果（无则 SPECIAL）
      confirmed: False  ← 所有行初始均未确认
    同时返回 image_folders 列表和 machine_pred_dict 字典。
    """
    dataset_path = os.path.join(data_dir, dataset_name)
    machine_csv  = os.path.join(machine_dir, f"generalization_{dataset_name}_predictions.csv")

    machine_df = None
    if os.path.exists(machine_csv):
        machine_df = pd.read_csv(machine_csv)
        print(f"[参考] 已加载机器识别结果: {machine_csv}")
    else:
        print(f"[警告] 未找到机器识别结果: {machine_csv}，将使用空预测")

    if not os.path.isdir(dataset_path):
        print(f"[警告] 数据集目录不存在: {dataset_path}")
        return pd.DataFrame(), [], {}

    rows = []
    image_folders = []
    for folder_name in sorted(os.listdir(dataset_path),
                              key=lambda x: int(x) if x.isdigit() else 0):
        folder_path = os.path.join(dataset_path, folder_name)
        if not os.path.isdir(folder_path):
            continue
        imgs = [f for f in os.listdir(folder_path)
                if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        if not imgs:
            continue

        folder_int = int(folder_name)
        pred_val = SPECIAL
        if machine_df is not None:
            match = machine_df[machine_df["folder"] == folder_int]
            if not match.empty:
                pred_val = match.iloc[0]["pred"]

        rows.append({
            "folder":    folder_int,
            "pred":      pred_val,
            "confirmed": False,          # ← 新增：人工确认标记
            "img_count": len(imgs)
        })
        image_folders.append(folder_name)

    df = pd.DataFrame(rows)

    machine_pred_dict = {}
    if machine_df is not None:
        for _, row in machine_df.iterrows():
            machine_pred_dict[int(row["folder"])] = row["pred"]

    return df, image_folders, machine_pred_dict


# ── Viewer ────────────────────────────────────────────────────
class Viewer(QMainWindow):
    def __init__(self, dataset_name, df, image_folders, machine_pred_dict, output_csv,
                 global_total, global_completed_before, dataset_index):
        super().__init__()

        self.dataset_name      = dataset_name
        self.df                = df
        self.image_folders     = image_folders
        self.machine_pred_dict = machine_pred_dict
        self.output_csv        = output_csv
        self.data_dir          = DATA_DIR

        self.global_total    = global_total
        self.global_done     = global_completed_before
        self.dataset_index   = dataset_index
        self.dataset_total   = len(df)

        self.todo_folders  = [str(r["folder"]) for _, r in df.iterrows()]
        # 以 confirmed==False 定位断点，与 pred 内容无关
        self.current_index = self._find_first_unconfirmed(df)
        self.current_folder = None

        self.init_ui()
        self.jump_to_next()

    # ── 断点定位 ──────────────────────────────────────────────
    def _find_first_unconfirmed(self, df):
        """返回第一个尚未人工确认的行的位置索引；全部确认则返回 len(df)"""
        for pos, (_, row) in enumerate(df.iterrows()):
            if not bool(row.get("confirmed", False)):
                return pos
        return len(df)

    # ── 跳转 ──────────────────────────────────────────────────
    def jump_to_next(self):
        if self.current_index >= len(self.todo_folders):
            self.finish_and_plot()
            return
        self.load_folder(self.todo_folders[self.current_index])

    # ── UI ────────────────────────────────────────────────────
    def init_ui(self):
        self.setWindowTitle(f"气生根纠错标注工具（参考机器识别） - {self.dataset_name}")
        self.resize(1200, 780)

        central = QWidget()
        self.setCentralWidget(central)

        self.label_progress = QLabel("")
        self.label_progress.setStyleSheet(
            "font-size: 15px; padding: 8px; font-weight: bold; "
            "background-color: #F0F0F0; border-radius: 4px;"
        )

        self.big_image = QLabel()
        self.big_image.setFixedSize(650, 600)
        self.big_image.setAlignment(Qt.AlignCenter)
        self.big_image.setStyleSheet("border: 2px solid #ccc;")

        self.thumb_list = QListWidget()
        self.thumb_list.setFixedWidth(180)
        self.thumb_list.setIconSize(QSize(100, 100))
        self.thumb_list.itemClicked.connect(self.change_big_image)

        self.label_info = QLabel("加载中...")
        self.label_info.setStyleSheet("font-size: 14px; padding: 6px; font-weight: bold;")

        self.label_machine = QLabel("机器识别结果: （加载中...）")
        self.label_machine.setStyleSheet(
            "font-size: 14px; color: #1565C0; padding: 6px; "
            "background-color: #E3F2FD; border-radius: 4px;"
        )

        self.progress = QProgressBar()
        self.progress.setRange(0, len(self.todo_folders))
        self.progress.setValue(self.current_index)

        self.btn_l0 = QPushButton("layer-0")
        self.btn_l1 = QPushButton("layer-1")
        self.btn_l2 = QPushButton("layer-2")
        for btn in (self.btn_l0, self.btn_l1, self.btn_l2):
            btn.setMinimumHeight(55)
        self.btn_l0.setStyleSheet("background-color: #4CAF50; color: white; font-size: 14px;")
        self.btn_l1.setStyleSheet("background-color: #2196F3; color: white; font-size: 14px;")
        self.btn_l2.setStyleSheet("background-color: #FF9800; color: white; font-size: 14px;")

        self.btn_l0.clicked.connect(lambda: self.write_label("layer-0"))
        self.btn_l1.clicked.connect(lambda: self.write_label("layer-1"))
        self.btn_l2.clicked.connect(lambda: self.write_label("layer-2"))

        hbox = QHBoxLayout()
        hbox.addWidget(self.big_image)
        hbox.addWidget(self.thumb_list)

        button_box = QHBoxLayout()
        button_box.addWidget(self.btn_l0)
        button_box.addWidget(self.btn_l1)
        button_box.addWidget(self.btn_l2)

        vbox = QVBoxLayout(central)
        vbox.addWidget(self.label_progress)
        vbox.addLayout(hbox)
        vbox.addWidget(self.label_info)
        vbox.addWidget(self.label_machine)
        vbox.addWidget(self.progress)
        vbox.addLayout(button_box)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.update_status()

    def update_status(self):
        done  = self.current_index
        total = len(self.todo_folders)
        self.status_bar.showMessage(f"进度: {done}/{total} 已确认")
        self.progress.setValue(done)

        type_short = self.dataset_name
        self.label_progress.setText(
            f"总进度: {self.global_done}/{self.global_total}    "
            f"|    当前: {type_short}    "
            f"|    {type_short} 进度: {done}/{self.dataset_total}"
        )

    def load_folder(self, folder):
        self.current_folder = folder
        folder_path = os.path.join(self.data_dir, self.dataset_name, folder)
        self.thumb_list.clear()

        images = []
        if os.path.isdir(folder_path):
            for x in sorted(os.listdir(folder_path)):
                if x.lower().endswith((".jpg", ".png", ".jpeg")):
                    images.append(os.path.join(folder_path, x))

        for img in images:
            item = QListWidgetItem()
            pix  = QPixmap(img).scaled(100, 100, Qt.KeepAspectRatio)
            item.setIcon(QIcon(pix))
            item.setData(Qt.UserRole, img)
            self.thumb_list.addItem(item)

        if images:
            self.show_big_image(images[0])

        folder_int    = int(folder)
        machine_label = self.machine_pred_dict.get(folder_int, "无")
        self.label_info.setText(f"当前文件夹: {folder}  （共 {len(images)} 张图片）")
        self.label_machine.setText(f"机器识别结果: {machine_label}    （请确认或修改为正确标签）")

    def show_big_image(self, img_path):
        pix = QPixmap(img_path).scaled(650, 600, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.big_image.setPixmap(pix)

    def change_big_image(self, item):
        self.show_big_image(item.data(Qt.UserRole))

    # ── 写入标签 ──────────────────────────────────────────────
    def write_label(self, label):
        folder_int = int(self.current_folder)
        mask = self.df["folder"] == folder_int
        self.df.loc[mask, "pred"]      = label
        self.df.loc[mask, "confirmed"] = True   # ← 标记已人工确认
        self.df.to_csv(self.output_csv, index=False)
        print(f"[写入] folder {folder_int} -> {label}  ({self.dataset_name})")

        self.current_index += 1
        self.global_done   += 1
        self.update_status()
        self.jump_to_next()

    # ── 结束 & 绘图 ───────────────────────────────────────────
    def finish_and_plot(self):
        print(f"=== {self.dataset_name} 纠错标注完成 ===")
        self.df.to_csv(self.output_csv, index=False)
        print(f"结果已保存至: {self.output_csv}")
        self.show_final_dialog()

    def show_final_dialog(self):
        msg = QMessageBox(self)
        msg.setWindowTitle("标注完成")
        msg.setText(f"{self.dataset_name} 的所有样本已确认/修改完成！\n\n点击 OK 查看混淆矩阵。")
        msg.exec_()
        self.plot_confusion_matrix()
        self.close()

    def plot_confusion_matrix(self):
        machine_preds, manual_preds = [], []
        for _, row in self.df.iterrows():
            if not bool(row.get("confirmed", False)):
                continue
            folder_int   = int(row["folder"])
            machine_pred = self.machine_pred_dict.get(folder_int, "unknown")
            if machine_pred != "unknown":
                machine_preds.append(machine_pred)
                manual_preds.append(row["pred"])

        if not machine_preds:
            print("[跳过] 无足够数据绘制混淆矩阵")
            return

        cm   = confusion_matrix(machine_preds, manual_preds, labels=LABELS)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
        fig, ax = plt.subplots(figsize=(7, 6))
        disp.plot(ax=ax, cmap="Blues", values_format="d")
        ax.set_title(f"Confusion Matrix: Machine vs Human Annotation - {self.dataset_name}")
        plt.tight_layout()
        save_path = os.path.join(RETURN_DIR, f"{self.dataset_name}_confusion_matrix.png")
        plt.savefig(save_path, dpi=150)
        print(f"Confusion matrix saved: {save_path}")
        plt.show()


# ── 主流程 ────────────────────────────────────────────────────
def process_all_datasets():
    app = QApplication(sys.argv)

    # 统计全局总数
    global_total   = 0
    dataset_counts = {}
    for ds in DATASETS:
        dataset_path = os.path.join(DATA_DIR, ds)
        count = 0
        if os.path.isdir(dataset_path):
            for folder_name in os.listdir(dataset_path):
                fp = os.path.join(dataset_path, folder_name)
                if os.path.isdir(fp):
                    imgs = [f for f in os.listdir(fp)
                            if f.lower().endswith((".jpg", ".png", ".jpeg"))]
                    if imgs:
                        count += 1
        dataset_counts[ds] = count
        global_total += count
        print(f"[统计] {ds}: {count} 个文件夹")

    completed_before = 0
    for idx, ds in enumerate(DATASETS):
        csv_path = os.path.join(RETURN_DIR, f"{ds}_corrected_labels.csv")

        if os.path.exists(csv_path):
            msg = QMessageBox()
            msg.setWindowTitle("检测到已有标注文件")
            msg.setText(f"检测到 {csv_path} 已存在。\n\n是否继续上次未完成的标注？\n（选择'否'将重新开始）")
            msg.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
            ret = msg.exec_()
            if ret == QMessageBox.Yes:
                df = pd.read_csv(csv_path)
                # 兼容旧版无 confirmed 列的 CSV
                if "confirmed" not in df.columns:
                    df["confirmed"] = False
                dataset_path = os.path.join(DATA_DIR, ds)
                image_folders = [
                    f for f in sorted(os.listdir(dataset_path),
                                      key=lambda x: int(x) if x.isdigit() else 0)
                    if os.path.isdir(os.path.join(dataset_path, f))
                ]
                type_name   = ds
                machine_csv = os.path.join(MACHINE_DIR, f"generalization_{ds}_predictions.csv")
                machine_pred_dict = {}
                if os.path.exists(machine_csv):
                    machine_df = pd.read_csv(machine_csv)
                    for _, row in machine_df.iterrows():
                        machine_pred_dict[int(row["folder"])] = row["pred"]
                # 断点计数：以 confirmed==True 的行数为准
                done_count = int(df["confirmed"].sum())
                print(f"[继续] 已确认 {done_count} 条，从第 {done_count+1} 条开始")
                completed_before = sum(dataset_counts[d] for d in DATASETS[:idx]) + done_count
            else:
                df, image_folders, machine_pred_dict = build_csv_for_dataset_with_machine(ds)
                df.to_csv(csv_path, index=False)
                print(f"[新建] 初始标注文件: {csv_path}")
                completed_before = sum(dataset_counts[d] for d in DATASETS[:idx])
        else:
            df, image_folders, machine_pred_dict = build_csv_for_dataset_with_machine(ds)
            if df.empty:
                print(f"[跳过] {ds} 无数据")
                completed_before += dataset_counts[ds]
                continue
            df.to_csv(csv_path, index=False)
            print(f"[新建] 初始标注文件: {csv_path}")
            completed_before = sum(dataset_counts[d] for d in DATASETS[:idx])

        viewer = Viewer(ds, df, image_folders, machine_pred_dict, csv_path,
                        global_total, completed_before, idx)
        viewer.show()
        app.exec_()
        completed_before += dataset_counts[ds]

    print("\n=== 所有数据集纠错标注完成 ===")
    plot_fresh_vs_correct_confusion()


def plot_fresh_vs_correct_confusion():
    """
    为每个 type 绘制一张 fresh vs correct 混淆矩阵：
      - 行（真实）= fresh 标注结果
      - 列（预测）= correct 标注结果
    需要 return/ 目录下同时存在 *_fresh_labels.csv 和 *_corrected_labels.csv。
    """
    for ds in DATASETS:
        fresh_csv   = os.path.join(RETURN_DIR, f"{ds}_fresh_labels.csv")
        correct_csv = os.path.join(RETURN_DIR, f"{ds}_corrected_labels.csv")

        if not os.path.exists(fresh_csv):
            print(f"[跳过] 未找到 fresh 标注文件: {fresh_csv}")
            continue
        if not os.path.exists(correct_csv):
            print(f"[跳过] 未找到 correct 标注文件: {correct_csv}")
            continue

        fresh_df   = pd.read_csv(fresh_csv)
        correct_df = pd.read_csv(correct_csv)

        # 兼容旧版 CSV
        if "confirmed" not in correct_df.columns:
            correct_df["confirmed"] = False

        # 以 folder 为 key 对齐两个标注结果
        fresh_dict   = {int(r["folder"]): r["pred"]
                        for _, r in fresh_df.iterrows()
                        if r["pred"] != "?"}
        correct_dict = {int(r["folder"]): r["pred"]
                        for _, r in correct_df.iterrows()
                        if bool(r.get("confirmed", False))}

        common_folders = sorted(set(fresh_dict) & set(correct_dict))
        if not common_folders:
            print(f"[跳过] {ds} 无公共已标注文件夹")
            continue

        fresh_preds   = [fresh_dict[f]   for f in common_folders]
        correct_preds = [correct_dict[f] for f in common_folders]

        cm   = confusion_matrix(fresh_preds, correct_preds, labels=LABELS)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
        fig, ax = plt.subplots(figsize=(7, 6))
        disp.plot(ax=ax, cmap="Greens", values_format="d")
        type_short = ds
        ax.set_title(f"Confusion Matrix: Fresh vs Correct - {type_short}")
        ax.set_xlabel("Correct (corrected annotation)")
        ax.set_ylabel("Fresh (from-scratch annotation)")
        plt.tight_layout()
        save_path = os.path.join(RETURN_DIR, f"{ds}_fresh_vs_correct_confusion.png")
        plt.savefig(save_path, dpi=150)
        print(f"Fresh vs Correct confusion matrix saved: {save_path}")
        plt.show()


if __name__ == "__main__":
    os.makedirs(RETURN_DIR, exist_ok=True)
    process_all_datasets()
