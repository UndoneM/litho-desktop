"""波像差编辑器。只有接受时才返回完整的新配置。"""
from copy import deepcopy
import numpy as np
from PySide6 import QtWidgets as Q
from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QLabel
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import litho.core.config as config
import litho.imaging.zernike as z
from litho.imaging.slit_profile import parse_weights, resize_map, sample_positions, sampling_text
from litho.ui.imaging.slit_profile_ui import SlitEditor
from litho.ui.ui_terms import FIELD_TIPS


def number(item):
    v = float(item.text())
    if not np.isfinite(v):
        raise ValueError("请输入有限数值")
    return v


def put(table,i,j,value):
    table.setItem(i,j,Q.QTableWidgetItem(str(float(value)) if value else "0"))


class Editor(Q.QDialog):
    def __init__(self,parent,c):
        super().__init__(parent)
        if Q.QApplication.platformName() == "offscreen":
            if "Microsoft YaHei UI" not in QFontDatabase.families():
                QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
            if "Microsoft YaHei UI" in QFontDatabase.families():
                self.setFont(QFont("Microsoft YaHei UI", 9))
        self.base = deepcopy(c)
        self.setWindowTitle("计算光刻研究工具 · 波像差与视场")
        self.resize(1140,790)
        self.na = float(c.get("na",.33))
        self.wl = float(c.get("wavelength",13.5))
        self.slit_width = self.base.get("slit_width",2.5)
        self.map_on = self.base.get("slit_map_on",False)
        self.map_column = self.base.get("slit_column",7)
        self.result_config = None
        root = Q.QVBoxLayout(self)
        line = Q.QHBoxLayout()
        root.addLayout(line)
        self.on = Q.QCheckBox("启用像差")
        self.on.setToolTip(FIELD_TIPS["aberration_on"])
        self.on.setChecked(c.get("aberration_on",True))
        self.scan = Q.QCheckBox("扫描积分")
        self.scan.setChecked(c.get("scan_on",True))
        self.count = Q.QSpinBox()
        limits = next(field[3:] for _,fields in config.groups for field in fields if field[0]=="scan_count")
        self.count.setRange(*limits)
        self.count.setKeyboardTracking(False)
        self.count.setValue(c.get("scan_count",5))
        self.profile = Q.QComboBox()
        for key,label in zip(("gauss","flat","trap","custom"),("高斯","均匀","梯形","自定义")):
            self.profile.addItem(label,key)
        self.profile.setCurrentIndex(max(0,self.profile.findData(c.get("profile","gauss"))))
        self.profile.setToolTip("选择“自定义”可在系数表上方输入每个积分点的相对光强。")
        if self.map_on:
            self.profile.setItemText(self.profile.currentIndex(),"二维光强")
            for widget in (self.profile,self.count):
                widget.setEnabled(False)
                widget.setToolTip("请在主界面编辑二维光强和积分点数。")
        self.spacing = QLabel()
        self.spacing.setWordWrap(True)
        self.pick = Q.QComboBox()
        self.pick.setSizeAdjustPolicy(Q.QComboBox.AdjustToContents)
        self.focus = Q.QDoubleSpinBox()
        self.focus.setRange(-1e6,1e6)
        self.focus.setDecimals(4)
        self.focus.setValue(c.get("focus",0))
        self.focus.setToolTip("这里的离焦量只移动预览焦面，表中的 Z4 离焦系数保持不变。")
        for widget in (self.on,self.scan,QLabel("积分点数"),self.count,QLabel("狭缝光强"),self.profile):
            line.addWidget(widget)
        line.addSpacing(10)
        line.addWidget(self.spacing,1)
        self.button(line,"刷新预览",self.preview)
        self.button(line,"清空系数",self.clear_coeff)
        split = Q.QSplitter()
        root.addWidget(split,1)
        left = Q.QWidget()
        left.setMinimumWidth(300)
        column = Q.QVBoxLayout(left)
        column.setContentsMargins(0,0,0,0)
        self.slit = SlitEditor()
        self.slit.title.setWordWrap(True)
        self.slit.plot.slit_width = self.slit_width
        column.addWidget(self.slit)
        self.table = Q.QTableWidget(65,0)
        self.table.setVerticalHeaderLabels(["积分权重"]+[f"Z{i+1} ({n},{m})" for i,(n,m) in enumerate(z.MODES)])
        self.table.verticalHeaderItem(0).setToolTip("在主界面编辑二维光强。" if self.map_on else
                                                   "按相对光强自动归一化，仅供核对。选择“自定义”在上方编辑。")
        self.table.setToolTip("列标题为各场相对狭缝中心的像方 Y 偏移。首行为自动归一化的积分权重。\n"
                              "行标题为 Fringe 编号与 (n,m)。n 为径向阶数，|m| 为角向频率。")
        for i,term in enumerate(("活塞（Piston）", "X 向倾斜（X Tilt）", "Y 向倾斜（Y Tilt）",
                                 "离焦（Defocus）", "0° 像散（Astigmatism）", "45° 像散（Astigmatism）",
                                 "X 向彗差（X Coma）", "Y 向彗差（Y Coma）", "初级球差（Spherical Aberration）"),1):
            self.table.verticalHeaderItem(i).setToolTip(term)
        column.addWidget(self.table,1)
        split.addWidget(left)
        split.setCollapsible(0,False)
        self.tabs = Q.QTabWidget()
        split.addWidget(self.tabs)
        split.setSizes([576,534])
        self.plot,self.atlas,self.arc = [FigureCanvasQTAgg(Figure(figsize=(5,4),layout="constrained")) for _ in range(3)]
        main = self.page("波前与几何光斑")
        preview_line = Q.QHBoxLayout()
        main.addLayout(preview_line)
        preview_line.addWidget(QLabel("预览场"))
        preview_line.addWidget(self.pick,1)
        preview_line.addWidget(QLabel("预览离焦量 / nm"))
        preview_line.addWidget(self.focus)
        main.addWidget(self.plot,1)
        self.stats = QLabel()
        self.stats.setWordWrap(True)
        main.addWidget(self.stats)
        inv = Q.QHBoxLayout()
        main.addLayout(inv)
        self.inputs = []
        for name in "XYZ":
            inv.addWidget(QLabel(name))
            box = Q.QLineEdit("0")
            self.inputs.append(box)
            inv.addWidget(box)
        self.last = Q.QSpinBox()
        self.last.setRange(4,64)
        self.last.setPrefix("至 Z")
        inv.addWidget(self.last)
        self.button(inv,"读当前",self.read_xyz)
        self.button(inv,"反算替换该场",self.solve)
        self.note(main,"XYZ 单位 nm。X、Y 为名义面质心，Z 为近轴最小弥散焦移。Z2–4 唯一，更多项取最小 RMS 等效解，无法确定真实镜面。反算保留活塞。")
        atlas = self.page("Fringe Zernike 图谱")
        atlas.addWidget(self.atlas,1)
        self.note(atlas,"从左到右、从上到下为 Z1–64。各图独立对称色标，红正蓝负。点击定位系数。")
        self.atlas.mpl_connect("button_press_event",self.select_mode)
        arc = self.page("六镜调节与弧场像差")
        self.mirrors = Q.QTableWidget(2,6)
        self.mirrors.setHorizontalHeaderLabels([f"M{i}" for i in range(1,7)])
        self.mirrors.setVerticalHeaderLabels(["倾斜 nm","弯曲 nm"])
        self.mirrors.horizontalHeader().setSectionResizeMode(Q.QHeaderView.ResizeMode.Stretch)
        self.mirrors.setFixedHeight(96)
        arc.addWidget(self.mirrors)
        self.set_controls(np.zeros((6,2)))
        bar = Q.QHBoxLayout()
        arc.addLayout(bar)
        self.col = Q.QSpinBox()
        self.col.setRange(1,13)
        self.col.setValue(self.map_column if self.map_on else 7)
        self.col.setPrefix("列 ")
        self.col.setToolTip("选择 M6 补偿和写入的弧场列。二维光强的曝光列由主界面选定。")
        bar.addWidget(self.col)
        self.button(bar,"归零",self.reset_controls)
        self.button(bar,"M6 补偿该列",lambda:self.fit(False))
        self.button(bar,"全弧优化",lambda:self.fit(True))
        self.button(bar,"写入所选列",self.apply_arc)
        arc.addWidget(self.arc,1)
        self.arc_stats = QLabel()
        self.arc_stats.setWordWrap(True)
        arc.addWidget(self.arc_stats)
        self.note(arc,"六镜光束足迹采用简化模型，每面反射镜的调节范围为 ±1 nm，仅影响 Z2 和 Z4。各列等权，列内按各自的光强分布积分。未导入弧场增量时，各列共用同一组视场数据。调节结果仅供预览，点击“写入所选列”后替换对应的逐场增量。")
        self.trace_on = bool(c.get("trace_on")) and not c.get("_trace_applied")
        if self.trace_on:
            self.trace_page()
        self.note(root,"设计系数（nm）= 公共 + 场增量。满圆瞳基函数的 RMS 为 1。关闭扫描取中心插值，更改场数时重新插值。编辑后点刷新。波前与弧场显示设计值，像差开关影响曝光与积分预览。"
                  + ("光路追迹增量单列在「参考处方」页，未计入设计 PSF 或 XYZ 反算。" if self.trace_on else ""))
        self.note(root,"点扩散函数（PSF）采用标量均匀瞳模型，忽略光源扩展、偏振和切趾（Apodization）。几何落点为近轴估计。大斜率或大离焦可导致 FFT 混叠，结果不代表设备规格。")
        buttons = Q.QDialogButtonBox()
        buttons.addButton("确定",Q.QDialogButtonBox.AcceptRole)
        buttons.addButton("取消",Q.QDialogButtonBox.RejectRole)
        buttons.accepted.connect(lambda:self.run(self.save))
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.fill(self.base)
        self.sync_profile(load=self.base.get("weights",[]))
        if not self.map_on:
            self.profile.currentIndexChanged.connect(self.sync_profile)
            self.slit.edited.connect(self.show_weights)
        self.scan.toggled.connect(self.sync_profile)
        if self.trace_on:
            self.scan.toggled.connect(self.auto_preview)
            self.on.toggled.connect(self.auto_preview)
        self.count.valueChanged.connect(self.resize_fields)
        self.pick.currentIndexChanged.connect(self.auto_preview)
        self.tabs.currentChanged.connect(self.auto_preview)
        self.auto_preview()

    def button(self,layout,label,fn):
        b = Q.QPushButton(label)
        b.setAutoDefault(False)
        b.clicked.connect(lambda:self.run(fn))
        layout.addWidget(b)

    def run(self,fn):
        try:
            fn()
        except (ValueError,TypeError,OverflowError,ArithmeticError,np.linalg.LinAlgError) as exc:
            Q.QMessageBox.warning(self,"请检查输入","请检查系数、权重和光学参数。\n"+str(exc))

    def page(self,title):
        w = Q.QWidget()
        self.tabs.addTab(w,title)
        return Q.QVBoxLayout(w)

    def note(self,layout,text):
        label = QLabel(text)
        label.setWordWrap(True)
        layout.addWidget(label)

    def sync_profile(self,*,load=None):
        n = self.count.value()
        enabled = self.scan.isChecked()
        sampling = sampling_text(n,self.slit_width) if enabled else "扫描积分已关闭，仅取中心 Y = 0 mm"
        self.spacing.setText(f"像方缝宽 {self.slit_width:g} mm · {sampling}")
        if self.map_on:
            # 主界面管理二维矩阵。此处仅显示局部曝光列，不把该列写回一维配置。
            self.slit.text.hide()
            self.slit.text.setEnabled(False)
            x = 2*(self.map_column-7)
            self.slit.title.setText(f"第 {self.map_column} 列 · X = {x:g} mm · −Y → +Y · {n} 点")
            self.slit.note.setText("每列自动归一化。请在主界面编辑二维光强。")
            self.slit.plot.display(z.arc_weights(self.base)[:,self.map_column-1].tolist())
        else:
            profile = self.profile.currentData()
            reveal = profile=="custom" and self.slit.profile!="custom"
            if reveal and load is None and self.slit.error:
                # 预设保存的原始光强可能与当前点数不同，按原始序列重新采样。
                load = self.slit.weights() or None
            elif profile=="custom" and self.slit.error and n!=self.slit.count:
                # 允许先粘贴新序列，再把积分点数调到与它匹配。
                try:
                    load = parse_weights(self.slit.text.toPlainText(),n)
                except ValueError:
                    pass
            self.slit.sync(profile,n,enabled,load=load)
            self.slit.title.setText(f"相对光强 · −Y → +Y · {n} 点 · 自动归一化")
            self.slit.text.setPlaceholderText(f"输入 {n} 个非负数，用空格、逗号或换行分隔，至少一项为正。")
            if reveal and enabled and self.isVisible():
                self.slit.text.setFocus()
                self.slit.text.selectAll()
        self.show_weights()

    def auto_preview(self):
        # 输入过程中由光强编辑区就地提示，切换场或页签时不要弹出模态错误框。
        self.pick.setToolTip(self.pick.currentData(Qt.ToolTipRole))
        tab = self.tabs.currentIndex()
        if tab in (0,2) and (tab==2 or self.scan.isChecked()) and self.slit.profile=="custom" and self.slit.error:
            return
        self.run(self.preview)

    def show_weights(self):
        # 第 0 行仅展示比例。预设和未完成的输入都不能改写保存的自定义值。
        n = self.count.value()
        self.table.setRowHidden(0,not self.scan.isChecked() and not self.map_on)
        if self.map_on or self.slit.profile=="custom":
            weights = self.slit.plot.fractions
        else:
            weights = [w for _,w,_ in z.fields(dict(profile=self.slit.profile,scan_count=n))]
        for j in range(1,n+1):
            item = self.table.item(0,j)
            item.setText(f"{weights[j-1]:.3%}" if weights else "—")

    def fill(self,c):
        n = self.count.value()
        self.field_source = c.get("field_coeff",[]) or [[0]*64]
        a = np.vstack([c.get("coeff",[0]*64),z.resample(self.field_source,n)])
        self.table.setColumnCount(n+1)
        self.table.setHorizontalHeaderItem(0,Q.QTableWidgetItem("公共"))
        for j,v in enumerate(a):
            item = Q.QTableWidgetItem()
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable if j else Qt.NoItemFlags)
            self.table.setItem(0,j,item)
            for i,u in enumerate(v):
                put(self.table,i+1,j,u)
        self.spacing.setToolTip("各点位于等宽分区的中心。Y 为相对狭缝中心线的像方偏移，H = 2Y / 缝宽。")
        with QSignalBlocker(self.pick):
            self.pick.clear()
            for i,y in enumerate(sample_positions(n,self.slit_width)):
                offset = f"{y:+.5g}" if y else "0"
                label = f"场 {i+1}  Y = {offset} mm"
                tip = f"场 {i+1} · 像方 Y = {offset} mm（相对狭缝中心）\n归一化坐标 H={(2*i+1-n)/n:+.6g}"
                self.pick.addItem(label)
                self.pick.setItemData(i,tip,Qt.ToolTipRole)
                header = Q.QTableWidgetItem(f"场 {i+1}\nY {offset} mm")
                header.setToolTip(tip)
                self.table.setHorizontalHeaderItem(i+1,header)
            self.pick.setCurrentIndex(n//2)
        header = self.table.horizontalHeader()
        for i in range(n+1):
            self.table.setColumnWidth(i,max(72,header.sectionSizeHint(i)))

    def coefficients(self):
        return [[number(self.table.item(i,j)) for i in range(1,65)]
                for j in range(self.table.columnCount())]

    def config(self,*,arc=False):
        custom = not self.map_on and self.slit.profile=="custom" and (arc or self.scan.isChecked())
        if custom and self.slit.error:
            self.slit.text.setFocus()
            raise ValueError("请检查自定义狭缝光强。"+self.slit.error)
        c = deepcopy(self.base)
        a = self.coefficients()
        c.update(scan_count=len(a)-1,scan_on=self.scan.isChecked(),aberration_on=self.on.isChecked(),
                 coeff=a[0],field_coeff=a[1:])
        if not self.map_on:
            c.update(profile=self.profile.currentData(),weights=list(self.slit.values) if custom else self.slit.weights())
            if c.get("slit_map") and len(c["slit_map"])!=c["scan_count"]:
                c["slit_map"] = resize_map(c["slit_map"],c["scan_count"])
        return c

    def resize_fields(self,n):
        old = self.table.columnCount()-1
        if self.map_on:
            with QSignalBlocker(self.count):
                self.count.setValue(old)
            return
        try:
            if self.base.get("arc_delta") is not None:
                raise ValueError("外部弧场数据的行数固定")
            a = self.coefficients()
            # 连续调点数时始终从最后手工编辑的场增量插值，避免反复降采样丢失峰值。
            if not np.array_equal(a[1:],z.resample(self.field_source,old)):
                self.field_source = a[1:]
            self.fill(dict(coeff=a[0],field_coeff=self.field_source))
        except ValueError as exc:
            with QSignalBlocker(self.count):
                self.count.setValue(old)
            Q.QMessageBox.warning(self,"无法调整场数",str(exc))
            return
        self.sync_profile()
        self.auto_preview()

    def save(self):
        c = self.config()
        z.fields(c)
        self.result_config = c
        self.accept()

    def clear_coeff(self):
        self.field_source = [[0]*64]
        for j in range(self.table.columnCount()):
            for i in range(1,65):
                put(self.table,i,j,0)
        self.preview()

    def current(self):
        c = self.config()
        return np.add(c["coeff"],c["field_coeff"][self.pick.currentIndex()])

    def read_xyz(self):
        for box,v in zip(self.inputs,z.xyz(self.current(),self.na)):
            box.setText(str(v))

    def solve(self):
        a = z.inverse([number(box) for box in self.inputs],self.na,self.last.value())
        delta = a-self.config()["coeff"]
        for i in range(1,64):
            put(self.table,i+1,self.pick.currentIndex()+1,delta[i])
        self.preview()

    def select_mode(self,event):
        if event.inaxes:
            i = self.atlas.figure.axes.index(event.inaxes)
            self.table.setCurrentCell(i+1,self.pick.currentIndex()+1)
            self.table.setFocus()

    def trace_page(self):
        page = self.page("参考处方 · 光路增量")
        self.note(page, "CN114217512B 六镜参考处方 · 固定 4×、NA 0.33。中心场追迹满瞳，受限场点"
                  "按实际瞳坐标拟合，外环高阶有不确定性。以零位为基准，使用固定参考球，结果仅供模型比较，未经实机标定。")
        self.trace_pick = Q.QComboBox()
        self.trace_pick.setModel(self.pick.model())
        self.trace_pick.setCurrentIndex(self.pick.currentIndex())
        self.trace_pick.setToolTip("采用所选场的归一化缝内坐标 H，参考处方的 H = ±1 对应中心线两侧 ±1 mm。")
        page.addWidget(self.trace_pick)
        self.trace_plot = FigureCanvasQTAgg(Figure(figsize=(4, 3), layout="constrained"))
        page.addWidget(self.trace_plot, 2)
        self.trace_stats = QLabel()
        self.trace_stats.setWordWrap(True)
        page.addWidget(self.trace_stats)
        self.trace_table = Q.QTableWidget(0, 3)
        self.trace_table.setHorizontalHeaderLabels(["输入 / nm", "追迹 Δ / nm", "合计 / nm"])
        self.trace_table.horizontalHeader().setSectionResizeMode(Q.QHeaderView.Stretch)
        self.trace_table.setEditTriggers(Q.QAbstractItemView.NoEditTriggers)
        page.addWidget(self.trace_table, 1)
        self.note(page, "输入受像差开关控制，追迹增量独立生效。合计仅用于核对该场的曝光波前，"
                  "不含扫描补偿或预览离焦。此页只读，保存时不会将追迹量写入设计系数。")
        self.trace_pick.activated.connect(self.pick.setCurrentIndex)

    def draw_trace(self):
        from litho.imaging.mirror_trace import wave_delta

        self.trace_table.setRowCount(0)
        self.trace_stats.clear()
        fig = self.trace_plot.figure
        fig.clear()
        self.trace_plot.draw_idle()
        index = self.pick.currentIndex()
        self.trace_pick.setEnabled(self.scan.isChecked())
        x = 2.*(self.map_column-7) if self.map_on else 0.
        # 逐场波前与积分权重无关，允许在自定义权重尚未填完时检查。
        n = self.count.value()
        h = (2*index+1-n)/n if self.scan.isChecked() else 0.
        self.trace_pick.setPlaceholderText("关闭扫描 · 中心插值")
        self.trace_pick.setCurrentIndex(index if self.scan.isChecked() else -1)
        base = np.zeros(64)
        if self.on.isChecked():
            rows = self.coefficients()
            field = rows[index+1] if self.scan.isChecked() else z.resample(rows[1:],1)[0]
            base = np.add(rows[0],field)
        try:
            delta = wave_delta(self.base, x_mm=x, slit=h)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            self.trace_stats.setText(f"追迹失败 · {exc}")
            return
        total = base + delta
        self.trace_stats.setText(f"X = {x:g} mm · H = {h:+.5g} · 去活塞 RMS   "
                                 f"增量 {np.linalg.norm(delta[1:]):.5g} nm   合计 {np.linalg.norm(total[1:]):.5g} nm")
        self.trace_table.setRowCount(64)
        self.trace_table.setVerticalHeaderLabels([f"Z{i+1}" for i in range(64)])
        for i, values in enumerate(zip(base, delta, total)):
            for j, value in enumerate(values):
                self.trace_table.setItem(i,j,Q.QTableWidgetItem(f"{value:.7g}"))
        v,u = np.mgrid[-1:1:121j,-1:1:121j]
        r = np.hypot(u,v)
        opd = np.where(r<=1, z.wave(r,np.arctan2(v,u),delta)-delta[0], np.nan)
        limit = max(1e-12, np.nanmax(abs(opd)))
        ax = fig.subplots()
        image = ax.imshow(opd, origin="lower", extent=(-1,1,-1,1), cmap="RdBu_r",
                          vmin=-limit, vmax=limit)
        fig.colorbar(image, ax=ax, label="ΔOPD / nm")
        self.trace_plot.draw_idle()

    def preview(self):
        tab = self.tabs.currentIndex()
        if tab==3:
            return self.draw_trace()
        if tab==2:
            return self.draw_arc()
        y,x = np.mgrid[-1:1:121j,-1:1:121j]
        r,t = np.hypot(x,y),np.arctan2(y,x)
        if tab==1:
            if not self.atlas.figure.axes:
                fig = self.atlas.figure
                fig.clear()
                fig.set_layout_engine(None)
                fig.subplots_adjust(.01,.01,.99,.99,.04,.04)
                for i,ax in enumerate(fig.subplots(8,8).flat):
                    b = z.wave(r,t,np.eye(64)[i])
                    m = abs(b).max()
                    ax.imshow(np.where(r<=1,b,np.nan),origin="lower",cmap="RdBu_r",vmin=-m,vmax=m)
                    ax.text(0,.8,str(i+1),transform=ax.transAxes,fontsize=8)
                    ax.axis("off")
                self.atlas.draw_idle()
            return
        tip = self.pick.currentData(Qt.ToolTipRole)
        self.stats.setToolTip(tip+"\n波前均方根（RMS，Root Mean Square）按满圆瞳计算，去除 Z1 活塞项，保留 Z2–64。")
        self.plot.setToolTip(tip+"\n左上为去除活塞项后的光程差（OPD），右上为几何光斑。\n"
                             "左下为当前场的 PSF，右下为各场 PSF 的扫描加权和。")
        c = self.config()
        a = np.add(c["coeff"],c["field_coeff"][self.pick.currentIndex()])
        fs = z.fields(c)
        focus = self.focus.value()
        im,pitch = z.psf(a,self.na,self.wl,focus)
        total = np.zeros_like(im)
        grouped = {}
        drift = np.array([self.base.get(k,0.) for k in ("drift_x","drift_y","scan_tilt")])
        for pos,w,b in fs:
            key = (tuple(b),*tuple(pos*drift))
            grouped[key] = grouped.get(key,0.) + w
        for (b,dx,dy,dz),w in grouped.items():
            if w:
                same = not (dx or dy or dz) and np.array_equal(a,b)
                total += w*(im if same else z.psf(b,self.na,self.wl,focus+dz,shift=(dx,dy))[0])
        fig = self.plot.figure
        fig.clear()
        wave,spot,one,many = fig.subplots(2,2).flat
        opd = z.wave(r,t,a)-a[0]
        m = max(1e-12,abs(opd[r<=1]).max())
        wave.imshow(np.where(r<=1,opd,np.nan),origin="lower",extent=(-1,1,-1,1),cmap="RdBu_r",vmin=-m,vmax=m)
        wave.set_title(f"OPD ±{m:.3g} nm")
        u,v,_ = z.rays(a,self.na,focus)
        spot.scatter(u,v,s=1,alpha=.45)
        spot.set_aspect("equal",adjustable="datalim")
        spot.set_title("XY / nm")
        half = len(im)*pitch/2
        for ax,data,title in ((one,im,"PSF"),(many,total,"Σ w PSF")):
            ax.imshow(np.sqrt(data),origin="lower",extent=(-half,half,-half,half),cmap="inferno")
            ax.set_title(title+"  (√I, nm)")
            span = min(half,max(15*pitch,abs(u).max()*1.2,abs(v).max()*1.2))
            if ax is many:
                # 积分图覆盖离轴场，避免只按当前场裁切。
                yy,xx = np.where(data>data.max()*.01)
                span = min(half,max(span,(np.max(abs(np.r_[yy,xx]-(len(im)-1)/2))+4)*pitch))
            ax.set(xlim=(-span,span),ylim=(-span,span))
        X,Y,Z = z.xyz(a,self.na)
        self.stats.setText(f"{self.pick.currentText()}    去活塞 RMS {np.linalg.norm(a[1:]):.5g} nm\n"
                           f"质心 X {X:.5g} nm    Y {Y:.5g} nm    焦移 Z {Z:.5g} nm")
        self.plot.draw_idle()

    def set_controls(self,ctrl):
        for j,row in enumerate(ctrl):
            for i,v in enumerate(row):
                put(self.mirrors,i,j,v)

    def reset_controls(self):
        self.set_controls(np.zeros((6,2)))
        self.draw_arc()

    def controls(self):
        a = np.array([[number(self.mirrors.item(i,j)) for i in range(2)] for j in range(6)])
        if abs(a).max()>1:
            raise ValueError("每镜限幅 ±1 nm")
        return a

    def fit(self,all_columns):
        c = self.config(arc=True)
        weights = z.arc_weights(c)
        if all_columns:
            _,_,h,_,a = z.arc_grid(c)
            ctrl,_ = z.optimize_arc(np.repeat(h,13),a.reshape(-1,64),weights.ravel())
        else:
            ctrl = self.controls()
            ctrl[5] = 0
            j = self.col.value()-1
            _,_,h,_,a = z.arc_grid(c,ctrl)
            ctrl[5] = z.optimize_arc(h,a[:,j],weights[:,j],active=[5])[0][5]
        self.set_controls(ctrl)
        self.draw_arc()

    def apply_arc(self):
        c = self.config(arc=True)
        rows = z.arc_grid(c,self.controls())[-1][:,self.col.value()-1]-c["coeff"]
        for j,row in enumerate(rows):
            for i,v in enumerate(row):
                put(self.table,i+1,j+1,v)
        if c.get("arc_delta") is not None:
            delta = np.asarray(c["arc_delta"])
            j = self.col.value()-1
            self.base["arc_delta"] = (delta-delta[:,j:j+1]).tolist()
        self.set_controls(np.zeros((6,2)))
        self.tabs.setCurrentIndex(0)

    def draw_arc(self):
        c = self.config(arc=True)
        x,y,_,_,a = z.arc_grid(c)
        weights = z.arc_weights(c)
        b = z.arc_grid(c,self.controls())[-1]
        fig = self.arc.figure
        fig.clear()
        scores = []
        for ax,grid,title in zip(fig.subplots(2,1),(a,b),("RMS / nm","RMS / nm  (+ M1–6)")):
            rms = np.linalg.norm(grid[:,:,1:],axis=2)
            scores.append(np.sqrt((weights*rms**2).sum(axis=0).mean()))
            dots = ax.scatter(x/1e6,y/1e6,c=rms,s=45,cmap="viridis",vmin=0,vmax=max(1e-12,np.linalg.norm(a[:,:,1:],axis=2).max(),np.linalg.norm(b[:,:,1:],axis=2).max()))
            ax.set(title=title,ylabel="Y / mm")
            fig.colorbar(dots,ax=ax)
        ax.set_xlabel("X / mm")
        self.arc.setToolTip("像方弧场坐标。各列沿 Y 的偏移相对该列的弧线中心，H = 2 × 偏移 / 缝宽。\n"
                            +sampling_text(c["scan_count"],self.slit_width))
        self.arc_stats.setText("全弧加权 RMS   %.6g → %.6g nm"%tuple(scores))
        self.arc.draw_idle()


def edit(parent,c):
    dialog = Editor(parent,c)
    return dialog.result_config if dialog.exec()==Q.QDialog.Accepted else None


