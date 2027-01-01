"""波像差编辑器。只有接受时才返回完整的新配置。"""
from copy import deepcopy
import numpy as np
from PySide6 import QtWidgets as Q
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import zernike as z
from ui_terms import FIELD_TIPS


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
        self.base = deepcopy(c)
        self.setWindowTitle("计算光刻工具 · 波像差与视场")
        self.resize(1140,790)
        self.na = float(c.get("na",.33))
        self.wl = float(c.get("wavelength",13.5))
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
        self.count.setRange(1,4096)
        self.count.setKeyboardTracking(False)
        n = c.get("scan_count",5)
        self.count.setValue(n)
        self.profile = Q.QComboBox()
        for key,label in zip(("gauss","flat","trap","custom"),("高斯","均匀","梯形","自定义")):
            self.profile.addItem(label,key)
        self.profile.setCurrentIndex(max(0,self.profile.findData(c.get("profile","gauss"))))
        self.pick = Q.QComboBox()
        self.focus = Q.QDoubleSpinBox()
        self.focus.setRange(-1e6,1e6)
        self.focus.setDecimals(4)
        self.focus.setValue(c.get("focus",0))
        self.focus.setToolTip("这里的离焦量只移动预览焦面，表中的 Z4 离焦系数保持不变。")
        for widget in (self.on,self.scan,Q.QLabel("场数"),self.count,self.profile,
                       QLabel("预览场"),self.pick,QLabel("预览离焦量 / nm"),self.focus):
            line.addWidget(widget)
        self.button(line,"刷新预览",self.preview)
        split = Q.QSplitter()
        root.addWidget(split,1)
        self.table = Q.QTableWidget(65,0)
        self.table.setVerticalHeaderLabels(["自定权重"]+[f"Z{i+1} ({n},{m})" for i,(n,m) in enumerate(z.MODES)])
        self.table.horizontalHeader().setDefaultSectionSize(90)
        self.table.setToolTip("行标题为 Fringe 编号与 (n,m)。n 为径向阶数，|m| 为角向频率。\n仅自定义模式读取第一行权重。")
        for i,term in enumerate(("活塞（Piston）", "X 向倾斜（X Tilt）", "Y 向倾斜（Y Tilt）",
                                 "离焦（Defocus）", "0° 像散（Astigmatism）", "45° 像散（Astigmatism）",
                                 "X 向彗差（X Coma）", "Y 向彗差（Y Coma）", "初级球差（Spherical Aberration）"),1):
            self.table.verticalHeaderItem(i).setToolTip(term)
        split.addWidget(self.table)
        self.tabs = Q.QTabWidget()
        split.addWidget(self.tabs)
        split.setSizes([410,700])
        self.plot,self.atlas,self.arc = [FigureCanvasQTAgg(Figure(figsize=(5,4),layout="constrained")) for _ in range(3)]
        main = self.page("波前与几何光斑")
        self.plot.setToolTip("左上为去除活塞项后的光程差（OPD），右上为几何光斑。\n"
                             "左下为当前场的 PSF，右下为各场 PSF 的扫描加权和。")
        main.addWidget(self.plot,1)
        self.stats = QLabel()
        self.stats.setToolTip("波前均方根（RMS，Root Mean Square）按满圆瞳计算，去除 Z1 活塞项，保留 Z2–64。")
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
        self.col.setValue(7)
        self.col.setPrefix("列 ")
        bar.addWidget(self.col)
        self.button(bar,"归零",self.reset_controls)
        self.button(bar,"M6 补偿该列",lambda:self.fit(False))
        self.button(bar,"全弧优化",lambda:self.fit(True))
        self.button(bar,"写入所选列",self.apply_arc)
        arc.addWidget(self.arc,1)
        self.arc_stats = QLabel()
        arc.addWidget(self.arc_stats)
        self.note(arc,"六镜光束足迹采用简化模型，每面反射镜的调节范围为 ±1 nm，仅影响 Z2 和 Z4。各列等权，各行按扫描权重积分。未导入弧场增量时，各列共用同一组视场数据。调节结果仅供预览，点击“写入所选列”后替换对应的逐场增量。")
        self.note(root,"总系数（nm）= 公共 + 场增量。满圆瞳基函数的 RMS 为 1。关闭扫描取中心插值，更改场数时重新插值。编辑后点刷新。波前与弧场显示设计值，像差开关仅影响曝光与积分预览。")
        self.note(root,"点扩散函数（PSF）采用标量均匀瞳模型，忽略光源扩展、偏振和切趾（Apodization）。几何落点为近轴估计。大斜率或大离焦可导致 FFT 混叠，结果不代表设备规格。")
        buttons = Q.QDialogButtonBox()
        self.button(line,"清空系数",self.clear_coeff)
        buttons.addButton("确定",Q.QDialogButtonBox.AcceptRole)
        buttons.addButton("取消",Q.QDialogButtonBox.RejectRole)
        buttons.accepted.connect(lambda:self.run(self.save))
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.fill(c)
        self.count.valueChanged.connect(self.resize_fields)
        self.pick.currentIndexChanged.connect(lambda:self.run(self.preview))
        self.tabs.currentChanged.connect(lambda:self.run(self.preview))
        self.run(self.preview)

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

    def fill(self,c):
        n = self.count.value()
        rows = c.get("field_coeff",[]) or [[0]*64]
        a = np.vstack([c.get("coeff",[0]*64),z.resample(rows,n)])
        weights = z.resample(np.asarray(c.get("weights",[]) or [1.])[:,None],n).ravel()
        self.table.setColumnCount(n+1)
        self.table.setHorizontalHeaderLabels(["公共"]+[f"场 {i+1}" for i in range(n)])
        put(self.table,0,0,0)
        self.table.item(0,0).setFlags(Qt.ItemFlag.NoItemFlags)
        for j,v in enumerate(a):
            if j:
                put(self.table,0,j,weights[j-1])
            for i,u in enumerate(v):
                put(self.table,i+1,j,u)
        self.pick.blockSignals(True)
        self.pick.clear()
        self.pick.addItems([f"{i+1}  H={(2*i+1-n)/n:+.3f}" for i in range(n)])
        self.pick.setCurrentIndex(n//2)
        self.pick.blockSignals(False)

    def config(self):
        c = deepcopy(self.base)
        n = self.table.columnCount()-1
        a = [[number(self.table.item(i,j)) for i in range(1,65)] for j in range(n+1)]
        c.update(scan_count=n,scan_on=self.scan.isChecked(),profile=self.profile.currentData(),
                 aberration_on=self.on.isChecked(),coeff=a[0],field_coeff=a[1:],
                 weights=[number(self.table.item(0,j)) for j in range(1,n+1)])
        return c

    def resize_fields(self,n):
        old = self.table.columnCount()-1
        try:
            c = self.config()
            if c.get("arc_delta") is not None:
                raise ValueError("外部弧场数据的行数固定")
            self.fill(c)
        except ValueError as exc:
            self.count.blockSignals(True)
            self.count.setValue(old)
            self.count.blockSignals(False)
            Q.QMessageBox.warning(self,"无法调整场数",str(exc))

    def save(self):
        c = self.config()
        z.fields(c)
        self.result_config = c
        self.accept()

    def clear_coeff(self):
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

    def preview(self):
        tab = self.tabs.currentIndex()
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
        a = self.current()
        fs = z.fields(self.config())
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
        self.stats.setText(f"当前场去活塞 RMS {np.linalg.norm(a[1:]):.5g} nm    X {X:.5g}    Y {Y:.5g}    Z {Z:.5g} nm")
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
        _,_,h,w,a = z.arc_grid(self.config())
        if all_columns:
            ctrl,_ = z.optimize_arc(np.repeat(h,13),a.reshape(-1,64),np.repeat(w,13))
        else:
            ctrl = self.controls()
            ctrl[5] = 0
            a = z.arc_grid(self.config(),ctrl)[-1]
            ctrl[5] = z.optimize_arc(h,a[:,self.col.value()-1],w,active=[5])[0][5]
        self.set_controls(ctrl)
        self.draw_arc()

    def apply_arc(self):
        c = self.config()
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
        c = self.config()
        x,y,h,w,a = z.arc_grid(c)
        b = z.arc_grid(c,self.controls())[-1]
        fig = self.arc.figure
        fig.clear()
        scores = []
        for ax,grid,title in zip(fig.subplots(2,1),(a,b),("RMS / nm","RMS / nm  (+ M1–6)")):
            rms = np.linalg.norm(grid[:,:,1:],axis=2)
            scores.append(np.sqrt(w @ (rms**2).mean(axis=1)))
            dots = ax.scatter(x,y,c=rms,s=45,cmap="viridis",vmin=0,vmax=max(1e-12,np.linalg.norm(a[:,:,1:],axis=2).max(),np.linalg.norm(b[:,:,1:],axis=2).max()))
            ax.set_title(title)
            fig.colorbar(dots,ax=ax)
        self.arc_stats.setText("全弧加权 RMS   %.6g → %.6g nm"%tuple(scores))
        self.arc.draw_idle()


def edit(parent,c):
    dialog = Editor(parent,c)
    return dialog.result_config if dialog.exec()==Q.QDialog.Accepted else None


