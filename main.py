"""计算光刻研究工具 · desktop entry point."""
# 在加载 Qt 和仿真模块前接管打包程序的 GDS 子进程入口。
if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()

from pathlib import Path
from fractions import Fraction
from math import ceil
import os,sys,json,copy,time,traceback,threading,importlib
ROOT=Path(__file__).resolve().parent
if not getattr(sys,'frozen',False): sys.path.insert(0,str(ROOT/'.deps'))
if '--smoke-test' in sys.argv: os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6 import QtWidgets as W, QtGui as G, QtCore as C
from PySide6.QtCore import Qt
import numpy as np
import litho.imaging.sampling as sampling
import litho.ui.result_browser as result_browser
import litho.imaging.layout as layout
import litho.imaging.source as source
import litho.imaging.zernike as zernike
import litho.core.config as config
from litho.core import precision, simulation_host
from litho.core.compute_priority import compute_priority
from litho.core.version import VERSION
from litho.imaging.exposure import calculate, axial_stack, execute
from litho.imaging import focus_drift, slit_budget, pupil_energy
from litho.ui import update_ui
from litho.imaging import compute_backend
from litho.ui.model_bar import ModelBar
import litho.imaging.process as process
import litho.imaging.resist as resist
import litho.optimization.optimize as optimize
import litho.imaging.optics as optics
from litho.ui.viewer import Viewer
from litho.ui.analysis_ui import Analysis
from litho.ui.optimization.optimization_ui import Comparison, prepare_result
import litho.optimization.replay_resist as replay_resist
import litho.core.desktop_io as desktop_io
import litho.ui.ui_terms as ui_terms
import litho.imaging.slit_profile as slit_profile
from litho.ui.imaging.slit_profile_ui import SlitEditor
from litho.ui.imaging.slit_map_ui import SlitMapPanel

APP_TITLE = f'计算光刻研究工具 V{VERSION}'

_EDITOR_MODULES = {
    'cad_ui': 'litho.cad.cad_ui',
    'source_ui': 'litho.ui.imaging.source_ui',
    'wave_ui': 'litho.ui.imaging.wave_ui',
    'machine_ui': 'litho.ui.machine_ui',
    'diagonal_ui': 'litho.ui.imaging.diagonal_ui',
    'reticle_cad': 'litho.cad.reticle_cad',
    'reticle': 'litho.cad.reticle',
    'fidelity': 'litho.optimization.fidelity',
}

STYLE="""
QWidget {font-size:13px;color:#19334a}
QMainWindow, QWidget#base, QDialog {background:#edf2f6}
QFrame#bar{background:#112d43;border:0}
#bar QLabel {color:#f0f8ff}
#bar QPushButton{border:1px solid transparent;background:transparent;color:#d9e7f0;padding:6px 8px}
#bar QPushButton:hover{background:#274b62;color:white;border-color:#42677e}
#bar QPushButton:pressed{background:#0e2132}
#bar QPushButton:disabled{color:#7692a5}
#bar QPushButton#tourButton{color:#aff7ea;background:#174c58;border-color:#32757b;font-weight:600;padding:5px 10px}
#bar QPushButton#tourButton:hover{background:#17616a;color:white;border-color:#66ddca}
#bar QPushButton#tourButton:disabled{background:transparent;color:#7692a5;border-color:transparent}
#bar QFrame#divider{background:#3b596d;border:none}
QPushButton {background:#fff;color:#173e56;border:1px solid #c3d2de;padding:6px 10px;border-radius:5px}
QPushButton:hover{background:#e3f6f3;border-color:#28a397}
QPushButton:pressed{background:#bde7e4}
QPushButton:disabled{color:#95a4af;background:#edf2f5;border-color:#dfe6ed}
QPushButton#primary {background:#007e77;color:white;font-weight:700;border:0;padding:9px 15px}
QPushButton#primary:hover{background:#006863}
QPushButton#primary:disabled{background:#8aa7ae}
QPushButton#textButton{border:0;color:#00766e;padding:4px 6px;background:transparent}
QPushButton#textButton:hover{background:#dcf0ef}
QFrame#panel,QTableWidget,QScrollArea#left{background:white;border:1px solid #d6e1ea;border-radius:7px}
QScrollArea{border:0}
QWidget#fields{background:white}
QLabel#caption{font-size:14px;font-weight:600;color:#153f54}
QLabel#muted{color:#536e82;font-size:12px}
QLabel#kpi{font-weight:600;color:#123650;font-size:19px}
QLabel#alert{color:#965500;background:#fff3d9;padding:5px;border-radius:4px}
QToolButton#group{text-align:left;color:#164860;background:#edf5f7;padding:7px;font-weight:bold;border:0;border-radius:4px}
QToolButton#group:hover{background:#d8eeed}
QComboBox,QLineEdit,QSpinBox,QDoubleSpinBox {background:#fff;border:1px solid #c6d4df;padding:4px;border-radius:4px;min-height:18px}
QSpinBox,QDoubleSpinBox,QLineEdit {font-family:Segoe UI;}
QComboBox:focus,QLineEdit:focus,QSpinBox:focus,QDoubleSpinBox:focus{border:1px solid #00887f}
QComboBox:disabled,QSpinBox:disabled,QDoubleSpinBox:disabled{color:#8da0b1;background:#f1f4f6}
QTabWidget::pane{border:0}
QTabBar::tab{background:#dae5ed;padding:8px 16px;color:#48647a;margin-right:3px;border-top-left-radius:5px;border-top-right-radius:5px}
QTabBar::tab:selected{background:#153f56;color:white}
QTabBar::tab:disabled{color:#89a0b3}
QHeaderView::section{background:#e8f1f6;color:#365269;border:0;padding:6px}
QTableWidget{gridline-color:#edf1f5;alternate-background-color:#f5f9fc}
QProgressBar{border:0;border-radius:3px;background:#d3e1ea;max-height:7px}
QProgressBar::chunk{background:#00a297;border-radius:3px}
QSplitter::handle{background:transparent}
QToolTip{color:#163848;background:#fff;border:1px solid #91adc0;padding:4px}
"""
def button(title,cb,name=''):
    b=W.QPushButton(title);b.setObjectName(name);b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(lambda checked=False:cb())
    return b
def label(title,name=''):
    w=W.QLabel(title);w.setObjectName(name);return w
def line(owner,margin=0,vertical=False):
    row=(W.QVBoxLayout if vertical else W.QHBoxLayout)(owner)
    row.setContentsMargins(margin,margin,margin,margin);row.setSpacing(8)
    return row
def dump(obj):
    return json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.tolist())
class FileTask(C.QThread):
    tick=C.Signal(float,str)
    def __init__(self,parent,name,operation,args):
        super().__init__(parent)
        self.name,self.operation,self.args=name,operation,args
        self.stop=threading.Event()
        self.output=self.error=None
    def run(self):
        try:
            self.output=self.operation(*self.args,self.tick.emit,self.stop.is_set)
        except InterruptedError:
            pass
        except Exception:
            self.error=traceback.format_exc()
        finally:
            self.args=()


def prepare_comparison(record,stop):
    opt=record['opt']
    cfg=dict(record['c'],stochastic_on=False)
    images=(opt['baseline'],opt['after_image'])
    dev=[replay_resist.develop(cfg,im,cfg['dose'],stop) for im in images]
    if stop():raise InterruptedError()
    return prepare_result(record['original'],record['goal'],opt,*images,*dev)


class Worker(C.QThread):
    tick=C.Signal(float,str)
    def __init__(self,c,kind,parent):
        super().__init__(parent);self.c=c;self.kind=kind;self.stop=threading.Event();self.error=None;self.output=None
    def _solve(self):
        cfg=self.c['c'] if self.kind=='section' else self.c
        if (simulation_host.should_isolate(cfg) or self.kind=='opt'
                or cfg.get('focus_steps',1)>=41):
            self.tick.emit(0.,'后台计算进程 · 界面独立运行，可查看日志或取消')
            payload=self.c
            if self.kind=='section':
                # 留下补算必需的数据，不发送已生成的 Qt 对照图、浏览缓存或导出记录。
                payload={k:self.c[k] for k in ('c','original','mask')}
                payload['result']={'images':self.c['result']['images']}
            return simulation_host.run(execute,(payload,self.kind),self.tick.emit,self.stop.is_set)
        if self.kind=='section':
            return axial_stack(self.c,self.tick.emit,self.stop.is_set)
        return calculate(self.c,self.kind,self.tick.emit,self.stop.is_set)
    def run(self):
        with compute_priority():
            self._compute()
    def _compute(self):
        try:
            if self.stop.is_set():return
            if self.kind=='pupil':
                self.output=simulation_host.run(pupil_energy.calculate,(self.c,),self.tick.emit,self.stop.is_set)
            elif self.kind=='budget':
                self.output=simulation_host.run(slit_budget.analyze,self.c,self.tick.emit,self.stop.is_set)
            elif self.kind=='drift':
                args=(self.c['c'],self.c['mask'],self.c['result']['focus'])
                self.output=simulation_host.run(focus_drift.compare,args,self.tick.emit,self.stop.is_set)
            elif self.kind=='orders':
                from litho.ui.imaging.orders_ui import Spectrum
                cfg,mask=self.c
                self.tick.emit(0.,'准备掩模频谱…')
                self.output=Spectrum(cfg,layout.raster(cfg) if mask is None else mask,
                                     self.tick.emit,self.stop.is_set)
            elif self.kind=='section':
                self.output=self._solve()
            else:
                started=time.perf_counter()
                self.output=self._solve()
                if result_browser.large(self.output) and not self.stop.is_set():
                    self.tick.emit(1.,'准备大图浏览和首个工况的全分辨率显影…')
                    result_browser.prepare(self.output, self.stop.is_set)
                if self.output.get('opt') and not self.stop.is_set():
                    self.tick.emit(1.,'准备光源和掩模优化前后对照…')
                    self.output['_comparison']=prepare_comparison(self.output,self.stop.is_set)
                self.output['seconds']=time.perf_counter()-started
        except InterruptedError:pass
        except Exception:self.error=traceback.format_exc()

class NoWheel:
    def wheelEvent(self,e):e.ignore()
class Combo(NoWheel,W.QComboBox):pass
class Int(NoWheel,W.QSpinBox):pass
class Real(NoWheel,W.QDoubleSpinBox):pass

class SideLength(Real):
    def textFromValue(self,value):
        # Retain sub-grid CAD precision without filling the control with trailing zeroes.
        text = super().textFromValue(value)
        return text.rstrip(self.locale().zeroDigit()).rstrip(self.locale().decimalPoint()) if self.decimals() else text

class Settings(W.QScrollArea):
    changed=C.Signal()
    def __init__(self,window):
        super().__init__();self.setObjectName('left');self.host=window
        self.setWidgetResizable(True);self.setMinimumWidth(317);self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.params={};self.items={};self.sections=[]
        self.scroll_timer=C.QTimer(self,singleShot=True)
        self.scroll_timer.timeout.connect(lambda:self.ensureWidgetVisible(self.scroll_target,5,20))
        self.filling=True
        box=W.QWidget();box.setObjectName('fields');self.setWidget(box);v=line(box,9,True)
        v.addWidget(label('模型配置','caption'))
        tools=W.QGridLayout()
        for j,(t,key) in enumerate([('版图 CAD','cad_ui'),('照明瞳','source_ui'),('波像差 Z64','wave_ui'),('机台数据','machine_ui')]):
            tools.addWidget(button(t,lambda k=key:window.editor(k)),j//2,j%2)
        v.addLayout(tools)
        grid=W.QGridLayout();v.addLayout(grid)
        self.switches={}
        for j,(title,fields) in enumerate(config.groups):
            fold=W.QToolButton();fold.setObjectName('group');fold.setText('  '+title);fold.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            fold.setSizePolicy(W.QSizePolicy.Expanding,W.QSizePolicy.Fixed);fold.setCheckable(True)
            v.addWidget(fold)
            panel=W.QWidget();form=W.QFormLayout(panel);form.setContentsMargins(4,1,4,3);form.setVerticalSpacing(5)
            form.setFieldGrowthPolicy(W.QFormLayout.AllNonFixedFieldsGrow)
            form.setRowWrapPolicy(W.QFormLayout.WrapLongRows)
            if j==6:
                presets=W.QHBoxLayout()
                for text,old,desc in [('V1.0 对照',True,'原模式扩展 + 自由探索，不检查掩模尺寸。'),
                                      ('默认规则',False,'全瞳均匀起步 + 规则锤头。')]:
                    b=button(text,lambda use_old=old:self.optimization_preset(use_old))
                    b.setToolTip(desc+'保留版图、剂量、焦面、轮数、算法开关与尺寸输入。')
                    presets.addWidget(b)
                form.addRow(presets)
                mrc=button("检查制造规则（MRC）…",lambda:window.check_mask_rules() if window else None)
                mrc.setToolTip("有未过期的联合优化结果时检查最终掩模，否则检查当前版图。阈值按晶圆侧输入。")
                form.addRow(mrc)
            for key,desc,d,*p in fields:
                if isinstance(d,bool):
                    w=W.QCheckBox(desc);w.toggled.connect(self.touch)
                    if j==6:form.addRow(w)
                    else:
                        idx=len(self.switches);self.switches[key]=w
                        w.setToolTip(desc);w.setText(dict(aberration_on='波像差',scan_on='狭缝积分',jitter_on='运动抖动',mask3d_on='掩模阴影',apo_on='切趾',pupil_on='实测瞳面',flare_on='杂散光（Flare）',oob_on='带外光（OOB）',resist_on='光刻胶响应',stochastic_on='光子抽样')[key])
                        grid.addWidget(w,idx//2,idx%2)
                else:
                    if isinstance(p[0],dict):
                        w=Combo()
                        for value,text in p[0].items():w.addItem(text,value)
                        w.currentIndexChanged.connect(self.touch)
                        w.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
                    else:
                        w=Int() if type(d)==int else SideLength() if key=='size' else Real()
                        if type(d)!=int:
                            w.setDecimals(9 if key=="size" else 4 if p[0]<.1 else 3);w.setSingleStep(.01 if p[1]<=10 else 1)
                        w.setRange(*p);w.setKeyboardTracking(False);w.valueChanged.connect(self.touch)
                    w.setMinimumWidth(110);form.addRow(desc,w)
                    form.labelForField(w).setTextFormat(Qt.PlainText)
                self.items[key]=w;w.setObjectName(key)
                if key in ui_terms.FIELD_TIPS:
                    w.setToolTip(ui_terms.FIELD_TIPS[key])
                    if not isinstance(d,bool):form.labelForField(w).setToolTip(w.toolTip())
                if key=='scan_count':
                    self.slit_hint=label('','muted')
                    self.slit_hint.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
                    self.slit_hint.setWordWrap(True)
                    form.addRow(self.slit_hint)
                    tip=('像方狭缝沿 Y 等分，每个分区在中心取一个点。ΔY 是相对弧形中线的偏移，H = 2ΔY / 缝宽，H 没有单位。\n'
                         '局部积分按归一化位置给定像差和漂移。仅改变缝宽会改变坐标换算，保持这些输入时成像不变。\n'
                         '扫描曝光中的实际过缝距离与时间由「狭缝与 ETC」里的缝宽决定。')
                    self.slit_hint.setToolTip(tip)
                    self.items['slit_width'].setToolTip(tip)
                    w.setToolTip(tip)
                if key=='profile':
                    self.profile_names=dict(p[0])
                    self.slit=SlitEditor()
                    self.slit.edited.connect(self.touch)
                    form.addRow(self.slit)
                    self.map_panel=SlitMapPanel()
                    self.map_panel.changed.connect(self._map_edited)
                    form.addRow(self.map_panel)
                    self.column_row=W.QWidget()
                    col_layout=W.QHBoxLayout(self.column_row)
                    col_layout.setContentsMargins(0,0,0,0)
                    col_layout.addWidget(label('局部曝光列'))
                    self.slit_column=Combo()
                    for j in range(13):
                        self.slit_column.addItem(f'第 {j+1} 列 · X = {(j-6)*2:g} mm', j+1)
                    self.slit_column.currentIndexChanged.connect(self.touch)
                    self.slit_column.setToolTip('晶圆上一点只沿 Y 穿过狭缝的一个 X 列。此处选择局部成像和优化用的光强列。')
                    col_layout.addWidget(self.slit_column,1)
                    form.addRow(self.column_row)
                    self.map_note=label('按所选列的光强分配总剂量。扫描曝光另设全场光强。','muted')
                    self.map_note.setWordWrap(True)
                    self.map_note.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
                    form.addRow(self.map_note)
                    w.setToolTip('沿狭缝从 −Y 到 +Y 分配曝光剂量。选择「自定义」可逐点输入。\n曝光成像与光源掩模优化共用此设置。全片扫描在「狭缝与 ETC」中单独设置。')
                    form.labelForField(w).setToolTip(w.toolTip())
                if key=='cd':self.cd_label=form.labelForField(w)
                if key=='gap':
                    self.gap_label=form.labelForField(w)
                    self.pitch_hint=label('','muted')
                    self.pitch_hint.setWordWrap(True)
                    self.pitch_hint.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
                    form.addRow(self.pitch_hint)
                if key=='pattern':
                    self.diagonal_button=button('生成 ±45° 线条…',lambda:window.editor('diagonal_ui'))
                    self.diagonal_button.setToolTip('生成 ↗ 或 ↘ 周期线阵，设定法向线宽、净间距和周期数。生成后可在版图 CAD 中编辑。')
                    form.addRow(self.diagonal_button)
                if key=='source':
                    self.nxe_button=button('3400B · 22 种参考照明图谱…',self.choose_reference)
                    self.nxe_button.setToolTip('点击图谱直接选用。可在照明编辑器查看实际采样，或导出方向和权重。')
                    form.addRow(self.nxe_button)
                    self.nxe_preview=W.QWidget()
                    row=W.QHBoxLayout(self.nxe_preview)
                    row.setContentsMargins(0,2,0,2)
                    self.nxe_icon=label('')
                    row.addWidget(self.nxe_icon)
                    self.nxe_info=label('','muted')
                    self.nxe_info.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
                    self.nxe_info.setWordWrap(True)
                    row.addWidget(self.nxe_info,1)
                    form.addRow(self.nxe_preview)
                    self.nxe_key=None
                if key=='n':
                    self.sample_hint=label('','muted')
                    self.sample_hint.setWordWrap(True)
                    self.sample_hint.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
                    self.sample_hint.setTextFormat(Qt.PlainText)
                    form.addRow(self.sample_hint)
                    self.grid_action=button('',self.refine_grid)
                    form.addRow(self.grid_action)
                if key=='focus_span':
                    w.setToolTip('最大半宽 100 μm（100000 nm），总跨度 200 μm。扫描以中心离焦为基准。')
                if key=='focus_steps':
                    self.focus_hint=label('','muted')
                    self.focus_hint.setWordWrap(True)
                    self.focus_hint.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
                    form.addRow(self.focus_hint)
                if key=='smo_steps':
                    self.smo_hint=label('','muted');self.smo_hint.setWordWrap(True)
                    self.smo_hint.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
                    form.addRow(self.smo_hint)
                if key=='opt_de':
                    check=W.QHBoxLayout()
                    for title,span,delta in [('仅标称',0.,0.),('九工况复核',15.,.04)]:
                        b=button(title,lambda f=span,d=delta:self.load(dict(self.get(),opt_df=f,opt_de=d)))
                        b.setToolTip('标称点及离焦 ±15 nm、剂量 ±4% 的所有组合。会增加用时。' if span else '仅在指定焦面和剂量优化。运行后仍会复算工艺窗口。')
                        check.addWidget(b)
                    form.addRow(check)
                if key=='mask_min_bar':
                    self.rule_preview=label('','maskRulePreview')
                    self.rule_preview.setWordWrap(True)
                    self.rule_preview.setTextFormat(Qt.PlainText)
                    self.rule_preview.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
                    form.addRow(self.rule_preview)

            v.addWidget(panel)
            def toggle(on,w=panel,b=fold):
                w.setVisible(on);b.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
            fold.toggled.connect(toggle);fold.setChecked(j<2);toggle(j<2)
            self.sections.append((fold,panel))
            if j==6:
                v.insertWidget(3,fold);v.insertWidget(4,panel)
        v.addStretch()
        self.sections[6][0].setToolTip(ui_terms.FIELD_TIPS['smo_on'].split('\n')[0])
        # 计算时保留滚动、折叠和工具提示。只锁定编辑区及顶层的修改按钮。
        self._locked=[]
        self._inputs=[w for w in box.findChildren(W.QWidget, options=Qt.FindDirectChildrenOnly)
                      if isinstance(w,(W.QCheckBox,W.QPushButton))]+[p for _,p in self.sections]
        self.load(config.defaults())
    def set_busy(self,busy):
        if busy and not self._locked:
            self._locked=[w for w in self._inputs if w.isEnabled()]
            for w in self._locked:w.setEnabled(False)
        elif not busy:
            for w in self._locked:w.setEnabled(True)
            self._locked.clear()
    def expand(self,i):
        fold,panel=self.sections[i];fold.setChecked(True)
        self.scroll_target=panel
        self.scroll_timer.start(25)
    def touch(self,*args):
        if self.filling:return
        self.sync();self.changed.emit()
    def optimization_preset(self,legacy):
        c=self.get()
        c.update(smo_mode='legacy' if legacy else 'grid',smo_expand=True,opc_method='classic',
                 mask_rule='free' if legacy else 'regular',smo_seed='preset' if legacy else 'uniform')
        self.load(c)
    def choose_reference(self):
        from litho.ui.imaging.nxe_gallery import Gallery
        combo=self.items['source']
        dialog=Gallery(self,combo.currentData())
        if dialog.exec():
            combo.setCurrentIndex(combo.findData(dialog.selected_mode()))
        dialog.deleteLater()

    def preview_reference(self,current):
        import litho.imaging.source as source
        mode=current['source']
        self.nxe_preview.setVisible(mode in source.NXE_MODES)
        key=mode,current['source_count']
        if mode not in source.NXE_MODES or key==self.nxe_key:return
        import litho.ui.imaging.pupil_view as pupil_view
        pts=source.samples(current)
        image=pupil_view.pupil(pts,pts[:,2].max())
        self.nxe_icon.setPixmap(G.QPixmap.fromImage(image).scaled(86,86,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        self.nxe_info.setText(f'{source.NXE_MODES[mode]}\n{len(pts)} 个方向 · 等权\n公开轮廓近似')
        self.nxe_key=key

    def sync_rules(self,c):
        method=c.get('opc_method','classic')
        for k in ('ilt_steps','ilt_step','curve_radius'):
            self.items[k].setEnabled(c['opc_on'] and (method=='curve' if k=='curve_radius' else method!='classic'))
        self.items['opc_method'].setEnabled(bool(c['opc_on']))
        self.items['opc_method'].setToolTip('先勾选 OPC。ILT 用连续薄掩模伴随梯度提出二值候选，曲线 OPC 再平滑轮廓。按选定成像模型复核。')
        self.items['curve_radius'].setToolTip('晶圆侧平滑尺度。最终曲率和最小宽度仍需做制造规则检查。')
        free=c['mask_rule']=='free'
        # 按输入的十进制值换算，避免整格边界因二进制浮点误差多取一格。
        mag=Fraction(str(c['mag']))
        pitch=Fraction(str(c['size']))/c['n']
        lines=[f"晶圆等效 · {c['mag']:g}× 缩小 · {float(pitch):.6g} nm/格",
               "自由探索不校验掩模规则，以下仅供参考" if free else "掩模尺寸 ÷ 倍率 → 向上取整到晶圆网格"]
        for key,title in [('mask_min_width','线宽'),('mask_min_gap','净间距'),('mask_min_bar','辅助条宽')]:
            self.items[key].setEnabled(not free)
            value=Fraction(str(c[key]))/mag
            cells=ceil(value/pitch)
            lines.append(f"{title}  {float(value):.6g} nm → {cells} 格（{float(cells*pitch):.6g} nm）")
        self.rule_preview.setText('\n'.join(lines))
        color,bg=('#92400e','#fff1cf') if free else ('#115e59','#def7f2')
        self.rule_preview.setStyleSheet(f"color:{color};background:{bg};border-left:4px solid {color};padding:7px;font-weight:600;")
    def refine_grid(self):
        if self.grid_target is not None:
            combo=self.items['n']
            combo.setCurrentIndex(combo.findData(self.grid_target))

    def _map_edited(self):
        self.map_active=self.map_panel.map_on
        self.map_original=copy.deepcopy(self.map_panel.rows) if self.map_active else []
        self._map_key=None
        self.touch()

    def _preview_slit(self,mode,count,width,enabled):
        mapped=self.map_active
        column=self.slit_column.currentIndex()
        self.column_row.setVisible(mapped)
        self.column_row.setEnabled(enabled)
        self.map_note.setVisible(mapped)
        self.map_panel.setEnabled(enabled)
        self.slit.setVisible(mode=='custom' and not mapped)
        box=self.items['profile']
        box.setEnabled(enabled and not mapped)
        with C.QSignalBlocker(box):
            for j in range(box.count()):
                text='逐点光强' if mapped and j==box.currentIndex() else self.profile_names[box.itemData(j)]
                if text!=box.itemText(j):box.setItemText(j,text)
        if mapped:
            self.items['profile'].setToolTip('正在使用逐点光强。在弧形图中恢复各列共用后，可重新选择一维分布。')
        else:
            self.items['profile'].setToolTip('沿狭缝从 −Y 到 +Y 分配曝光剂量。选择「自定义」可逐点输入。')
        key=mode,count,width,mapped,column,tuple(self.slit.values) if mode=='custom' else ()
        if self._map_key==key:return
        self._map_key=key
        if mapped:
            self.map_rows=slit_profile.resize_map(self.map_original,count)
            rows=self.map_rows
        else:
            values=self.slit.values if mode=='custom' else slit_profile.preset_weights(mode,count)
            rows=[[v]*13 for v in values]
            self.map_rows=[]
        self.map_panel.set_data(rows,width,None,mapped,column=column if mapped else None)

    def sync(self):
        mode=self.items['profile'].currentData()
        reveal=mode=='custom' and self.slit.profile!='custom'
        count=self.items['scan_count'].value()
        width=self.items['slit_width'].value()
        enabled=self.items['scan_on'].isChecked()
        self.slit_hint.setText(slit_profile.sampling_text(count,width) if enabled else '狭缝积分已关闭，取中心 Y = 0 mm。')
        self.slit.plot.slit_width=width
        self.slit.sync(mode,count,enabled)
        if reveal and self.items['profile'].isVisible():
            self.scroll_target=self.slit
            self.scroll_timer.start(25)
        current=self.get()
        n=current['n']
        side=current['size']
        caption,tip=ui_terms.cd_caption(current['pattern'])
        self.cd_label.setText(caption)
        self.cd_label.setToolTip(tip)
        self.items['cd'].setToolTip(tip)
        text,tip=ui_terms.pattern_summary(current)
        self.pitch_hint.setText(text)
        self.pitch_hint.setToolTip(tip)
        self.pitch_hint.setVisible(bool(text))
        gap_tip=ui_terms.DOT_TIP if current['pattern']=='dot' else ui_terms.FIELD_TIPS['gap']
        self.gap_label.setToolTip(gap_tip)
        self.items['gap'].setToolTip(gap_tip)
        hint=sampling.grid_hint(current)
        need=sampling.required_grid(current)
        self.grid_target=need if need and need>n else None
        show=bool(hint) or side>4096 or n>2048
        self.grid_action.setVisible(self.grid_target is not None)
        if self.grid_target:
            self.grid_action.setText(f'改用 {self.grid_target} × {self.grid_target} 网格')
        if show:
            if n==4096:
                hint += ' 每个焦面 128 MiB，上限 23 个焦面。建议先做单焦面曝光。'
            self.sample_hint.setText(f"{side/1000:.6g} μm · {side/n:.5g} nm/格。{hint.strip()}")
            color='#a63716' if need is None or need>n else '#805109' if hint else '#086761'
            self.sample_hint.setStyleSheet(f'padding:3px;color:{color};')
        self.sample_hint.setVisible(show)
        center,span,steps=(current[k] for k in ('focus','focus_span','focus_steps'))
        if span and steps>1:
            step=2*span/(steps-1)
            note=f"离焦 {center-span:+.8g} 至 {center+span:+.8g} nm，步距 {step:.6g} nm。"
            if span>=1000:
                note+=f" 半宽 {span/1000:g} μm。建议粗扫后再缩小范围细扫。"
                if max(abs(center-span), abs(center+span))*current['na'] > side/2:
                    note+=" 大离焦时注意周期副本重叠。"
            if steps%2==0:
                note+=" 偶数个焦面不含中心。"
        else:
            note=f"仅计算中心离焦 {center:+.8g} nm。"
        self.focus_hint.setText(note)
        self.sync_rules(current)
        self.preview_reference(current)
        active=current['smo_on']
        mode=current['smo_mode']
        pooled=active and mode in ('grid','annulus')
        self.items['smo_mode'].setEnabled(active)
        for k in ('smo_seed','smo_steps'):self.items[k].setEnabled(pooled)
        hint={'grid':'全瞳 253 点，σ ≤ 1。','annulus':'参考环带 253 点，σ 在 0.20 到 0.90 之间。','locked':'只改变已点亮方向的能量占比。','legacy':'从所选照明出发，试加少量方向。'}[mode]
        if pooled:hint+=('均匀起步，忽略前面的照明模式。' if current['smo_seed']=='uniform' else '按最近方向映射当前照明，暗点仍可点亮。')
        self.smo_hint.setText(hint if active else '关闭 SMO，沿用当前照明。')
        self.items['pattern'].setEnabled(not current.get('mask_reference'))
        self.diagonal_button.setEnabled(not current.get('mask_reference'))
        for k,items in {'flare_on':['flare','flare_sigma'],'oob_on':['oob'],'apo_on':['apo_edge'],'scan_on':['slit_width','scan_count','profile','drift_x','drift_y','scan_tilt'],'mask3d_on':['angle','mask_axis','mask_height'],'resist_on':['blur','contrast'],'jitter_on':['jitter'],'stochastic_on':['seed','absorption']}.items():
            for item in items:
                self.items[item].setEnabled(current[k] or (k=='mask3d_on' and current.get('em_on',False)))
        self._preview_slit(self.items['profile'].currentData(),count,width,enabled)
        for item in ['dose_min','dose_max']:self.items[item].setEnabled(current['dose_mode']=='range')
        self.items['dose_steps'].setEnabled(current['dose_mode']!='fixed')
        for item in ['gap','count','length']:self.items[item].setEnabled(current['pattern']!='custom' and not (item=='length' and current['pattern']=='dot'))
        self.items['target'].setEnabled(current['pattern']=='HV')
        for item in ['outer','inner','pole','radius','source_count']:
            mode=current['source']
            self.items[item].setEnabled(mode not in ('custom','point') and (item=='source_count' or (item=='inner' and mode=='ring') or (item=='outer' and mode in ('disk','ring')) or (item in ('pole','radius') and mode in ('x','y','quad','quad45'))))
    def load(self,c):
        self.install(config.validate(c))
    def install(self,c):
        # Consume the detached result of config.validate or project_io.load_config.
        self.filling=True;self.params=c
        self._map_key=None
        self.map_active=c.get('slit_map_on',False)
        self.map_original=c.get('slit_map',[])
        self.map_rows=self.map_original
        self.slit_column.setCurrentIndex(c.get('slit_column',7)-1)
        for k,w in self.items.items():
            v=c[k]
            if isinstance(w,Combo):w.setCurrentIndex(w.findData(v))
            elif isinstance(w,W.QCheckBox):w.setChecked(v)
            else:w.setValue(v)
        self.slit.sync(c['profile'],c['scan_count'],c['scan_on'],load=c.get('weights',[]))
        self.filling=False;self.touch()
    def get(self):
        c=dict(self.params)
        for k,w in self.items.items():
            c[k]=w.currentData() if isinstance(w,Combo) else w.isChecked() if isinstance(w,W.QCheckBox) else w.value()
        c['smo_expand']=c['smo_mode']!='locked'
        c['weights']=self.slit.weights()
        if self.map_active:
            c.update(slit_map_on=True,slit_map=self.map_rows,slit_column=self.slit_column.currentData())
        else:
            for key in ('slit_map_on','slit_map','slit_column'):c.pop(key,None)
        return c
    def apply_models(self,c):
        self.filling=True
        try:
            for k in precision.OPTIONAL:
                if k in c:self.params[k]=c[k]
                else:self.params.pop(k,None)
            self.items['mask3d_on'].setChecked(c['mask3d_on'])
            box=self.items['polarization']
            box.setCurrentIndex(box.findData(c['polarization']))
        finally:
            self.filling=False
        self.touch()

    def check_slit(self):
        if not self.map_active and self.items['scan_on'].isChecked() and self.slit.profile=='custom' and self.slit.error:
            self.sections[3][0].setChecked(True)
            self.scroll_target=self.slit
            self.scroll_timer.start(25)
            self.slit.text.setFocus()
            raise ValueError('请检查「波像差与扫描积分」中的自定义光强。'+self.slit.error)

class Window(W.QMainWindow):
    def __init__(self):
        super().__init__();self.setWindowTitle(APP_TITLE);self.setWindowIcon(G.QIcon(str(ROOT/'app.ico')))
        self.setMinimumSize(1030,660);self.resize(1460,925);self.worker=None;self.record=None;self.last='';self.stale=False
        base=W.QWidget();base.setObjectName('base');self.setCentralWidget(base);outer=line(base,0,True)
        outer.setSpacing(0)
        top=W.QFrame();top.setObjectName('bar');bar=line(top)
        bar.setContentsMargins(12,5,12,6);bar.setSpacing(4)
        self.nav=W.QTabBar();self.nav.setExpanding(False);self.nav.setDrawBase(False)
        self.nav.setCursor(Qt.PointingHandCursor)
        for t in ('曝光成像','光源与掩模优化','扫描曝光'):self.nav.addTab(t)
        self.nav.setStyleSheet("""
            QTabBar::tab{font-size:15px;font-weight:600;background:transparent;color:#b6ccdb;
                margin-right:4px;padding:8px 16px;border-radius:4px;border-bottom:2px solid transparent}
            QTabBar::tab:hover{background:#203f56;color:#ecf9ff}
            QTabBar::tab:selected{background:#21485c;color:#fff;border-bottom:2px solid #4bdfcc}
            QTabBar::tab:disabled:!selected{color:#7993a5}
        """)
        bar.addWidget(self.nav)
        bar.addStretch()
        def divider():
            rule=W.QFrame();rule.setObjectName('divider');rule.setFixedSize(1,18)
            bar.addSpacing(5);bar.addWidget(rule);bar.addSpacing(5)
        self.file_actions=[]
        for t,f in [('载入配置',self.open),('保存配置',self.save),('导出结果',self.export)]:
            widget=button(t,f)
            self.file_actions.append(widget)
            bar.addWidget(widget)
        divider()
        outer.addWidget(top)
        self.pages=W.QStackedWidget();outer.addWidget(self.pages,1)
        frame=W.QWidget();row=line(frame,9);self.pages.addWidget(frame)
        self.scanTabs=W.QTabWidget();self.pages.addWidget(self.scanTabs)
        self.mode=-1;self.results={};self.positions={};self.plan=self.wafer=None
        self.file_task=self.file_dialog=None
        self._progress_batch=[]
        self._revision=0
        self._run_log=None
        self._log_timer=C.QTimer(self,singleShot=True)
        self._log_timer.timeout.connect(self._flush_progress)
        self.file_strip=W.QFrame()
        line_io=line(self.file_strip,5)
        self.file_label=label('')
        self.file_progress=W.QProgressBar()
        self.file_cancel=button('取消文件操作',self._cancel_file)
        line_io.addWidget(self.file_label);line_io.addWidget(self.file_progress,1)
        line_io.addWidget(self.file_cancel)
        outer.insertWidget(1,self.file_strip)
        self.file_strip.hide()
        self.logs=W.QPlainTextEdit();self.logs.setReadOnly(True);self.logs.setMaximumBlockCount(10000)
        self.logs.setStyleSheet('background:#112d43;color:#d0eee9;padding:5px')
        self.dock=W.QDockWidget('计算日志',self);self.dock.setWidget(self.logs)
        self.dock.setFeatures(W.QDockWidget.DockWidgetClosable|W.QDockWidget.DockWidgetFloatable)
        self.addDockWidget(Qt.BottomDockWidgetArea,self.dock);self.dock.hide()
        bar.addWidget(button('计算日志',lambda:self.dock.setVisible(not self.dock.isVisible())))
        bar.addWidget(button('保存日志',self.save_log))
        divider()
        bar.addWidget(button('使用说明',self.help))
        self.tour=None
        self.tour_btn=button('示教',self.start_tour,'tourButton')
        # Draw the play symbol independently of Windows' available text glyphs.
        play=G.QPixmap(48,48);play.fill(Qt.transparent)
        pen=G.QPainter(play);pen.setRenderHint(G.QPainter.Antialiasing)
        pen.setPen(Qt.NoPen);pen.setBrush(G.QColor('#74e9cf'))
        pen.drawPolygon(G.QPolygon([C.QPoint(8,4),C.QPoint(43,24),C.QPoint(8,44)]));pen.end()
        self.tour_btn.setIcon(G.QIcon(play));self.tour_btn.setIconSize(C.QSize(12,12))
        self.tour_btn.setAccessibleName('当前界面示教')
        # A mouse press must not commit an unfinished scan edit and drop its result.
        self.tour_btn.setFocusPolicy(Qt.TabFocus)
        bar.addWidget(self.tour_btn)
        self.update_btn=button('检查更新',lambda:update_ui.show(self))
        self.update_btn.setToolTip('手动查询 GitHub 正式版。下载及启动安装向导需分别确认。')
        bar.addWidget(self.update_btn)
        self.export_btn=next(x for x in top.findChildren(W.QPushButton) if x.text()=='导出结果')
        splitter=W.QSplitter();row.addWidget(splitter)
        self.settings=Settings(self)
        self.settings.load(precision.engineering_example())
        splitter.addWidget(self.settings);self.settings.changed.connect(self.mark)
        right=W.QWidget();panel=line(right,0,True);splitter.addWidget(right)
        splitter.setChildrenCollapsible(False);splitter.setSizes([337,1080]);splitter.setStretchFactor(1,1)
        quick=W.QHBoxLayout()
        self.editables=[]
        for t,f in [('整版 GDS',lambda:self.editor('reticle_cad')),('整版导航',lambda:self.editor('reticle')),('示例配置',self.example),('理想光路',self.ideal),('采样诊断',self.diagnose)]:
            btn=button(t,f);self.editables.append(btn);quick.addWidget(btn)
        self.pupil_preview=button('瞳面预览',self.preview_pupil)
        self.pupil_preview.setToolTip('查看照明热图、原始光点和切趾分布。精算可对照当前掩模的入瞳和出瞳功率。')
        quick.addWidget(self.pupil_preview);self.editables.append(self.pupil_preview)
        self.unlock=button('改用当前图为目标',self.unfreeze)
        self.unlock.setToolTip('解除原目标锁定，把当前辅助图形也作为需要印出的设计。')
        quick.addWidget(self.unlock);self.editables.append(self.unlock)
        quick.addStretch()
        self.gridlabel=label('','muted');quick.addWidget(self.gridlabel)
        self.gridlabel.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        quick.setStretch(quick.count()-2,0);quick.setStretch(quick.count()-1,1)
        self.gridlabel.setAlignment(Qt.AlignRight|Qt.AlignVCenter)
        panel.addLayout(quick)
        stats=W.QFrame();stats.setObjectName('panel');h=line(stats,10)
        self.values=[]
        for key,field in [('focus','离焦 / nm'),('dose','剂量 / mJ·cm⁻²'),('cd','关键尺寸（CD）/ nm'),
                          ('epe','边缘位置误差（EPE）/ nm'),('dof','焦深（DOF）/ nm'),('passed','公差判定')]:
            v=W.QVBoxLayout();v.setSpacing(2)
            caption=label(field,'muted');x=label('—','kpi')
            tip=ui_terms.METRIC_TIPS.get(key,ui_terms.FIELD_TIPS.get(key,''))
            if key=='focus':tip='离焦（Defocus）\n当前查看的离焦采样值。'
            if key=='cd':tip+='\n标准线组显示所选方向中偏离目标最大的单线 CD。'
            caption.setToolTip(tip);x.setToolTip(tip)
            v.addWidget(caption);v.addWidget(x);h.addLayout(v,1);self.values.append(x)
        panel.addWidget(stats)
        self.integration=label('','muted')
        self.integration.setWordWrap(True)
        self.integration.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        self.integration.setStyleSheet('background:#e0f1ef;color:#16605d;border-radius:4px;padding:3px 8px;')
        self.drift_btn=button('穿焦漂移',self.inspect_drift)
        self.drift_btn.setToolTip('查看空中像重心随离焦的变化，可与关闭六镜投影镀膜的结果对照。')
        self.drift_btn.hide()
        self.budget_btn=button('光学虚化',self.inspect_budget)
        self.budget_btn.setAccessibleName('光学虚化')
        self.budget_btn.setStyleSheet('QPushButton{background:#e0f1ef;color:#006762;border:1px solid #83bdb5;font-weight:600} QPushButton:hover{background:#c5e9e3} QPushButton:disabled{color:#718d8c}')
        self.budget_btn.hide()
        self.pupil_btn=button('瞳面能量',self.inspect_pupil)
        self.pupil_btn.setToolTip('按曝光时的设置对照照明、入瞳和出瞳热图，单独查看切趾分布。')
        self.pupil_btn.hide()
        self.rcwa_btn=button('RCWA 判定',self.inspect_rcwa)
        self.rcwa_btn.setAccessibleName('RCWA 判定')
        self.rcwa_btn.hide()
        strip=W.QHBoxLayout()
        strip.addWidget(self.integration,1);strip.addWidget(self.rcwa_btn);strip.addWidget(self.pupil_btn)
        strip.addWidget(self.drift_btn);strip.addWidget(self.budget_btn)
        panel.addLayout(strip)
        self.tabs=W.QTabWidget();panel.addWidget(self.tabs,1)
        # Reserve room for the panel headers, coordinate readouts and axes.
        # On short screens only the result scrolls, leaving the controls visible.
        def result_tab(page, title, height):
            scroll=W.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(W.QFrame.NoFrame)
            page.setMinimumHeight(height)
            scroll.setWidget(page)
            self.tabs.addTab(scroll,title)
        self.view=Viewer();result_tab(self.view,'成像与计量',345)
        self.view.request_stack.connect(self.start_section)
        self.analysis=Analysis();result_tab(self.analysis,'焦面 × 剂量',320)
        self.analysis.selected.connect(self.pick)
        self.comparison=Comparison();result_tab(self.comparison,'优化前后对照',390)
        self.tabs.setTabEnabled(2,False)
        self.summary=label('尚未计算','muted');self.summary.setWordWrap(True);panel.addWidget(self.summary)
        self.summary.setMinimumHeight(2*self.summary.fontMetrics().lineSpacing()+2)
        self.sliders=[]
        self.browser=result_browser.Browser(self)
        self.browser.ready.connect(self._show_frame)
        self.browser.failed.connect(self._frame_error)
        self.browser.idle.connect(self._browser_idle)
        self.refreshing=self.closing=self.refresh_failed=False
        self.waiting_worker=None
        self.displayed=None
        self.preview_timer=C.QTimer(self,singleShot=True)
        self.preview_timer.timeout.connect(self._preview)
        self.preview_info=label('', 'muted')
        self.preview_info.setAlignment(Qt.AlignCenter)
        self.preview_info.setWordWrap(True)
        self.view.pages.addWidget(self.preview_info)
        self.browse=W.QFrame();self.browse.setObjectName('panel');b=line(self.browse,9)
        for title in ('离焦','剂量'):
            b.addWidget(label(title))
            slider=W.QSlider(Qt.Horizontal);slider.valueChanged.connect(self.draw);self.sliders.append(slider)
            slider.sliderReleased.connect(self.draw)
            b.addWidget(slider,1)
        self.return_best=button('返回最优点',self.best);b.addWidget(self.return_best)
        self.adopt=button('采用当前点',self.apply_point);b.addWidget(self.adopt)
        self.retry=button('重新加载',self.draw);self.retry.hide();b.addWidget(self.retry)
        self.browse.setEnabled(False);panel.addWidget(self.browse)
        tools=W.QHBoxLayout();panel.addLayout(tools)
        for t,cb in [('衍射级次',self.orders),('光子统计',self.stats),('收敛检查',lambda:self.editor('fidelity')),('编辑优化版图',self.edit_result)]:
            btn=button(t,cb);tools.addWidget(btn);self.editables.append(btn)
            if t=='光子统计':self.stats_btn=btn
        self.use=btn;btn.setEnabled(False)
        self.light_only=button('只采用优化光源',self.adopt_source)
        self.light_only.setToolTip('保留当前版图与计量目标，把优化后的照明用于曝光。')
        tools.addWidget(self.light_only);tools.addStretch()
        self.chip_btn=button('全芯片分块…',self.chip_batch)
        self.chip_btn.setToolTip('以当前成像参数为快照，按 GDS 层级和重叠窗口生成共享目录任务。')
        tools.insertWidget(tools.count()-1,self.chip_btn)
        self.editables.append(self.chip_btn)
        self.opt=button('运行联合优化',lambda:self.start('opt'),'primary')
        run=W.QFrame();run.setObjectName('panel');runrow=line(run,8)
        v=W.QVBoxLayout();self.status=label('就绪');self.status.setWordWrap(True);v.addWidget(self.status)
        self.progress=W.QProgressBar();self.progress.setTextVisible(False);self.progress.setMaximum(1000);v.addWidget(self.progress)
        runrow.addLayout(v,1);panel.addWidget(run)
        self.stop=button('取消',self.interrupt);self.stop.setEnabled(False);runrow.addWidget(self.stop)
        self.once=button('单焦面曝光',lambda:self.start('single'));runrow.addWidget(self.once)
        self.once.setToolTip('只计算当前中心离焦和剂量，不扫焦、不搜索剂量。\n勾选「狭缝积分」时仍按设定点数对各视场加权。关闭后只取中心点。')
        self.run=button('运行扫焦',lambda:self.start('process'),'primary');runrow.addWidget(self.run)
        runrow.addWidget(self.opt)
        self.empty=label('','caption');self.empty.setAlignment(Qt.AlignCenter);self.empty.setWordWrap(True)
        panel.insertWidget(panel.indexOf(self.tabs),self.empty,1)
        self.stats_box=stats
        self.tabs.currentChanged.connect(self.comparison_mode)
        self.nav.currentChanged.connect(self.switch)
        self.scanTabs.currentChanged.connect(self.sync_scan)
        self._scan_timer = C.QTimer(self, singleShot=True)
        self._scan_timer.timeout.connect(self._prepare_scan)
        self.pre_case=None
        self.precision_bar=ModelBar()
        self.precision_bar.requested.connect(self.configure_precision)
        outer.insertWidget(1,self.precision_bar)
        self.switch(0);self.mark()
    def chip_batch(self):
        from litho.ui.chip_batch import open_dialog
        try:
            self.settings.check_slit()
            self._batch_dialog=open_dialog(self, config.validate(self.settings.get()))
        except (ValueError, RuntimeError, OSError) as exc:
            self.error(str(exc))

    def check_mask_rules(self):
        from litho.cad.drc_ui import Dialog
        if self.worker or self.file_task or self.scan_busy():
            return
        optimized = self.mode==1 and self.record and self.record.get("opt") is not None and not self.stale
        cfg = layout.replay(self.record) if optimized else self.settings.get()
        try:
            dlg = Dialog(self, cfg)
        except (ValueError, TypeError, OverflowError) as exc:
            return self.error(str(exc))
        dlg.setWindowTitle("制造规则研究检查 · " + ("优化后的二值掩模（含辅助条）" if optimized else "当前版图"))
        dlg.exec()
        dlg.deleteLater()

    def configure_precision(self, choice):
        if self.worker or self.file_task or self.scan_busy() or self.closing:
            self.precision_bar.sync(self.settings.get(),self.pre_case is not None)
            return self.log("请等待当前计算或文件操作结束，再切换精度。")
        original=self.pre_case
        try:
            if self.mode==2:self.capture_scan()
            if choice=='case' and original is None:
                self.settings.check_slit()
            c=self.settings.get()
            if choice=='details':
                from litho.ui import precision_ui
                new=precision_ui.edit(self,c)
                if new is None:return
            elif choice=='case':
                new=precision.benchmark(c) if original is None else original
                if original is None:
                    # Preserve the original high-resolution profile across resampling.
                    c['weights']=list(self.settings.slit._reference)
                    if self.settings.map_active:
                        c['slit_map']=self.settings.map_original
                    self.pre_case=c
                else:
                    self.pre_case=None
            elif choice=='backend':
                new=dict(c,compute_backend=self.precision_bar.backend.currentData())
            else:
                new=precision.preset(c,choice)
            if choice=='case':
                if original is None:
                    self.settings.load(new)
                else:
                    # This draft may originally have had a different Y sample count.
                    self.settings.install(new)
                self.reset_scan()
            else:
                # An optical preset must not replace unsaved CAD or slit drafts.
                keys=precision.OPTIONAL | {'polarization','mask3d_on'}
                if all(c.get(k)==new.get(k) for k in keys):
                    return
                precision.validate(new)
                self.settings.apply_models(new)
                if self.mode==2 and self.plan:
                    self.plan.base=self.settings.get()
                    self.sync_scan(self.scanTabs.currentIndex())
            self.log('计算模型 · '+precision.describe(new))
        except Exception as exc:
            self.pre_case=original
            self.precision_bar.sync(self.settings.get(),original is not None)
            self.error(exc)

    def start_tour(self):
        if self.tour is not None or self.closing:return
        if self.worker or self.scan_busy() or self.file_task or self.refreshing:
            W.QToolTip.showText(self.tour_btn.mapToGlobal(self.tour_btn.rect().bottomLeft()),
                                '当前任务结束后即可开始示教。',self.tour_btn)
            return
        focus=self.focusWidget()
        if isinstance(focus,W.QAbstractSpinBox) and self.isAncestorOf(focus):
            edit=focus.findChild(W.QLineEdit)
            if edit is not None and edit.isModified() and focus.cleanText()!=focus.textFromValue(focus.value()):
                W.QToolTip.showText(focus.mapToGlobal(focus.rect().bottomLeft()),
                                    '此处还有未确认的输入。请先按回车确认，或改回原值后再打开示教。',focus)
                return
        from litho.ui.guided_tour import Guide
        self.settings.scroll_timer.stop()
        self.tour=Guide(self)
        self.tour.begin()
    def comparison_mode(self,index):
        for w in (self.browse,self.stats_box,self.summary):
            w.setVisible(index!=2 and self.record is not None)
    def diagnose(self):
        W.QMessageBox.information(self,'采样与资源检查','\n\n'.join(sampling.diagnostics(self.settings.get())) or '当前配置未发现明显的采样风险。仍需进行收敛检查。')
    @staticmethod
    def _log_line(text):
        return time.strftime('%H:%M:%S')+'   '+str(text)
    def log(self,t):
        self._flush_progress()
        entry=self._log_line(t)
        self.logs.appendPlainText(entry)
        if self._run_log is not None:self._run_log.append(entry)
    def _flush_progress(self):
        self._log_timer.stop()
        if not self._progress_batch:return
        f,t,_=self._progress_batch[-1]
        lines=[entry for _,_,entry in self._progress_batch]
        self._progress_batch.clear()
        if self._run_log is not None:self._run_log.extend(lines)
        self.logs.appendPlainText('\n'.join(lines[-10000:]))
        self.progress.setValue(round(f*1000))
        if not (self.worker and self.worker.stop.is_set()):
            self.status.setText(t)
    def save_log(self):
        self._flush_progress()
        f,_=W.QFileDialog.getSaveFileName(self,'保存计算日志','计算日志.txt','文本 (*.txt)')
        if f:
            try:Path(f).write_text(self.logs.toPlainText(),'utf8')
            except Exception as e:self.error(e)
    def showEvent(self, event):
        super().showEvent(event)
        if self.plan is None and self.mode != 2:
            self._scan_timer.start(160)

    def _prepare_scan(self):
        # Prepare only blank forms after first paint. Never attach them to
        # settings, start a simulation, or retain a large project in this path.
        if (self.closing or not self.isVisible() or self.mode == 2 or self.worker
                or self.file_task or self.refreshing or self.plan is not None
                or self.settings.params.get('scan12c') or W.QApplication.activeModalWidget()):
            return
        if self.scanTabs.count() < 2:
            self._append_scan_page({})
            if self.scanTabs.count() < 2:
                self._scan_timer.start(35)

    def _append_scan_page(self, c):
        planning = self.scanTabs.count() == 0
        if planning:
            from litho.ui.scanning.scan_ui import Editor
        else:
            from litho.ui.scanning.wafer_ui import Editor
        # Attach before adding controls so Qt styles the widget tree only once.
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        self.scanTabs.addTab(scroll, '轨迹规划与调焦调平' if planning else '晶圆曝光与计量')
        page = Editor(scroll.viewport(), c, embedded=True).embed(self.log)
        scroll.setWidget(page)
        if planning:
            page.summary.setMaximumHeight(70)
            page.summary.setText('先选 ETC 方案和面形。规划与 NCEz 采用 17 × 65，晶圆曝光在同一条轨迹上取 13 × 19 个点。')
        else:
            page.request_plan.connect(lambda:self.scanTabs.setCurrentIndex(0))

    def _open_scan(self):
        self._scan_timer.stop()
        c = self.settings.get()
        if self.plan is None:
            # A project may have been loaded between idle turns and this click.
            if self.scanTabs.count() and c.get('scan12c'):
                self._clear_scan_pages()
            while self.scanTabs.count() < 2:
                self._append_scan_page(c)
            self.plan, self.wafer = (self.scanTabs.widget(i).widget() for i in (0, 1))
            self.wafer.base = c
        self.plan.base = c
        if self.scanTabs.currentIndex() == 1:
            self.sync_scan(1)
        self.pages.setCurrentIndex(1)

    def capture_scan(self):
        if self.plan:
            p=self.plan.scan_params()
            p['focus_step']=self.wafer.step.value()
            self.settings.params['scan12c']=p
    def sync_scan(self,index):
        if self.wafer and self.scan_busy():
            with C.QSignalBlocker(self.scanTabs):
                self.scanTabs.setCurrentIndex(0 if self.plan.busy else 1)
            return
        if index==1 and self.wafer:
            self.capture_scan()
            self.wafer.planned=self.plan.result
            # Controls replace their values. Both job launchers detach mutable data.
            self.wafer.base=self.settings.get()
            self.wafer.settings_changed()
    def scan_busy(self):
        return self.wafer is not None and (self.wafer.job is not None or self.plan.busy)
    def switch(self,i):
        if self.tour is not None:self.tour.finish()
        if self.worker or self.scan_busy():
            with C.QSignalBlocker(self.nav):self.nav.setCurrentIndex(self.mode)
            return
        if self.mode==2:self.capture_scan()
        elif self.mode>=0:
            self.results[self.mode]=(self.record,self.stale)
            self.positions[self.mode]=([w.value() for w in self.sliders],self.tabs.currentIndex())
        self.preview_timer.stop()
        self.browser.cancel()
        self.refreshing=self.refresh_failed=False
        self.retry.hide()
        self.mode=i;self.export_btn.setVisible(i!=2)
        self.tour_btn.setToolTip(f'逐步了解「{self.nav.tabText(i)}」的操作流程，按 Esc 随时退出。')
        self.setWindowTitle(APP_TITLE+'    ·    '+self.nav.tabText(i))
        self.chip_btn.setVisible(i==0)
        if i==2:
            self._open_scan()
            return
        self.pages.setCurrentIndex(0)
        for w in (self.opt,self.use,self.light_only,self.settings.sections[6][0]):w.setVisible(i==1)
        self.settings.sections[6][0].setChecked(i==1)
        self.settings.verticalScrollBar().setValue(0)
        for w in (self.once,self.run):w.setVisible(i==0)
        self.tabs.setTabVisible(2,i==1)
        self.record,old=self.results.pop(i,(None,False))
        self.display(bool(self.record));self.enable(True)
        if self.record:
            pos,tab=self.positions[i]
            self.present(self.record,pos)
            self.tabs.setCurrentIndex(tab);self.comparison_mode(tab)
            if old:
                self.stale=True;self.status.setText('配置已更改，图表仍为上次计算结果。')
        else:
            self.status.setText('就绪');self.progress.setValue(0)
            self.empty.setText('选择版图和照明后，点击右下角的「单焦面曝光」或「运行扫焦」。' if i==0 else '选择 SMO、OPC 或 SRAF，可独立或组合运行。\n\n运行后可对比版图、光源和显影结果。')
    def display(self,ready):
        self.empty.setVisible(not ready)
        if not ready:
            self.drift_btn.hide();self.budget_btn.hide();self.pupil_btn.hide();self.rcwa_btn.hide()
        for w in (self.tabs,self.stats_box,self.integration,self.summary,self.browse):w.setVisible(ready)
    def mark(self):
        self._revision+=1
        for k,(rec,_) in self.results.items():self.results[k]=(rec,True)
        c=self.settings.get()
        self.precision_bar.sync(c,self.pre_case is not None)
        self.settings.items['mask3d_on'].setEnabled(not c.get('em_on'))
        self.settings.items['mask3d_on'].setText('阴影由 RCWA 求解' if c.get('em_on') else '掩模阴影')
        self.settings.items['mask3d_on'].setToolTip('RCWA 已包含吸收层遮挡，不重复使用几何阴影。'
            if c.get('em_on') else '按吸收层厚度和倾斜入射角估算单侧遮挡。')
        self.unlock.setVisible(bool(c.get('mask_reference')))
        self.gridlabel.setText(f"{c['n']}²   ·   {c['size']/c['n']:.3g} nm/px")
        if self.plan and self.mode!=2:self.plan.base=c
        if self.record is not None:
            self.stale=True;self.status.setText('配置已更改，图表仍为上次计算结果。')
    def unfreeze(self):
        c=self.settings.get();c.pop('mask_reference',None)
        self.settings.load(c)
    def example(self):
        self.pre_case=None
        self.settings.load(precision.engineering_example());self.reset_scan()
    def ideal(self):
        c=self.settings.get()
        for key in ['mask3d_on','pupil_on','apo_on','flare_on','oob_on','stochastic_on','scan_on','aberration_on','jitter_on','resist_on']:c[key]=False
        c.update(focus=0.,polarization='scalar',precision_mode='fast',em_on=False,trace_on=False,
                 dynamic_jacobian=False,jones_on=False,tmm_on=False,image_etc_on=False);self.settings.load(c)
    def error(self,e):
        msg=W.QMessageBox(self);msg.setWindowTitle('请检查输入或配置');msg.setIcon(W.QMessageBox.Warning)
        text=str(e).strip();msg.setText(text.splitlines()[-1] if text else '任务未完成')
        if '\n' in text:msg.setDetailedText(text)
        msg.exec()
    def _start_file(self,name,operation,*args):
        if self.file_task or self.closing:return
        task=self.file_task=FileTask(self,name,operation,args)
        task.page,task.revision=self.mode,self._revision
        task.context=(id(self.record),self.displayed)
        if name=='保存配置':task.saved_scan=args[1].get('scan12c')
        for w in self.file_actions:w.setEnabled(False)
        if name=='载入配置':
            # Modal only during replacement. Exports run beside the live viewer.
            dlg=self.file_dialog=W.QProgressDialog('正在校验项目…','取消',0,0,self)
            dlg.setWindowTitle(name)
            dlg.setWindowModality(Qt.WindowModal)
            dlg.setMinimumDuration(0)
            dlg.setAutoClose(False)
            dlg.setAutoReset(False)
            dlg.canceled.connect(self._cancel_file)
            dlg.show()
        self.file_label.setText(name+'…')
        self.file_progress.setRange(0,0)
        self.file_cancel.setEnabled(True)
        self.file_strip.show()
        task.tick.connect(self._file_progress)
        task.finished.connect(self._finish_file)
        task.start()
    def _file_progress(self,fraction,message):
        if self.file_task is None or self.file_task.stop.is_set():return
        self.file_label.setText(message)
        if fraction>0:
            self.file_progress.setRange(0,1000)
            self.file_progress.setValue(round(fraction*1000))
        if self.file_dialog:self.file_dialog.setLabelText(message)
    def _cancel_file(self):
        if self.file_task:
            self.file_task.stop.set()
            self.file_cancel.setEnabled(False)
            self.file_label.setText('正在取消文件操作…')
    def _finish_file(self):
        task=self.file_task
        if self.file_dialog:
            self.file_dialog.hide();self.file_dialog.deleteLater();self.file_dialog=None
        self.file_strip.hide()
        try:
            if task.error:
                msg=task.name+'失败'
                if not self.closing:self.error(task.error)
            elif task.output is None or (task.name=='载入配置' and (self.closing or task.stop.is_set())):
                msg=task.name+'已取消'
            elif task.name=='载入配置':
                self.pre_case=None
                self.settings.install(task.output)
                self.reset_scan()
                msg='配置已载入，请按需运行计算。'
            else:
                msg=('结果已保存到 ' if task.name=='导出结果' else '配置已保存到 ')+str(task.output)
                if task.name=='保存配置':
                    if self.mode==2:self.capture_scan()
                    if task.revision!=self._revision or task.saved_scan!=self.settings.params.get('scan12c'):
                        msg='已保存此前配置，当前修改尚未保存 · '+str(task.output)
            self.log(msg)
            current=(task.page==self.mode and task.context==(id(self.record),self.displayed))
            if current and not self.worker and self.mode!=2 and not self.refreshing:
                self.status.setText(msg)
        finally:
            self.file_task=None
            task.deleteLater()
            self._selection_controls()
            if self.closing:C.QTimer.singleShot(0,self.close)
    def open(self):
        if self.worker or self.scan_busy() or self.file_task:return
        f,_=W.QFileDialog.getOpenFileName(self,'载入配置','','配置 (*.json)')
        if f:
            if self.mode==2:self.capture_scan()
            self._start_file('载入配置',desktop_io.load_config,Path(f),self.settings.get())
    def _clear_scan_pages(self):
        if self.mode==2 and self.tour is not None:self.tour.finish()
        self.plan = self.wafer = None
        with C.QSignalBlocker(self.scanTabs):
            while self.scanTabs.count():
                page = self.scanTabs.widget(0)
                self.scanTabs.removeTab(0)
                page.deleteLater()

    def reset_scan(self):
        self._scan_timer.stop()
        self._clear_scan_pages()
        if self.mode == 2:
            self._open_scan()
        elif self.isVisible():
            self._scan_timer.start(160)

    def save(self):
        if self.scan_busy():return self.log('导入或计算尚未结束，完成后再保存配置。')
        try:self.settings.check_slit()
        except ValueError as e:return self.error(e)
        if self.plan and self.plan.weights_error.text():
            self.nav.setCurrentIndex(2)
            self.scanTabs.setCurrentIndex(0)
            self.plan._check_weights()
            return
        if self.mode==2:self.capture_scan()
        f,_=W.QFileDialog.getSaveFileName(self,'保存当前配置','曝光配置.json','配置 (*.json)')
        if f:self._start_file('保存配置',desktop_io.save_config,Path(f),self.settings.get())
    def editor(self,module,config_in=None):
        if self.worker:return
        try:
            obj=importlib.import_module(_EDITOR_MODULES[module])
            out=obj.edit(self,config.snapshot(config_in or self.settings.get()))
            if isinstance(out,dict):
                # Scan panels own a snapshot. Discard it when the shared
                # calibration was changed through the machine data editor.
                old = self.settings.params.get('scan12c',{}).get('objective_matrix')
                new = out.get('scan12c',{}).get('objective_matrix')
                self.settings.load(out)
                if self.plan and old != new:
                    self.reset_scan()
                return True
        except Exception:self.error(traceback.format_exc())
    def adopt_source(self):
        if not self.record or not self.record['opt']:return
        c=self.settings.get()
        c.update(source='custom',source_points=copy.deepcopy(self.record['opt']['source_points']))
        self.settings.load(c);self.nav.setCurrentIndex(0)
        self.status.setText('已采用优化光源，保留当前版图。请运行曝光复核。')
    def edit_result(self):
        r=self.record
        if r is None or not r['opt']:return
        # An older optimization snapshot must not replace current stage
        # settings or the objective calibration when replaying the mask.
        replay=layout.replay(r)
        replay.pop('scan12c',None)
        if 'scan12c' in self.settings.params:
            replay['scan12c']=self.settings.params['scan12c']
        if self.editor('cad_ui',replay):
            self.nav.setCurrentIndex(0)
            if self.settings.params.get('mask_reference'):
                self.status.setText('已锁定原目标。单焦面曝光或扫焦只复算成像与显影。')
            else:
                self.status.setText('已采用新导入的版图作为曝光目标。')
    def stats(self):
        if self.refreshing or self.refresh_failed:return
        if not self.record:return self.error('请先运行一次曝光。')
        import litho.ui.imaging.metrology_ui as metrology_ui
        r=self.record
        metrology_ui.show_stats(self,r['c'],r['goal'],self.current_img,self.current_dose)
    def preview_pupil(self):
        if self.worker or self.closing or self.mode==2:return
        from litho.ui.imaging import pupil_energy_ui
        try:
            self.settings.check_slit()
            c=config.validate(self.settings.get())
            if not pupil_energy_ui.show(self,c,pupil_energy.source_preview(c),preview=True):return
            if c['size']>4096 or c['n']>2048:
                need=sampling.required_grid(c)
                if need is None or need>c['n']:return self.error(sampling.grid_hint(c))
        except Exception as e:return self.error(e)
        if self.closing or self.worker:return
        self.preview_timer.stop()
        self.browser.cancel()
        self.enable(False);self.progress.setValue(0)
        self.status.setText('按预览时的配置计算入瞳与出瞳功率…')
        w=self.worker=Worker(c,'pupil',self)
        w.tick.connect(self.progress_update);w.finished.connect(self.complete)
        if self.browser.job is None:w.start()
        else:self.waiting_worker=w
    def inspect_rcwa(self):
        if self.worker or self.closing or self.mode==2 or not self.record:return
        from litho.ui.imaging import rcwa_status_ui
        r=self.record["result"]
        if r.get("rcwa_convergence"):
            rcwa_status_ui.show(self,r["rcwa_reports"],r["rcwa_convergence"])
    def inspect_pupil(self):
        if self.worker or self.closing or self.mode==2 or not self.record:return
        from litho.ui.imaging import pupil_energy_ui
        report=self.record['result'].get('pupil_energy')
        if report is not None:
            pupil_energy_ui.show(self,self.record['c'],report,stale=self.stale)
    def orders(self):
        if self.worker or self.closing:return
        if self.record and not self.stale:
            c,m=self.record['c'],self.record['mask']
        else:
            c,m=self.settings.get(),None
        self.preview_timer.stop()
        self.browser.cancel()
        self.enable(False)
        self.progress.setValue(0)
        self.status.setText("准备各照明方向的衍射级次…")
        w=self.worker=Worker((c,m),'orders',self)
        w.tick.connect(self.progress_update)
        w.finished.connect(self.complete)
        if self.browser.job is None:w.start()
        else:self.waiting_worker=w
    def apply_point(self):
        if self.refreshing or self.refresh_failed or self.worker or not self.record:return
        c=self.settings.get();c.update(dose=self.current_dose,focus=self.current_focus)
        for k,name in [('focus','中心离焦'),('dose','剂量')]:
            w=self.settings.items[k]
            if not w.minimum()<=c[k]<=w.maximum():
                return self.error(f'选中点的{name}超出输入范围，未更改配置。')
        self.settings.load(c)
    def help(self):
        dlg=W.QDialog(self);dlg.setWindowTitle('使用说明与参考资料');dlg.resize(940,760)
        t=W.QTabWidget();W.QVBoxLayout(dlg).addWidget(t)
        for name,file in [('使用说明','README.md'),(f'V{VERSION} 研究功能','docs/RESEARCH_22.md'),
                          ('掩模缺陷','docs/MASK_PHYSICS.md'),('制造规则','docs/MRC.md'),
                          ('逆向光刻','docs/ILT.md'),('全芯片分块','docs/CHIP_BATCH.md'),
                          ('RCWA 设置','docs/RCWA_21.md'),('工程差距','docs/ENGINEERING_GAPS.md'),
                          ('精度与求解','docs/V2_MODELS.md'),('模型与计量','docs/HANDBOOK.md'),
                          ('模型依据','docs/V2_REFERENCES.md'),('桌面与网页对照','docs/AUDIT.md'),
                          ('参考资料','docs/references.md')]:
            view=W.QTextBrowser();view.setOpenExternalLinks(True);view.document().setDocumentMargin(22)
            view.setMarkdown((ROOT/file).read_text('utf-8-sig'));t.addTab(view,name)
        dlg.exec();dlg.deleteLater()
    def enable(self,on):
        self.settings.set_busy(not on)
        for w in [self.opt,self.run,self.once,*self.editables]:w.setEnabled(on)
        self.precision_bar.setEnabled(on)
        self.nav.setEnabled(on);self.stop.setEnabled(not on)
        self.tour_btn.setEnabled(on)
        self.analysis.setEnabled(on)
        self.view.compute.setEnabled(on)
        self.browse.setEnabled(on and self.record is not None)
        self.use.setEnabled(bool(on and self.record and self.record['opt']))
        self.light_only.setEnabled(self.use.isEnabled())
        self._selection_controls()
    def _selection_controls(self):
        ready=not self.refreshing and not self.refresh_failed and self.worker is None and self.mode!=2 and self.run.isEnabled()
        self.browse.setEnabled(self.record is not None and (self.run.isEnabled() or self._browse_previous()))
        self.adopt.setEnabled(ready and self.record is not None)
        self.export_btn.setEnabled(ready and self.record is not None and self.file_task is None)
        self.file_actions[0].setEnabled(self.file_task is None and self.worker is None and self.run.isEnabled())
        self.file_actions[1].setEnabled(self.file_task is None)
        self.stats_btn.setEnabled(ready and self.record is not None)
        self.drift_btn.setEnabled(ready and self.record is not None)
        self.budget_btn.setEnabled(ready and self.record is not None)
        self.pupil_btn.setEnabled(ready and self.record is not None)
        self.rcwa_btn.setEnabled(ready and self.record is not None)
        self.view.compute.setEnabled(ready)
        self.view.setEnabled(not (self.refreshing or self.refresh_failed))
    def _browse_previous(self):
        return bool(self.worker and self.worker.kind in ('single','process','opt')
                    and self.waiting_worker is None and self.record and not self.closing)
    def _budget_caption(self):
        r=self.record['result']
        if 'slit_budget' not in r:return
        f=self.current_focus
        optical=r.get('slit_optical')
        if optical and optical['focus_nm']==f:
            report=optical
            name='图案衍射'
        else:
            report=slit_budget.at_focus(r['slit_budget'],f)
            name='满瞳近轴'
        self.budget_btn.setText('光学虚化 · '+name)
        self.budget_btn.setToolTip(name+f' · 读出焦面 {f:+g} nm\n'+slit_budget.brief(report)
            +'\n查看各点光强、XYZ、各项贡献和综合虚化。可按实际掩模逐点复算衍射。')
    def inspect_budget(self):
        if (not self.record or self.mode==2 or self.worker or self.closing or self.refreshing
                or self.refresh_failed or 'slit_budget' not in self.record['result']):return
        from litho.ui.imaging import slit_budget_ui
        rec=self.record
        focus=self.current_focus
        opts=slit_budget_ui.show(self,rec,focus)
        if not opts or self.closing or rec is not self.record:return
        span,steps=opts
        self.log(f'光学虚化 · 逐点衍射 · 读出焦面 {focus:+g} nm · 扫焦 ±{span:g} nm × {steps} 点')
        self.enable(False);self.progress.setValue(0)
        self.status.setText('准备逐点衍射复算…')
        args=(rec['c'],rec['mask'],focus,span,steps,self.current_img)
        w=self.worker=Worker(args,'budget',self)
        w.tick.connect(self.progress_update);w.finished.connect(self.complete)
        w.start()
    def inspect_drift(self):
        if (not self.record or self.worker or self.closing or self.mode==2
                or 'centroid_nm' not in self.record['result']):return
        from litho.ui.imaging import drift_ui
        if not drift_ui.show(self,self.record,self._point()[0]):return
        self.enable(False);self.progress.setValue(0)
        self.status.setText('仅关闭投影镀膜，重算同一组焦面…')
        w=self.worker=Worker(self.record,'drift',self)
        w.tick.connect(self.progress_update);w.finished.connect(self.complete)
        w.start()
    def start_section(self):
        if self.refreshing or self.refresh_failed or self.worker or self.record is None or len(self.record['result']['focus'])!=1:
            return
        self.log("补算轴向空中像 · 复用当前结果对应的掩模和光源")
        self.enable(False)
        self.progress.setValue(0)
        self.status.setText("正在计算空中像截面…")
        w=self.worker=Worker(self.record,'section',self)
        w.tick.connect(self.progress_update)
        w.finished.connect(self.complete)
        w.start()
    def start(self,kind):
        if self.worker:return
        try:
            self.settings.check_slit()
            c=config.validate(self.settings.get())
        except Exception as e:return self.error(e)
        if c['size']>4096 or c['n']>2048:
            need=sampling.required_grid(c)
            if need is None or need>c['n']:
                self.settings.expand(0)
                return self.error(sampling.grid_hint(c))
        if kind!='single':
            try:process._axes(c)
            except ValueError as e:
                self.settings.expand(1)
                return self.error(e)
        self._flush_progress()
        self._run_log=[]
        self.log('开始 · '+dict(process='焦面与剂量搜索',single='单焦面曝光',opt='光源与掩模优化')[kind])
        source_desc='独立候选池' if kind=='opt' and c['smo_on'] and c['smo_mode'] in ('grid','annulus') else c['source']
        self.log(f"网格 {c['n']}² · 像方 {c['size']} nm · λ {c['wavelength']} nm · NA {c['na']} · 光源 {source_desc}")
        self.log('计算模型 · '+precision.describe(c))
        self.log('启用模块 · '+' / '.join(w.text() for k,w in self.settings.items.items() if isinstance(w,W.QCheckBox) and w.isChecked() and (kind=='opt' or k not in ('smo_on','smo_expand','opc_on','sraf_on'))))
        self.log(slit_profile.integration_summary(c))
        if kind=='single':self.log(f"固定离焦 {c['focus']:g} nm · 固定剂量 {c['dose']:g} mJ/cm²")
        diag=dict(c,focus_span=0.,focus_steps=1,dose_mode='fixed') if kind=='single' else c
        if kind=='opt' and c['smo_on'] and c['smo_mode'] in ('grid','annulus'):
            import litho.optimization.illumination_solve as illum
            self.log(self.settings.smo_hint.text())
            try:
                pool=illum.basis(c['smo_mode'])
                if c['n']>=2048:
                    self.log(f"高分辨率优化 · 每轮光源搜索有 {len(pool)} 个候选方向，需逐方向传播。建议先用较小的局部版图试算。")
                points=illum.start(c,pool)
                diag=dict(c,source='custom',source_points=points.tolist())
            except ValueError as e:
                self._run_log=None
                return self.error(e)
        for note in sampling.diagnostics(diag):self.log(note)
        self.browser.cancel()
        self.preview_timer.stop()
        self.enable(False);self.progress.setValue(0);self.status.setText('准备曝光计算…')
        w=self.worker=Worker(c,kind,self)
        w.tick.connect(self.progress_update);w.finished.connect(self.complete)
        if self.browser.job is None:
            w.start()
        else:
            self.waiting_worker=w
        self._selection_controls()
    def progress_update(self,f,t):
        self._progress_batch.append((f,t,self._log_line(f"{100*f:5.1f}%  {t}")))
        if not self._log_timer.isActive():self._log_timer.start(60)
    def interrupt(self):
        if self.worker:
            self.worker.stop.set()
            self.stop.setEnabled(False)
            self.status.setText('正在安全取消…')
    def complete(self):
        self._flush_progress()
        w=self.worker;self.worker=None
        try:
            if w.error:
                self.status.setText('未完成，保留上次结果');self.error(w.error)
            elif w.output is None or w.stop.is_set():self.status.setText('任务已取消')
            elif w.kind=='pupil':
                from litho.ui.imaging import pupil_energy_ui
                self.status.setText('已计算草稿瞳面功率，原曝光结果保持不变。')
                if not self.closing:
                    pupil_energy_ui.show(self,w.c,w.output,preview=True)
            elif w.kind=='budget':
                self.record['result']['slit_optical']=w.output
                msg=f"逐点衍射 · 焦面 {w.output['focus_nm']:+g} nm · "+slit_budget.brief(w.output)
                if self.stale:msg+=' · 当前设置已改动，使用上次曝光参数。'
                self.record['log']=self.record.get('log','')+'\n'+msg
                self._budget_caption()
                self.status.setText(msg);self.progress.setValue(1000)
                if not self.closing:C.QTimer.singleShot(0,self.inspect_budget)
            elif w.kind=='drift':
                result=self.record['result']
                result.update(w.output)
                msg='穿焦对照 · 关闭六镜投影镀膜 · '+focus_drift.describe(result['focus'],result['centroid_no_tmm_nm'])
                self.record['log']=self.record.get('log','')+'\n'+msg
                self.status.setText(msg);self.progress.setValue(1000)
                if not self.closing:C.QTimer.singleShot(0,self.inspect_drift)
            elif w.kind=='orders':
                import litho.ui.imaging.orders_ui as orders_ui
                orders_ui.show_orders(self,*w.c,data=w.output,combined=True)
                self.status.setText(f"已打开一维理想线栅 · {len(w.output.op.beams)} 个照明方向")
            elif w.kind=='section':
                self.record['stack']=w.output
                self.view.set_stack(*w.output,self.current_focus)
                self.view.locate(*self.view.xy)
                focus=w.output[0]
                self.status.setText(f"轴向截面 · {len(focus)} 个焦面，离焦 {focus[0]:g} 至 {focus[-1]:g} nm，层间线性插值。"+
                                    ('配置已更改，仍显示上次曝光结果。' if self.stale else '原曝光计量保持不变。'))
            else:
                self.present(w.output)
                w.output['log']='\n'.join([*(self._run_log or []),self.status.text()])
        except Exception:self.error(traceback.format_exc())
        finally:
            self._run_log=None
            self.log(w.error or self.status.text());self.enable(True);w.deleteLater()
            if self.closing:
                C.QTimer.singleShot(0,self.close)
            elif self.refreshing and self.browser.target is None:
                self.draw()
    def present(self,record,selection=None):
        self.preview_timer.stop()
        self.browser.bind(record)
        self.results.pop(self.mode,None)
        self.refreshing=self.refresh_failed=False
        self.retry.hide()
        self.displayed=None
        self.display(True);self.record=record;self.stale=False
        c=record['c'];r=record['result'];opt=record['opt']
        self.drift_btn.setVisible('centroid_nm' in r)
        self.budget_btn.setVisible('slit_budget' in r)
        self.pupil_btn.setVisible(r.get('pupil_energy') is not None)
        verdict=r.get('rcwa_convergence')
        self.rcwa_btn.setVisible(bool(verdict))
        if verdict:
            color,bg,edge={'confirmed':('#006762','#e0f1ef','#83bdb5'),
                'unchecked':('#33546b','#edf4fa','#afc4d4'),
                'unconfirmed':('#814405','#fff2d8','#e2b967')}[verdict['status']]
            self.rcwa_btn.setStyleSheet(f'QPushButton{{background:{bg};color:{color};border:1px solid {edge};font-weight:600}} '
                f'QPushButton:hover{{border-color:{color}}} QPushButton:disabled{{color:#718d8c}}')
            self.rcwa_btn.setToolTip(verdict["headline"]+'\n'+verdict["advice"]+'\n点击查看本次曝光各光源的判定和增阶记录。')
        self.integration.setText('本次结果  ·  '+slit_profile.integration_summary(c))
        self.integration.setToolTip('按生成这组结果时的配置显示。修改左侧设置后需要重新计算。\n'+
                                    (slit_profile.sampling_text(c.get('scan_count',5),c.get('slit_width',2.5))
                                     if c.get('scan_on',True) else '只使用狭缝中心，忽略其他位置的光强。'))
        if r.get('rcwa_reports'):
            from litho.imaging.em_response import format_reports
            reports=r['rcwa_reports']
            label=precision.RCWA_METHODS[c.get('rcwa_method','full')]
            if verdict and verdict['status']=='unconfirmed':
                from litho.imaging.rcwa_convergence import percentage
                label+=' · 未确认收敛的照明权重 '+percentage(verdict['unconfirmed_weight'])
            elif verdict and verdict['status']=='unchecked':
                label+=' · 未做增阶判定'
            elif any(row['failed'] for row in reports.values()):
                label+=' · 未确认收敛'
            elif any(row['checked'] for row in reports.values()):
                label+=' · '+('局部' if c.get('rcwa_method','full')!='full' else '')+'复谱变化达标'
            self.integration.setText(self.integration.text()+'  ·  RCWA '+label)
            self.integration.setToolTip(self.integration.toolTip()+'\n'+format_reports(reports))
        self.tabs.setTabEnabled(2,opt is not None)
        self.tabs.setTabEnabled(1,record['kind']!='single')
        if record['kind']!='single':self.analysis.set_result(c,record['goal'],r)
        for slider,axis in zip(self.sliders,['focus','dose']):
            slider.setTracking(True)
            slider.setToolTip('拖动时显示缩略预览，松开后恢复全分辨率。' if result_browser.large(record) else '')
            slider.blockSignals(True);slider.setRange(0,len(r[axis])-1);slider.blockSignals(False)
        self.pick(*(selection if selection is not None else r['best']))
        if opt is not None and getattr(self,'_compared',None) is not opt:
            prepared=record.pop('_comparison',None)
            if prepared is None:prepared=prepare_comparison(record,lambda:False)
            self.comparison.set_prepared(prepared)
            self._compared=opt
        self.tabs.setCurrentIndex(2 if opt is not None else 0)
        self.comparison_mode(self.tabs.currentIndex())
        self.progress.setValue(1000)
        self.return_best.setEnabled(bool(r['found']))
        self.return_best.setText('返回最优点' if r['passed'].any() else '返回候选点')
        state=('已完成' if r['passed'].any() else '已完成，未找到合格工况') if r['found'] else '无可测轮廓，请检查阈值或版图'
        self.status.setText(f"{state}   ·   {record['seconds']:.2f} s    |    {len(r['focus'])} 焦面 × {len(r['dose'])} 剂量")
        self.enable(True)
    def pick(self,i,j):
        if self.closing or (self.worker and not self._browse_previous()):return
        for w,v in zip(self.sliders,[i,j]):
            w.blockSignals(True);w.setValue(v);w.blockSignals(False)
        self.tabs.setCurrentIndex(0);self.draw()
    def best(self):
        if self.record:self.pick(*self.record['result']['best'])
    def _point(self):
        return tuple(w.value() for w in self.sliders)
    def draw(self,*args):
        if not self.record or self.mode==2 or self.closing or (self.worker and not self._browse_previous()):return
        rec=self.record
        key=i,j=self._point()
        if rec['kind']!='single':
            self.analysis.set_current(i,j)
        if not result_browser.large(rec):
            if not args and self.sender() in self.sliders and self.displayed==key:
                return
            c=rec['c'];r=rec['result']
            frame=process.evaluate(c,r['images'][i],r['dose'][j],rec['goal'],stochastic=c['stochastic_on'])
            return self._show_frame(key,frame)
        dragging=any(w.isSliderDown() for w in self.sliders)
        frame=self.browser.request(key,dragging)
        if frame is not None:
            return self._show_frame(key,frame)
        first=not self.refreshing
        self.refreshing=True
        self.refresh_failed=False
        self.retry.hide()
        if first:
            self._selection_controls()
            self.view.metrics.clearContents()
            self.view.pages.setCurrentWidget(self.preview_info)
            self.view.views[2].contour.setVisible(False)
            self.view.views[2].header.setText('显影响应 · 预览')
            self.view.views[0].set_data(rec['mask'],rec['c']['size'],fixed=1.)
            for panel in self.view.views[1:]:
                panel.readout.setText('松开后可读取原始像素')
                panel.im.setVisible(False)
                panel.info.setText('刷新中')
            self.view.label.setText('截面')
            for label in (self.view.legend,self.view.scale,self.view.peak,self.view.ramp):
                label.hide()
        r=rec['result']
        for label,value in zip(self.values,(f"{r['focus'][i]:+.3f}",f"{r['dose'][j]:.3f}")):
            label.setText(value)
        noisy=rec['c']['stochastic_on']
        for label,k in zip(self.values[2:4],('cd','epe')):
            value=r[k][i,j]
            label.setText(f'{value:.3f}' if not noisy and np.isfinite(value) else '—')
        if self.displayed is None:self.values[4].setText('—')
        self.values[-1].setText('预览' if dragging else '刷新中')
        self.values[-1].setStyleSheet('color:#946000')
        self.summary.setText('缩略预览仅用于定位，松开后显示原网格显影。'+
            ('随机响应将在原网格重新计算。' if noisy else '上方 CD 和 EPE 取自原网格工艺窗口。'))
        self.preview_info.setText('正在准备全分辨率显影与截面…' if not dragging else '松开滑块查看全分辨率截面与分方向计量')
        if not self.preview_timer.isActive():
            self.preview_timer.start(0 if first else 16)
    def _preview(self):
        if not self.refreshing or not self.record or self.mode==2:return
        air,resist_preview=result_browser.preview(self.record,*self._point())
        for panel,img,limit in zip(self.view.views[1:],(air,resist_preview),(None,1.)):
            if img is not None:
                panel.preview(img,self.record['c']['size'],fixed=limit)
                panel.im.setVisible(True)
                panel.info.setText('缩略预览')
            else:
                panel.im.setVisible(False)
                panel.info.setText('等待原图')
    def _frame_error(self,message):
        self.log(message)
        # Restore a known-good point without leaving the sliders on the failed one.
        if self.displayed is not None and (self.browser.token,self.displayed) in self.browser.cache:
            self.pick(*self.displayed)
        else:
            self.refreshing=False
            self.refresh_failed=True
            self.preview_timer.stop()
            self._selection_controls()
            self.retry.show()
            self.values[-1].setText('刷新失败')
            self.preview_info.setText('当前工况无法显示，请选择其他工况或重新计算。')
        self.error(message)
    def _show_frame(self,key,frame):
        if (not self.record or self.mode==2 or self.closing or
                self.record is not self.browser.record or self._point()!=key):
            return
        self.preview_timer.stop()
        rec=self.record;c=rec['c'];r=rec['result'];i,j=key
        self.current_img=im=r['images'][i];self.current_dose=d=float(r['dose'][j]);self.current_focus=f=float(r['focus'][i])
        self._budget_caption()
        if 'centroid_nm' in r:
            ref=focus_drift.reference(r['focus'],c['focus'])
            dy=r['centroid_nm'][i,1]-r['centroid_nm'][ref,1]
            if abs(dy)<.005:dy=0.
            self.drift_btn.setText(f'穿焦漂移 · ΔY {dy:+.2f} nm' if np.isfinite(dy) else '穿焦漂移 · 无信号')
            self.drift_btn.setToolTip(f"相对离焦 {r['focus'][ref]:+g} nm 的全图空中像重心变化，不能代替单线位置。\n点此查看 Y 曲线、XY 读数和投影镀膜对照。")
        dev,v,by=frame
        self.dev=dev
        peak=r.get('sraf_peak')
        if peak is not None and peak[i,j]>.9:v=dict(v,passed=False)
        focus,stack=rec.get('stack',(r['focus'],r['images']))
        self.view.set_stack(focus,stack,f)
        for panel in self.view.views[1:]:
            panel.im.setVisible(True)
        self.view.views[2].header.setText(self.view.views[2].title)
        self.view.update_data(c,rec['mask'],rec['goal'],im,dev,by)
        self.displayed=key
        self.refreshing=self.refresh_failed=False
        self.retry.hide()
        self._selection_controls()
        def num(x):return f'{x:.3f}' if x is not None and np.isfinite(x) else '—'
        dof=('≥ ' if r['clipped'] else '')+num(r['dof']) if len(r['focus'])>1 and r['limits'] else '—'
        for w,t in zip(self.values,[f'{f:+.3f}',f'{d:.3f}',num(v['cd']),num(v['epe']),dof,'合格' if v['passed'] else '超差' if v['valid'] else '失效']):w.setText(t)
        self.values[-1].setStyleSheet('color:'+('#00776e' if v['passed'] else '#ba490c'))
        a,b=r['best']
        msg=(f"最佳采样点   {r['focus'][a]:+.2f} nm   /   {r['dose'][b]:.3f} mJ/cm²" if r['found'] else '无可测点') if rec['kind']!='single' else '单焦面曝光'
        if r['found'] and not r['passed'].any():msg=msg.replace('最佳采样点','无合格点，最接近的候选')
        if r.get('limits_interp') and not r['clipped']:
            msg+=f"   ·   插值 DOF ≈ {r['dof_interp']:.2f} nm"
        if peak is not None:msg+=f'   ·   辅助区峰值 / 阈值 {peak[i,j]:.1%}（限 90%）'
        epe_limit=c.get('epe_limit',0)
        if c['pattern']=='custom':epe_limit=min(epe_limit or float('inf'),c['cd']*c['tolerance'])
        if epe_limit:msg+=f"   ·   EPE ≤ {epe_limit:g} nm"
        if c.get('mask_reference'):msg+='   ·   固定原目标'
        self.summary.setText(msg+'    ·    '+('单次随机显示，窗口按无噪声计算' if c['stochastic_on'] else 'DOF 取最佳剂量下的连续合格区间')+'    ·    '+('自绘按 EPE 判定' if c['pattern']=='custom' else f"CD 公差 ±{100*c['tolerance']:.1f}%"))
    def _browser_idle(self):
        if self.waiting_worker is not None:
            w,self.waiting_worker=self.waiting_worker,None
            w.start()
            self._selection_controls()
        elif self.closing:
            C.QTimer.singleShot(0,self.close)
    def _finish_close(self):
        if self.closing and self.isVisible():self.close()
    def closeEvent(self,event):
        if self.tour is not None:self.tour.finish()
        if not update_ui.shutdown(self):
            self.closing=True
            event.ignore()
            C.QTimer.singleShot(150,self._finish_close)
            return
        self._scan_timer.stop()
        from litho.ui.chip_batch import ChipBatchDialog
        active_batches = self.findChildren(ChipBatchDialog)
        if any(dialog.job is not None for dialog in active_batches):
            for dialog in active_batches:
                if dialog.job is not None:
                    dialog.reject()
            event.ignore()
            C.QTimer.singleShot(150,self._finish_close)
            self.closing=True
            return
        if self.scan_busy() and not getattr(self, '_waiting_scan', False):
            self._waiting_scan=True
            for panel in (self.plan,self.wafer):
                if panel.job is not None:
                    panel.job.finished.connect(self.close,Qt.QueuedConnection)
                    panel.stop()
            # A finished signal can already be queued before we connect.
            C.QTimer.singleShot(50,self._finish_close)
        for window in self.findChildren(W.QDialog):
            if window.objectName()=='orders':window.close()
        self.browser.bind(None)
        self.preview_timer.stop()
        if self.worker or self.scan_busy() or self.browser.job is not None or self.file_task is not None:
            self._cancel_file()
            self.interrupt()
            self.closing=True
            self.setEnabled(False)
            event.ignore()
            return
        event.accept()

    def export(self):
        if self.refreshing or self.refresh_failed or self.worker or self.file_task or self.mode==2:return
        if not self.record:return self.error('请先运行一次曝光。')
        dest=W.QFileDialog.getExistingDirectory(self,'选择目录，将创建独立结果文件夹')
        if not dest:return
        # Keep the selected arrays and a GUI-thread screenshot together. Later
        # slider changes install fresh frames without mutating this snapshot.
        self._start_file('导出结果',desktop_io.export_results,Path(dest),self.record,self.dev,
                         self.current_focus,self.current_dose,self.grab().toImage())


def app():
    q=W.QApplication.instance() or W.QApplication(sys.argv)
    q.styleHints().setColorScheme(Qt.ColorScheme.Light)
    q.setFont(G.QFont('Microsoft YaHei UI',10));q.setApplicationName('计算光刻研究工具');q.setStyle('Fusion');q.setStyleSheet(STYLE)
    import litho.ui.window_chrome as window_chrome
    window_chrome.install(q)
    return q
def smoke(q,w):
    for module in (
        'litho.ui.imaging.diagonal_ui',
        'litho.ui.scanning.objective_matrix_ui',
        'litho.scanning.objective_matrix_io',
        'litho.ui.machine_ui',
        'litho.cad.cad_ui',
        'litho.ui.imaging.wave_ui',
        'litho.ui.imaging.source_ui',
        'litho.ui.scanning.scan_ui',
        'litho.ui.scanning.wafer_ui',
        'litho.scanning.wafer_imaging',
        'litho.scanning.wafer_inputs',
        'litho.cad.gds_ui',
        'litho.cad.reticle_cad',
        'litho.ui.scanning.scan_track3d',
        'litho.ui.scanning.scan_nce3d',
        'litho.scanning.mirror_series',
        'litho.ui.scanning.mirror_scene',
        'litho.ui.scanning.mirror_curves',
        'litho.ui.scanning.mirror_playback',
        'litho.cad.drc_ui',
        'litho.ui.imaging.metrology_ui',
        'litho.optimization.fidelity',
        'litho.ui.imaging.orders_ui',
        'litho.ui.imaging.pupil_energy_ui',
        'litho.ui.imaging.rcwa_status_ui',
        'litho.ui.update_ui',
        'litho.scanning.moment_mirrors',
    ):
        importlib.import_module(module)
    for f in ['README.md','docs/references.md','docs/HANDBOOK.md','app.ico']:assert (ROOT/f).exists()
    c=config.defaults()
    # Exercise the frozen physics modules, not only imports.
    from litho.ui.precision_ui import Editor as ModelEditor
    from litho.imaging.mirror_trace import wave_delta, jacobian
    from litho.scanning import scan
    for f in ('docs/V2_REFERENCES.md','docs/V2_MODELS.md','docs/RCWA_21.md','docs/ENGINEERING_GAPS.md','docs/RESEARCH_22.md','docs/MASK_PHYSICS.md','docs/MRC.md'):
        assert (ROOT/f).is_file()
    sample = precision.benchmark()
    panel = ModelEditor(None, sample)
    assert panel.config()['em_on']
    assert panel.config()['rcwa_workers'] == 20
    panel.controls['rcwa_workers'].setValue(64)
    assert panel.config()['rcwa_workers'] == 64
    assert sample['rcwa_workers'] == 20
    panel.close()
    sampled = calculate(sample, 'single', lambda *_: None, lambda: False)
    assert abs(sampled['result']['cd'][0,0]-31.37634) < .01
    from litho.core import updater
    assert updater.version_key(VERSION)==updater.version_key('v'+VERSION)
    energy=sampled['result']['pupil_energy']
    assert sampled['result']['rcwa_convergence']['status']=='unchecked'
    from litho.imaging import rcwa_compare
    review=rcwa_compare.compare(sample,3,5)
    assert review["changed"] and abs(review["dcd"]-.77999)<.01
    from litho.ui.imaging.rcwa_status_ui import RcwaDialog
    inspector=RcwaDialog(w,sampled['result']['rcwa_reports'],sampled['result']['rcwa_convergence'])
    inspector.close();inspector.deleteLater()
    assert energy['closure_error'] < 1e-8 and abs(energy['source_power']-1.) < 1e-10
    assert np.allclose(energy['exit'],pupil_energy.calculate(sample,sampled['mask'])['exit'])
    for method in ('full', 'tiles', 'hybrid'):
        trial = dict(sample, rcwa_method=method, rcwa_tile_nm=64., rcwa_adaptive=True,
                     rcwa_order=8, compute_backend='gpu' if '--smoke-gpu' in sys.argv else 'cpu')
        result = calculate(trial, 'single', lambda *_: None, lambda: False)['result']
        detail = result['rcwa_reports'][0]
        assert result['rcwa_convergence']['source_count']==1 and detail['weight']==1.
        assert detail['status'] in ('confirmed','unconfirmed')
        assert detail['method'] == method and detail['checked'] > 0
        assert np.isfinite(result['images']).all()
        if '--smoke-gpu' in sys.argv:
            assert 'GPU' in detail['backend']
        if method != 'full':
            assert 0 < detail['strict_tiles'] <= detail['total_tiles']
    assert np.isfinite(jacobian(sample)).all()
    from litho.ui.chip_batch import ChipBatchDialog
    batch_window = ChipBatchDialog(None, sample)
    batch_window.close()
    if '--smoke-eig' in sys.argv:
        gpu_case = dict(sample, compute_backend='gpu', rcwa_eig='gpu',
                        pattern='H', length=48., rcwa_order=3, rcwa_workers=2,
                        source='custom', source_points=[[-.2,0.,1.],[.2,0.,1.]])
        checked = calculate(gpu_case, 'single', lambda *_: None, lambda: False)
        reports = checked['result']['rcwa_reports']
        assert len(reports)==2 and all('Xgeev' in row['backend'] for row in reports.values())
    if '--smoke-streams' in sys.argv:
        # 独立发布检查用。单点 benchmark 无法验证默认并行度。
        check = dict(precision.preset(precision.engineering_example(),"high"),compute_backend="gpu")
        engine = optics.Optics(check, layout.raster(check))
        assert engine.electromagnetic.workers == 20
        assert np.isfinite(engine.image()).all()
        used = engine.electromagnetic._executed
        assert len(used) == 48 and set(used.values()) == set(range(1,21))
        # 正式 EXE 的独立进程也必须可求解并复用 RCWA，排除子进程缺模块。
        trial=dict(precision.engineering_example(),compute_backend="gpu",em_on=True,
                   mask3d_on=False,focus_steps=3,dose_mode="fixed")
        args=simulation_host.run(execute,(trial,"process"),lambda *_:None,lambda:False)
        result=args['result']
        ref=simulation_host.run(focus_drift.compare,(trial,args['mask'],result['focus']),
                                lambda *_:None,lambda:False)
        assert len(result['rcwa_reports'])==48
        assert abs(np.diff(result['centroid_nm'][[0,-1],1])[0]+5.24953)<.01
        assert np.max(abs(ref['centroid_no_tmm_nm'][:,1]))<1e-6
        assert abs(np.diff(result['h_center_nm'][[0,-1]])[0]+7.82356)<.01
        budget=simulation_host.run(slit_budget.analyze,(trial,args['mask'],0.,150.,13,result['images'][1]),
                                   lambda *_:None,lambda:False)
        assert budget['reconstruction_error']<1e-9 and abs(budget['mean_nm'][1])>1
        assert max(budget['sigma_nm'])<1e-9
        from litho.ui.imaging.slit_budget_ui import SlitBudgetDialog
        result['slit_optical']=budget
        panel=SlitBudgetDialog(w,args,0.)
        assert panel.method.currentIndex()==1
        panel.close();panel.deleteLater()
        simulation_host.shutdown()
    assert np.linalg.norm(wave_delta(sample, q=np.eye(30)[2]*10)) > .001
    etc=scan.run(sample)['image_etc']
    assert etc['changed_fields']==1 and etc['quality_weights']['msd']==sample['image_msd_weight']
    assert np.isfinite(etc['optimized']['msd_rms_nm'])
    # A packaged calibration must survive a MAT round trip and reach ETC.
    import litho.scanning.objective_matrix as om
    import litho.scanning.objective_matrix_io as matrix_io
    import litho.scanning.etc_optics as etc_optics
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        a=np.zeros((64, 30))
        a[3, 2]=.02
        path=Path(folder)/"物镜标定.mat"
        matrix_io.save(path,om.make(a,"physical"))
        spec=matrix_io.load(path)
        result=etc_optics.prepare({},dict(scheme="3",objective_matrix=spec),[0.],[0.],[1.])
        assert result.sensitivity[0,0,3,2]==1.
    # 验证打包后的 GDS 读取进程能启动、应答并退出。
    import litho.cad.gds_ui as gds_ui
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/"测试.gds"
        gds_ui.write_gds(path,c)
        dialog=gds_ui.GdsDialog(None,c)
        try:
            dialog.load_file(path)
            deadline=time.monotonic()+30
            while dialog.busy and time.monotonic()<deadline:
                q.processEvents()
                time.sleep(.005)
            assert dialog.apply.isEnabled(),dialog.status.text()
            np.testing.assert_array_equal(layout.raster(dialog.result_config),layout.raster(c))
        finally:
            dialog.reject()
    assert w.worker is None and w.record is None and w.progress.value()==0
    assert w.tour is None
    for page in (0,1,2):
        w.nav.setCurrentIndex(page);w.tour_btn.click();q.processEvents()
        assert w.tour is not None and w.tour.isVisible()
        for step in range(len(w.tour.steps)):
            w.tour.go(step);q.processEvents()
            assert not w.tour.spot.isEmpty(), (page,step)
        w.tour.finish();q.processEvents()
        assert w.tour is None and w.record is None and not w.scan_busy()
    w.nav.setCurrentIndex(0)
    assert '节距（Pitch） 64 nm' in w.settings.pitch_hint.text()
    w.settings.sections[3][0].setChecked(True)
    profile=w.settings.items['profile']
    profile.setCurrentIndex(profile.findData('custom'));q.processEvents()
    assert w.settings.slit.text.isVisible()
    w.settings.slit.text.setPlainText('1 2 4 2 1')
    assert w.settings.get()['weights']==[1,2,4,2,1]
    np.testing.assert_allclose(w.settings.slit.plot.fractions,[.1,.2,.4,.2,.1])
    matrix=[[v]*13 for v in (1,2,4,2,1)]
    matrix[0][0]=9
    w.settings.map_panel.set_data(matrix,2.5,None,True)
    w.settings.map_panel.changed.emit()
    w.settings.slit_column.setCurrentIndex(0)
    assert w.settings.map_panel.rows==matrix and w.settings.get()['slit_column']==1
    assert w.settings.get()['slit_map']==matrix and not w.settings.slit.isVisible()
    w.settings.load(config.defaults());w.settings.sections[3][0].setChecked(False)
    assert 'Edge Placement Error' in w.view.metrics.horizontalHeaderItem(2).toolTip()
    import litho.cad.reticle_cad as reticle_cad
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/"整版.gds"
        gds_ui.write_gds(path,c,mag=4.)
        doc=reticle_cad.Editor(None,c)
        def wait_document():
            deadline=time.monotonic()+35
            while (doc.busy or doc.pending or doc.delay.isActive()) and time.monotonic()<deadline:
                q.processEvents()
                time.sleep(.006)
            assert not doc.busy and not doc.pending,doc.status.text()
        try:
            doc.load_file(path)
            wait_document()
            assert doc.canvas.image is not None and doc.ink_pixels>0,doc.status.text()
            doc.to_wafer()
            wait_document()
            np.testing.assert_array_equal(layout.raster(doc.result_config),layout.raster(c))
        finally:
            doc.shutdown()
    a=calculate(c,'single',lambda *_:None,lambda:False)
    w.present(a)
    # Exercise the frozen diffraction worker and verify the weighted pupil power.
    import litho.ui.imaging.orders_ui as orders_ui
    w.orders()
    deadline=time.monotonic()+35
    while time.monotonic()<deadline:
        q.processEvents()
        if orders_ui._windows:
            od=next(iter(orders_ui._windows))
            if od.strict.result is not None:break
        time.sleep(.005)
    else:raise AssertionError('一维理想线栅未就绪')
    assert od.tabs.currentIndex()==1 and w.record is a
    assert od.reader.currentWidget() is od.strict and od.reader_buttons[0].isChecked()
    assert od.all_orders.job is None and od.all_orders.result is None
    for mode, panel in ((1, od.all_orders), (2, od.grid)):
        od.reader_buttons[mode].click()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            q.processEvents()
            if panel.result is not None and (mode == 1 or panel.projected is not None):
                break
            time.sleep(.005)
        else:
            raise AssertionError(od.all_orders.summary.text() if mode == 1 else od.grid.status.text())
        assert od.reader.currentIndex() == mode and w.record is a
    np.testing.assert_allclose(od.all_orders.result['after'].sum()/od.data.op.clear,
                               od.data.average.sum(),rtol=2e-12)
    np.testing.assert_allclose(od.grid.result['after'].sum()+od.grid.result['rest_after'],
                               od.all_orders.result['after'].sum(), rtol=2e-12)
    od.close()
    q.processEvents()
    w.view.direction.setCurrentIndex(2)
    assert w.view.stack is None
    w.view.compute.click()
    deadline=time.monotonic()+35
    while w.worker and time.monotonic()<deadline:
        q.processEvents()
        time.sleep(.005)
    assert not w.worker and w.view.stack is not None and w.record is a
    np.testing.assert_array_equal(a['stack'][1][len(a['stack'][0])//2],w.current_img)
    w.view.direction.setCurrentIndex(3)
    w.view.direction.setCurrentIndex(0)
    for kind in ['process','opt']:
        w.nav.setCurrentIndex(int(kind=='opt'))
        a=calculate(c,kind,lambda *_:None,lambda:False);w.present(a);q.processEvents()
        assert w.current_img.shape==(256,256) and np.isfinite(w.current_img).all()
    w.nav.setCurrentIndex(0)
    demo=dict(c,n=1024,focus_span=100000.,focus_steps=3,source='point',
              polarization='scalar',scan_on=False,dose_mode='range',dose_steps=2)
    w.settings.load(demo)
    w.run.click()
    deadline=time.monotonic()+35
    while w.worker and time.monotonic()<deadline:
        q.processEvents();time.sleep(.005)
    assert not w.worker and w.record['result']['focus'][-1]==100000.
    w.sliders[0].setSliderDown(True)
    w.pick(0,1);q.processEvents()
    assert w.refreshing and not w.export_btn.isEnabled()
    w.sliders[0].setSliderDown(False)
    deadline=time.monotonic()+20
    while w.refreshing and time.monotonic()<deadline:
        q.processEvents();time.sleep(.005)
    assert w.displayed==(0,1) and w.current_focus==-100000.
    assert w.dev['resist'].shape==(1024,1024) and w.export_btn.isEnabled()
    w.settings.load(c)
    w.nav.setCurrentIndex(2);q.processEvents()
    assert w.wafer and w.plan and w.plan._canvas is None and not w.scan_busy()
    extent = w.plan.inputs['extent']
    extent.setCurrentIndex(extent.findData('single'))
    w.plan.run_btn.click()
    deadline = time.monotonic() + 25
    while (w.plan.busy or w.plan.redraw.isActive()) and time.monotonic() < deadline:
        q.processEvents()
        time.sleep(.005)
    assert w.plan.result is not None and w.plan._canvas is not None, w.plan.summary.text()
    assert w.plan.canvas.figure.axes and w.plan.canvas.isVisible()
    w.scanTabs.setCurrentIndex(1);q.processEvents()
    assert w.wafer.planned is w.plan.result
    w.scanTabs.setCurrentIndex(0)
    w.plan.scheme.setCurrentIndex(4)
    w.plan.tabs.setCurrentIndex(5)
    w.plan.mirror_view.setCurrentIndex(2)
    assert w.plan.calculate(), w.plan.summary.text()
    q.processEvents()
    player=w.plan.mirror_player
    player.slider.setValue(50000)
    player.choose(6)
    assert player.scene.selected == 6 and player.play.isEnabled()
    assert not player.grab().isNull() and player.scene._targets
    import litho.cad.reticle as reticle
    import litho.scanning.scan as scan
    assert reticle.tile(c)['mag']==c['mag']
    import csv
    from litho.scanning import stage_sampling
    plan = scan.run(dict(c,scan12c={'extent':'custom','centers':[[0.,0.],[26.,0.]],
                                  'route':'alternate','command_hz':7919}))
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder)/'双台指令.csv'
        count = stage_sampling.write_commands(dest, plan)
        with dest.open(encoding='utf-8-sig',newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert count == len(rows) == stage_sampling.sample_count(plan)
        assert {row['类型'] for row in rows} == {'0','1','2','3'}
        assert all((row['类型'] == '3') == (row['phase'] == 'settle') for row in rows)
        assert all((row['类型'] == '0') == (row['phase'] == 'scan') for row in rows)
        for field in ('1', '2'):
            block = [row for row in rows if row['field_id']==field]
            remaining = sum(row['phase']=='scan' for row in block)
            for row in block:
                assert int(row['扫描标识计数器']) == (0 if row['phase']=='transfer' else remaining)
                remaining -= row['phase']=='scan'
            assert remaining == 0
        assert {row['phase'] for row in rows} == {'scan','transfer','settle'}
        assert float(rows[-1]['time_ms']) == (count-1)*1000/7919
    w.close()
if __name__=='__main__':
    smoke_mode='--smoke-test' in sys.argv
    try:
        q=app();win=Window()
        if smoke_mode:
            win.show();smoke(q,win)
        else:
            win.showMaximized()
            sys.exit(q.exec())
    except Exception:
        import tempfile
        log=Path(tempfile.gettempdir())/'Litho-error.log'
        log.write_text(traceback.format_exc(),'utf8')
        if not smoke_mode and W.QApplication.instance():W.QMessageBox.critical(None,'启动失败',str(log))
        raise
