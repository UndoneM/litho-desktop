"""Shared settings schema; descriptions carry engineering units."""
import litho.imaging.source as source
from copy import deepcopy
from litho.core import precision

MAX_SIZE_NM = 32768
GRID_SIZES = (128, 256, 512, 1024, 2048, 4096)

groups=[
('版图与采样',[
('pattern','曝光图案','HV',{'HV':'H + V 线组','H':'H 线条','V':'V 线条','dot':'圆点阵列','custom':'自定义版图'}),
('size','版图边长 / nm',256.,32,MAX_SIZE_NM),('n','计算网格',256,{i:f'{i} × {i}' for i in GRID_SIZES}),
('cd','目标线宽（CD）/ nm',20.,.1,MAX_SIZE_NM),('gap','净间距（Space）/ nm',24.,0,MAX_SIZE_NM),('length','线长 / nm',110.,1,MAX_SIZE_NM),('count','每组数量',3,1,256)]),
('焦面与剂量',[
('focus','中心离焦（Defocus）/ nm',0.,-1_000_000,1_000_000),('focus_span','离焦扫描半宽 / nm',80.,0,100_000),('focus_steps','焦面采样数',9,1,301),
('dose','剂量（Dose）/ mJ·cm⁻²',40.,.001,5000),('dose_mode','剂量搜索','auto',{'auto':'自动搜索','fixed':'固定剂量','range':'指定范围'}),
('dose_min','剂量下限',25.,.001,5000),('dose_max','剂量上限',55.,.001,5000),('dose_steps','剂量采样数',13,2,301),
('target','优化目标','both',{'both':'H + V 线条','H':'H 线条优先','V':'V 线条优先'}),('tolerance','CD 相对公差',.10,.001,1),('epe_limit','EPE 限值 / nm',4.,0,5000)]),
('物镜与照明',[
('wavelength','波长 / nm',13.5,.1,1000),('na','数值孔径（NA）',.33,.001,.999),('mag','缩小倍率',4.,1,20),
('polarization','偏振','unpolarized',{'unpolarized':'非偏振 · 矢量','scalar':'标量','x':'线偏振 X','y':'线偏振 Y'}),
('source','照明模式','ring',source.MODES),('source_count','目标光源点数',49,1,4096),('outer','外半径 σ',.8,.001,1),('inner','内半径 σ',.45,0,1),
('pole','极心半径 σ',.65,0,1),('radius','单极半径 σ',.18,0,1)]),
('波像差与扫描积分',[
('aberration_on','启用波像差',True),('scan_on','沿狭缝积分',True),('slit_width','像方缝宽 / mm',2.5,.2,8),('scan_count','积分点数',5,1,257),
('profile','光强分布','gauss',{'gauss':'高斯','flat':'均匀','trap':'梯形','custom':'自定义'}),
('drift_x','横向漂移半幅 / nm',0.,-500,500),('drift_y','纵向漂移半幅 / nm',0.,-500,500),('scan_tilt','焦移半幅 / nm',0.,-1000,1000),
('jitter_on','叠加高斯振动',True),('jitter','抖动均方根（RMS）/ nm',.6,0,200)]),
('掩模与瞳面传输',[
('mask3d_on','掩模三维阴影',True),('mask_height','吸收层厚度 / nm',60.,0,1000),('angle','入射角 / °',6.,-80,80),('mask_axis','阴影方向','x',{'x':'X','y':'Y'}),
('apo_on','切趾',True),('apo_edge','瞳边缘振幅',.95,0,1),('pupil_on','使用实测瞳振幅',True),('flare_on','杂散光（Flare）',True),('flare','杂散比例',.03,0,1),('flare_sigma','散射宽度 / nm',60.,0,1e5),('oob_on','带外光（OOB）',True),('oob','背景相对强度',.01,0,10)]),
('光刻胶与随机响应',[
('resist_on','扩散与软响应',True),('blur','扩散长度 / nm',2.,0,100),('threshold','阈值 / mJ·cm⁻²',12.,.001,5000),('contrast','光刻胶对比度',8.,.01,500),
('stochastic_on','单次光子抽样',False),('absorption','吸收率',.5,.001,1),('seed','随机种子',42,0,2147483647)]),
('光源与掩模联合优化（SMO）',[
('smo_on','优化光源权重',True),
('smo_mode','照明搜索','grid',{'grid':'自由 · 全瞳方格','annulus':'自由 · 参考环带','locked':'已亮方向调权','legacy':'原模式扩展'}),
('smo_seed','起始权重','uniform',{'uniform':'均匀 · 独立起步','preset':'映射现有照明'}),
('smo_steps','光源内迭代',60,1,300),
('opc_on','光学邻近效应校正（OPC）',True),('sraf_on','亚分辨率辅助图形（SRAF）',True),
('opc_method','掩模优化方法','classic',{'classic':'分段 OPC','ilt':'逆向光刻 ILT','curve':'曲线 OPC'}),
('ilt_steps','伴随迭代上限',6,1,100),('ilt_step','初始更新步长',.15,.001,1.),
('curve_radius','曲线平滑半径 / nm',4.,.1,200.),
('mask_rule','掩模规则','regular',{'regular':'规则锤头','strict':'严格矩形','free':'自由探索'}),
('mask_min_width','掩模最小线宽 / nm',40.0,0.1,10000),
('mask_min_gap','掩模最小净间距 / nm',32.0,0.1,10000),
('mask_min_bar','掩模辅助条最小宽 / nm',20.0,0.1,10000),

('rounds','优化轮数',3,1,100),('opt_df','验证离焦半幅 / nm',0.,0,2000),('opt_de','验证剂量相对半幅',0.,0,.99)])
]
def defaults():
    d={row[0]:row[2] for name,rows in groups for row in rows}
    return dict(d,**precision.defaults(),smo_expand=True,coeff=[0.]*64,field_coeff=[],weights=[],layout=[],source_points=[])
def snapshot(c):
    """Detach editable inputs, copying dense numeric rows in native code."""
    memo = {}
    if type(c) is dict:
        for name in ("pupil_map", "field_coeff", "source_points"):
            rows = c.get(name)
            if type(rows) is list:
                for row in rows:
                    if type(row) is list and set(map(type,row)) <= {float, int}:
                        memo[id(row)] = row.copy()
    return deepcopy(c, memo)


def validate(c):
    import math
    if not isinstance(c,dict):raise ValueError('配置应为 JSON 对象')
    out={**defaults(),**precision.legacy_rcwa_defaults(c),**snapshot(c)}
    # 已有工程显式保存过成像 ETC 设置时，不自动改变其评分权重。
    if "image_msd_weight" not in c and "image_focus_weight" in c:
        out["image_msd_weight"]=0.
    if "smo_mode" not in c and "smo_expand" in c:
        out["smo_mode"]="legacy" if c["smo_expand"] else "locked"
        if "epe_limit" not in c:out["epe_limit"]=0.
    out["smo_expand"]=out["smo_mode"]!="locked"
    for _,rows in groups:
        for k,title,v,*p in rows:
            a=out[k]
            if isinstance(v,bool):
                ok=isinstance(a,bool)
            elif isinstance(p[0],dict):
                ok=a in p[0]
            else:
                ok=type(a) in (int,float) and math.isfinite(a) and p[0]<=a<=p[1] and (type(v)!=int or int(a)==a)
                if ok:out[k]=type(v)(a)
            if not ok:raise ValueError(f'{title} 的值不受支持，请检查配置')
    if type(out.get('slit_map_on', False)) is not bool:
        raise ValueError('逐点光强开关须为布尔值。')
    col=out.get('slit_column',7)
    if type(col) is not int or not 1 <= col <= 13:
        raise ValueError('曝光列号须为 1 至 13 的整数。')
    rows=out.get('slit_map')
    if out.get('slit_map_on') or rows is not None and not (isinstance(rows,list) and not rows):
        from litho.imaging.slit_profile import validate_map
        out['slit_map']=validate_map(rows,out['scan_count']).tolist()
    precision.validate(out)
    return out

