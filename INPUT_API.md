# 扫描曝光 V1.3 · 实测数据导入

在「轨迹规划」中选择文件。`wafer_inputs.py` 的加载函数返回可直接写入 JSON 的字典。`scan_ui` 将返回值合并到规划参数中，`scan.py` 负责拟合和[轨迹规划](SCAN_API.md)。导入失败时抛出带中文说明的 `ValueError`。

## 加载函数与模板

- load_surface(path, *, mode="auto", xy_unit="mm", z_unit="nm") 返回 {"surface":"xyz","xyz":"三列无表头文本"} 或 {"surface":"matrix","matrix":"矩阵文本","bow":0.0}。mode 可指定 xyz、matrix 或 poly（i,j,c_nm 为归一化 X/150、Y/150 的幂次及系数，返回 surface="poly" 和 poly 文本）。无标题三列默认 xyz。矩阵首行 Y 正向，左列 X 负向。
- load_grid(path, *, xy_unit="mm", z_unit="nm") 返回 {"grid":[[x_mm,y_mm,dx_nm,dy_nm],...]}，面内实测减标称。grid_offsets(grid,x,y) 接受可广播的 mm 查询坐标，返回 (dx,dy) nm，三角形内线性插值，凸包外或退化时取最近邻。
- load_layout(path, *, xy_unit="mm") 返回 {"extent":"custom","centers":[[x_mm,y_mm],...]}，曝光场中心。
- load_slit(path) 返回 {"profile":"custom","samples":N,"weights":"逗号分隔文本"}，按 Y 从负至正排列相对强度。几何参数由 scan.py 管理。
- template_csv(kind) 返回含示例的字符串，kind 为 xyz/poly/matrix/grid/layout/slit。以 utf-8-sig 保存即可。

## 文件格式与单位

文件支持 CSV 和 MAT。表头或 MAT 变量名中显式单位优先于参数。输入支持 m、mm、um、μm、nm。MAT 可用同名列向量，或单个数值表。

MAT 普通文件通过 scipy.io 读取，v7.3 通过 h5py 读取根层数值数据集。支持 X、Y 坐标轴搭配 Z 或 DX、DY 矩阵（行对应 Y，列对应 X），按实际坐标展开。无坐标高度矩阵覆盖 ±150 mm，2～201 行列，限 ±500 nm。三列矩阵请指定 mode="matrix" 或首行 matrix_nm。拒绝非有限值。CSV 可用逗号、分号、制表符或空白分隔，# 开头的行忽略。

布局键为 centers。栅格查询仅供面内误差显示，未修改调焦或成像坐标。狭缝权重为 1～41 项，缝宽、弓高、扫描行程限制和权重归一化由 scan.py 处理。
