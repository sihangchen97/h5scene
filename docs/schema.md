# h5scene 文件 schema

> 以代码为准:`h5scene/h5base.py`(句柄 + 通用访问器)、`h5scene/h5cam.py`、
> `h5scene/upgrade.py`、`h5scene/codecs/sections.py`(section 布局表:
> dtype / 压缩 / shuffle / fillvalue)。改格式时同步更新本文档、`README.md`、
> `h5scene/__init__.py` 的 docstring。

## H5Base(`h5base.py`)

纯文件句柄,无形状、无已知键。自带 `ATTR_KEYS` / `META_KEYS` 均为空,
`attr()`/`set_attr()`/`meta()`/`set_meta()` 都要求名字在子类注册表里。

文件级约定(create 时):
- 根 attrs 空(轴属性由子类 pin);
- `/meta` 组(create 时自动建,可空);
- 通用写入器 `write_section(name, data, **kw)`(先删后建,替换语义)。

`set_meta` 两种等价形态:单键 `set_meta(name, value)`(None = 删除)与多键
`set_meta(dataset=…, …)`(None = 不动)。值先校验、后删旧值。

### 访问器约定(注册表即 API;H5Cam / H5Geo 同一套代码路径)

子类只 pin `FILE_TYPE` 并声明 `ATTR_KEYS` / `META_KEYS`,以下全部由 base 自动
提供(测试:`tests/test_base_derived.py`):

- `open(path, mode)` 类方法;open 时的文件级检查 = `file_type` 标签一致 +
  必需 attrs 在场(默认 = 除 file_type 外的全部 `ATTR_KEYS`;子类可用
  `REQUIRED_ATTRS` 放宽 —— H5Geo 的 `prim_size` 无拓扑时本就不写);
  更深的 section/几何校验留在各自 `__init__`。
- `is_metric` property(读 `attrs.is_metric`)。
- 快捷属性:`ATTR_KEYS` 每个非 file_type 键 → `attr(name)`;`META_KEYS` 每个
  非数组键 → `meta(name)`。**子类或 base 已定义的同名成员优先**(例如 H5Geo 的 `n_points`
  保持 int 属性)。数组 meta 键(src_frame_idxs / src_frame_ids / timestamps / cam_ids)
  不注入,走显式 `meta(name)`。
- `peek(path)` 类方法(轻量 listing,不做完整 open 校验):
  `file_type` + 各必需 attrs(缺 → "not an <类> file (missing attrs: …)")
  + 非数组 `/meta` 键(缺 → None)+ 数组 meta 键为 `has_<键>` bool;
  可选 attr 在场才出现(H5Geo 无拓扑时无 `prim_size`);相机类经
  `_peek_extra` 追加 `sections`;文件缺失 → `FileNotFoundError`,
  `file_type` 不符 → `ValueError`。

## H5Cam(`h5cam.py`)— N 段录像存一个文件 (T, N, H, W)

T = 时间(行),N = 录像(列),短的补齐到最长。

```
<scene>.h5
  attrs: file_type "h5cam" | TNHW int64 (4,) | cam_hw int64 (N,2) 每段原生 (H,W) | is_metric bool      全部必有
  /img/{t}_{n}          图像字节 jpg q<=95、无损 png,或原文件字节(fmt="keep",任意质量的 jpg / 8 位 png),原生 (H,W);只有存在的帧才有
  /depth                uint16 (T,N,h,w) mm;0 与 65535 无效;gzip4+shuffle;chunk (1,1,h,w)              [可选]
  /mask                 bool   (T,N,H,W) 该像素的深度是否有效(不是"有没有帧")                          [可选]
  /K /T                 f32 (T,N,3,3) pinhole / (T,N,4,4) c2w;空格子 NaN                                [可选]
  /depth_conf           f16 (T,N,h,w) 0-1                                                               [可选]
  /meta/clip_ids        int64 (N,)  相同 id = 同步(第 t 行是同一时刻);不同 id = 不同步                必有
  /meta/frame_valid     bool (T,N)  有没有帧;False = 补齐                                              必有
  /meta/seqs            str (N,) 每段的名字                                                             [可选]
  /meta/{src_frame_idxs, cam_ids} int64 (T,N) 空 = -1 | timestamps f64 空 = NaN | src_frame_ids str 空 = ""  [可选]
  /meta/{dataset,scene,suffix,split} str,/meta/tags/* str                                               [可选]
  其他逐帧数据(T_raw、K_native …):(T,N,…),`set_extra` 写,`stack` 读;名字可以带组:`custom/x` = 数据集自己的、会用到的,`source/x` = 原始值,只作记录
```

- 形状:一段视频 (T,1);不同步的多段 (最长,N) + 各不相同的 clip_ids;同步多相机 (T,N) + 相同 clip_ids;照片 (1,N) + 各不相同的 clip_ids。
- 帧的顺序:`cam.frames` = 存在的 (t, n),先按录像、再按时间;所有 `set_*` 按这个顺序收 (F, …),`stack(name)` 按这个顺序还。
- 读:`rgb(t, n)` 等一律两个下标,返回该段原生 (H,W);读空格子抛 `EmptySlotError`。
- N > 1 必须给 clip_ids;同一 id 且有 timestamps 时逐行检查时间(默认上限 = 半个帧间隔)。
- `H5Cam.pack`:多个单段文件合成一个;`offsets` = 每段从第几行开始。`cam_ids` 原样复制(两个文件里相同的 id 合并后就是同一台相机);`src_frame_ids` 只有每段都有且互不重复时保留,否则警告。
- K:fx、fy > 0,K[2,2] = 1,K[0,1](skew)、K[1,0]、K[2,0]、K[2,1] 都是 0,否则拒绝。
- 带 EXIF 旋转标记的 jpg 按摆正后的像素重新编码(q95),存的尺寸 = 解码后的尺寸。
- 旧布局((T,H,W) 文件、H5CamRig)不再读取:抛 `DeprecatedLayoutError`,给出转换命令 `python -m h5scene.upgrade`(不重编码,逐帧比对,旧文件不动)。

## H5Video(`h5video.py`)— 图像是视频的 H5Cam

继承 `H5Cam`:网格 (T, N, H, W)、K / T / depth / mask / meta / clip_ids 和读法都一样,只有图像的存法不同(没有 `/img`)。

| 位置 | 内容 |
|---|---|
| attrs `file_type` | "h5video" |
| attrs `fps` | f64,整个文件只有一个帧率;帧率不同的视频分开存 |
| `/video/{n}` | uint8,第 n 段的视频文件原样存(不重编码);必须是连续的一块(无 chunk、无压缩),解码器按偏移直接在 .h5 里读 |
| `/video/{n}` attrs | `frames` 数出来的帧数(不信文件头)、`gop` 平均多少帧一个关键帧 |
| `/meta/offsets` | int64 (N,),第 n 段的第 0 帧在第几行;第 t 行 = 视频第 `t - offsets[n]` 帧;最小值为 0;创建后不能改 |

- `timestamps` 没有存时按 行号 / fps 给出(空格子 NaN)。`frame_valid` 必须等于 offsets + frames,打开时检查。
- 创建时每个视频完整读一遍:帧率不恒定,或跳转到第 i 帧与顺序数到第 i 帧结果不同,拒绝(信息里有 ffmpeg 命令)。
- `rgb(t, n)` 按时间顺序读快,跳着读慢(要从关键帧开始解);`iter_rgb(n)` 顺序,`rgbs(ts, n)` 一批(H5Cam 也有这两个)。
- `img_bytes`、`set_rgb*`、`allocate("img")`、`pack` 不可用(TypeError,说明用什么代替)。

## UV 规则（所有文件里的所有 uv）

u 从左到右，v 从下到上，都在 0–1；放进数组：列 = u·W，行 = (1 − v)·H，所以第 0 行 = v 1。
来源的约定不同，或 uv 本身是错的，在导入时改对，读的时候不再改；来源的原值另存一个属性（`root_uv_source`）。核对方法：按 uv 在网格上找到的点必须就是毛根。

## H5Geo 新增

| 位置 | 内容 |
|---|---|
| `/motion/P` + attrs `fps` | (T,M,3) f32，每帧一个 chunk；拓扑不变，`/points/P` 仍是静止姿势，可选 |
| `/detail/textures/<name>` | 颜色贴图，PNG 字节（无损 8 位 RGB），对应 `/vertices/uv`，第 0 行 = v 1，可选 |
| `/meta/license` | str，可选 |

不存、读时计算：`topology_id()`（三角形的指纹）、`uv_id()`（三角形 + UV 的指纹）。

## H5Hair（一套毛发，点）

| 位置 | 内容 |
|---|---|
| attrs | `n_strands` S、`n_points` M（创建时固定）、`strand_size` K（每根点数相同）或 0（混合）、`is_metric`、`up` "y"/"z"、`fps`（有运动才有）、`mesh`（相对路径）+ `mesh_id`（它的 topology_id） |
| `/points/P` | (M,3) f32 必须，一根接一根，根在前；`width` (M,) f32 直径；`Cd` (M,3) u8；其他名字随意，行数 = M |
| `/strands/count` | (S,) i32，仅当 `strand_size` = 0；1 个点 = 这个根没有长毛 |
| `/strands/*` | `root_uv` (S,2) f32、`root_prim` (S,) i32 + `root_bary` (S,3) f32、`layer` / `guide_id` (S,) i32；其他名字随意，行数 = S |
| `/motion/P` | (T,M,3) f32，每帧一个 chunk，可选；密集毛发只存引导毛 |
| `/meta/*` | dataset、scene、suffix、split、license、tags |

点数按原样存，不重采样；`count` 创建后不能改；属性名不能含 `/`；读的时候 `strands(K)` 按弧长重采样，`levels.refine` 在存的点之间加点（K -> 2K-1，原来的点逐位不动），`level(K)` 给 2^n+1 点的样条（来回升降不变）和每根的最大偏差，都不写回文件。网格只链接，不复制；`mesh()` 指纹不符或帧数不同就拒绝。

## H5HairTex（同一套毛发，贴在皮肤 UV 上的 2D / 3D 贴图）

| 位置 | 内容 |
|---|---|
| attrs | `is_metric`、`up`、`fps`（有 T 轴才有）、`mesh` + `mesh_id`（它的 uv_id） |
| `/maps/<name>` | 任意数值类型，按原样存；attrs `axes`、`frame`（"tangent" / "world" / 空）、`note`、`h_edges` |

`axes`：`HWC` 每格一个值；`HWKC` K = 沿发丝的点，根在前；`HWLC` L = 离皮肤的高度层，`h_edges` (L+1,) 米；前面可加 `T`，同一个文件里带 T 的贴图帧数必须相同。第 0 行 = v 1，和图片一致。
