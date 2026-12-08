"""
确定性补丁：让 M1（YOLOX 检测）和 M2（RTMPose 2D）跨进程可复现。

根因：rtmlib 用 `ort.InferenceSession(model, providers=[...])` 创建会话时，
默认情况下 onnxruntime CUDA EP 把 cuDNN 卷积算法交给基准搜索（`EXHAUSTIVE`），
选中的算法受 GPU 当时状态影响，导致跨进程浮点归约顺序变化。

修法：在 `CUDAExecutionProvider` 选项中显式设置 `cudnn_conv_algo_search = HEURISTIC`，
保证同一输入跨进程必得同一卷积算法与逐位一致的 2D 框和关键点输出，同时保留其余默认性能选项。

用法（在 M1/M2 建模型之前调用）：
    from airtime import det_deterministic as DET
    DET.patch_rtmlib()
"""
import functools

# 唯一需要的一项：不跑 cuDNN 基准搜索
CUDA_OPTS = {"cudnn_conv_algo_search": "HEURISTIC"}


def patch_rtmlib(verbose=True):
    """把 onnxruntime.InferenceSession 换成 CUDA EP 确定性版本。

    rtmlib 的 BaseTool 里是 `import onnxruntime as ort` +
    `ort.InferenceSession(...)`，所以替换 sys.modules 里那个模块的属性即可。
    """
    import onnxruntime as ort

    _orig = ort.InferenceSession

    @functools.wraps(_orig)
    def deterministic_session(*args, **kwargs):
        providers = kwargs.get("providers")
        if providers:
            fixed = []
            for p in providers:
                name = p[0] if isinstance(p, tuple) else p
                if name == "CUDAExecutionProvider":
                    opts = dict(CUDA_OPTS)
                    if isinstance(p, tuple) and len(p) > 1 and p[1]:
                        opts.update(p[1])       # 保留调用方显式给的其它选项
                    fixed.append(("CUDAExecutionProvider", opts))
                else:
                    fixed.append(p)
            kwargs["providers"] = fixed
        return _orig(*args, **kwargs)

    ort.InferenceSession = deterministic_session
    if verbose:
        print("  ✓ 已开启 onnxruntime 确定性会话"
              "（cudnn_conv_algo_search=HEURISTIC）")
    return deterministic_session
