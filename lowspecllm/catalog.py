"""GGUF metadata from the official Qwen repositories on Hugging Face and ModelScope.

Both LFS catalogs must agree on size and SHA-256 before adding a revision here.
All entries use a single Q4_K_M file. Never accept a source URL from the UI.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Asset:
    name: str
    size: int
    sha: str
    url: str
    mirrors: tuple[str, ...] = ()


def _qwen(repo, revision, ms_revision, filename, size, sha, ram, benefit, tradeoff):
    source = f"https://huggingface.co/Qwen/{repo}"
    asset = Asset(
        filename, size, sha, f"{source}/resolve/{revision}/{filename}",
        (f"https://modelscope.cn/models/Qwen/{repo}/resolve/{ms_revision}/{filename}",),
    )
    return asset, dict(name=repo.removesuffix("-GGUF").replace("-", " "), size=size,
                       ram_gib=ram, benefit=benefit, tradeoff=tradeoff,
                       license="Apache-2.0", source=source, quant="Q4_K_M")


_MODELS = {
    "qwen05": _qwen(
        "Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29953eb74d5343926648285ec7e67",
        "2e50b77b0eee3083842019e257b74854323d880a", "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        491400032, "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db", 4,
        "下载最少，适合首次试用、简单问答和短句改写。",
        "复杂问题容易答错，长文和代码任务建议选更大的模型。"),
    "qwen15": _qwen(
        "Qwen2.5-1.5B-Instruct-GGUF", "91cad51170dc346986eccefdc2dd33a9da36ead9",
        "e8b19c78f775ccbcf6df15ceace6bb5276f09765", "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        1117320736, "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e", 6,
        "占用较小，适合日常翻译、润色和短文摘要。",
        "处理多步推理和复杂表格时需要仔细核对。"),
    "qwen4": _qwen(
        "Qwen3-4B-GGUF", "bc640142c66e1fdd12af0bd68f40445458f3869b",
        "8cca206c792af04f8d452368bd30b43ec18007f1", "Qwen3-4B-Q4_K_M.gguf",
        2497280256, "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5", 8,
        "兼顾内存占用和回答质量，适合办公写作、资料整理和短代码。",
        "在较老的处理器上生成长回复需要更多时间。"),
    "qwen8": _qwen(
        "Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974",
        "c38f9307f3d23c914614557de83d66c0104f942c", "Qwen3-8B-Q4_K_M.gguf",
        5027783488, "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785", 12,
        "适合多轮问答、文档分析和编程辅助，能处理较复杂的指令。",
        "下载约 5 GB，纯 CPU 运行时等待更久。"),
    "qwen14": _qwen(
        "Qwen3-14B-GGUF", "530227a7d994db8eca5ab5ced2fb692b614357fd",
        "4195fe4e5e948e7d4c63e2eaa672a3a8338b4b8b", "Qwen3-14B-Q4_K_M.gguf",
        9001752960, "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0", 16,
        "优先考虑回答质量，适合多条件分析、长文改写与代码审阅。",
        "下载约 9 GB，内存占用最高，显存不足时生成可能较慢。"),
}
MODELS = {key: spec[0] for key, spec in _MODELS.items()}
CATALOG = {key: spec[1] for key, spec in _MODELS.items()}
