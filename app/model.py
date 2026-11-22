"""内置的纯 NumPy 小型语言模型。

设计目标：
- 权重固定且确定性初始化（与请求随机种子无关），每个请求的随机抽样
  使用各自独立的 ``np.random.Generator``，因此组批不影响抽样结果。
- ``batch_forward`` 对当前在批请求做**一次** CPU 批量前向，逐行计算
  与独跑逐请求前向的输入完全相同，GEMM 逐行结果不依赖同批其他行，
  从而保证独跑与混合组批的隐状态/逻辑回归逐位一致（由验证脚本实测）。
"""

from __future__ import annotations

import numpy as np

# 特殊词元
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SPECIAL_TOKENS = {PAD_ID: "<pad>", BOS_ID: "<bos>", EOS_ID: "<eos>"}

VOCAB_SIZE = 128
EMBED_DIM = 32
HIDDEN_DIM = 32
WORD_SLOTS = VOCAB_SIZE - 3  # id 3..127 为词槽

MODEL_SEED = 20261122  # 固定模型权重种子，与请求种子隔离


def _fnv1a(text: str) -> int:
    """稳定的 32 位 FNV-1a 哈希，不受 Python 哈希随机化影响。"""
    h = 0x811C9DC5
    for byte in text.encode("utf-8"):
        h ^= byte
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def tokenize_text(prompt: str) -> list[str]:
    """按非字母数字切词并小写化。"""
    token, words = [], []
    for ch in prompt.lower():
        if ch.isalnum():
            token.append(ch)
        elif token:
            words.append("".join(token))
            token = []
    if token:
        words.append("".join(token))
    return words


def encode_prompt(prompt: str) -> list[int]:
    """把提示词编码为词元 id 序列（未知词哈希进固定词槽）。"""
    return [3 + (_fnv1a(w) % WORD_SLOTS) for w in tokenize_text(prompt)]


class TinyRNN:
    """单隐藏层 tanh RNN，词表上 softmax 输出下一令牌分布。"""

    def __init__(self, seed: int = MODEL_SEED) -> None:
        rng = np.random.default_rng(seed)
        scale = 0.1
        self.embed = (rng.standard_normal((VOCAB_SIZE, EMBED_DIM)) * scale).astype(np.float32)
        self.w_xh = (rng.standard_normal((EMBED_DIM, HIDDEN_DIM)) * scale).astype(np.float32)
        self.w_hh = (rng.standard_normal((HIDDEN_DIM, HIDDEN_DIM)) * scale).astype(np.float32)
        self.b_h = (rng.standard_normal(HIDDEN_DIM) * scale).astype(np.float32)
        self.w_hy = (rng.standard_normal((HIDDEN_DIM, VOCAB_SIZE)) * scale).astype(np.float32)
        self.b_y = (rng.standard_normal(VOCAB_SIZE) * scale).astype(np.float32)
        # 词槽 -> 首个落入该槽的原始词，仅用于可读解码
        self.slot_words: dict[int, str] = {}

    def register_prompt(self, prompt: str) -> None:
        for word in tokenize_text(prompt):
            slot = 3 + (_fnv1a(word) % WORD_SLOTS)
            self.slot_words.setdefault(slot, word)

    def decode(self, token_id: int) -> str:
        if token_id in SPECIAL_TOKENS:
            return SPECIAL_TOKENS[token_id]
        return self.slot_words.get(token_id, f"word#{token_id - 3}")

    def initial_state(self) -> np.ndarray:
        return np.zeros(HIDDEN_DIM, dtype=np.float32)

    def prefill(self, prompt_ids: list[int]) -> tuple[np.ndarray, int]:
        """提示词预填，返回 (隐状态, 下一轮输入词元)。"""
        h = self.initial_state()
        last = BOS_ID
        for token_id in [BOS_ID, *prompt_ids]:
            h = self._step_single(token_id, h)
            last = token_id
        return h, last

    def extend_context(
        self,
        hidden: np.ndarray,
        last_token: int,
        material_ids: list[int],
    ) -> tuple[np.ndarray, int]:
        """把检索资料续写到当前上下文之后，仅更新模型上下文。

        语义与 :meth:`prefill` 的约定严格一致：先把本段最后一个词元
        （等待点的生成词元）作为起始步再喂入，随后依次喂入资料词元。
        全程确定性前向，不消费 RNG、不产生生成词元，因此独跑与混合
        组批只要隐状态与输入序列相同，结果就逐位一致。

        参数:
            hidden: 等待点的隐状态 (HIDDEN_DIM,)。
            last_token: 本段最后一个（已生成）词元 id。
            material_ids: 资料编码出的词元 id 序列（非空）。
        返回:
            (新隐状态, 下一轮输入词元 = 资料最后一个词元)。
        """
        h = hidden
        h = self._step_single(last_token, h)
        last = last_token
        for token_id in material_ids:
            h = self._step_single(token_id, h)
            last = token_id
        return h, last

    def _step_single(self, token_id: int, h: np.ndarray) -> np.ndarray:
        x = self.embed[token_id]
        return np.tanh(x @ self.w_xh + h @ self.w_hh + self.b_h)

    def batch_forward(
        self, token_ids: np.ndarray, hidden: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """一轮一次的批量前向。

        参数:
            token_ids: shape (B,) 的 int 数组，为各请求当前输入词元。
            hidden: shape (B, HIDDEN_DIM)，各请求上一轮隐状态。
        返回:
            (新隐状态, logits)，形状分别为 (B, HIDDEN_DIM)、(B, VOCAB_SIZE)。
        """
        x = self.embed[token_ids]  # (B, E) 一次性批量取嵌入
        h_new = np.tanh(x @ self.w_xh + hidden @ self.w_hh + self.b_h)
        logits = h_new @ self.w_hy + self.b_y
        return h_new, logits

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=-1, keepdims=True)
