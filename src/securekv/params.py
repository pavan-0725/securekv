"""Run configuration and protocol constants (Phase T1).

Implements: the parameters of Proposal §4.2 (B, mu, tenant domain d) and §5
(key, token and nonce sizes of HMAC-SHA256 and AES-256-GCM).
Role: the single source of configuration. The trace generator builds a
RunConfig from YAML (RunConfig.from_dict); the protocol, client and evaluation
read it. Nothing here touches keys or data.
Public API: KEY_BYTES, TOKEN_BYTES, NONCE_BYTES, GCM_TAG_BYTES, GRANULARITIES,
LABEL_SCHEMES, DECODE_STORE_MODES, TimingConfig, RunConfig, kv_block_bytes.
Decisions applied: D1, D2, D3, D4, D5, D6, D7, D9, D13.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

# --- constants (decisions D13) ---

KEY_BYTES = 32  # K1 and K2: HMAC-SHA256 key and AES-256 key
TOKEN_BYTES = 32  # label token t_j = HMAC-SHA256 output, n = 256 bits (Lemma 2)
NONCE_BYTES = 12  # 96-bit GCM nonce, nu = 96 (Theorems 3, 4)
GCM_TAG_BYTES = 16  # appended by AES-GCM; logged size = |v| + 16 (D12)

GRANULARITIES = ("global", "org", "user")  # D7, Proposal §8.3
LABEL_SCHEMES = ("keyed", "unkeyed")  # SecureKV vs the Theorem 6 variant
DECODE_STORE_MODES = ("end", "incremental")  # D5


def _check_keys(cls: type, d: dict[str, Any]) -> None:
    """Reject keys that are not fields of `cls`, so config typos fail loudly."""
    unknown = set(d) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")


# --- timing model (decisions D9) ---


@dataclass(frozen=True)
class TimingConfig:
    """Simulated clock parameters; timing is part of the leakage (Proposal §6.1).

    Attributes:
        conv_arrival_rate: Poisson rate of new conversations, per second.
        think_time_mean: mean of the exponential gap between a reply and the
            user's next turn, in seconds.
        prefill_s_per_token: prefill latency per uncached prompt token.
        decode_s_per_token: decode latency per generated token.
        jitter: relative jitter; each latency is scaled by 1 + U(-jitter, jitter).
    """

    conv_arrival_rate: float = 0.05
    think_time_mean: float = 30.0
    prefill_s_per_token: float = 0.0002
    decode_s_per_token: float = 0.03
    jitter: float = 0.1

    def __post_init__(self) -> None:
        if self.conv_arrival_rate <= 0:
            raise ValueError(f"conv_arrival_rate must be > 0, got {self.conv_arrival_rate}")
        if self.think_time_mean < 0:
            raise ValueError(f"think_time_mean must be >= 0, got {self.think_time_mean}")
        if self.prefill_s_per_token < 0 or self.decode_s_per_token < 0:
            raise ValueError(
                "per-token latencies must be >= 0, got "
                f"prefill={self.prefill_s_per_token}, decode={self.decode_s_per_token}"
            )
        # jitter < 1 keeps every scaled latency strictly positive, so the
        # prefill and decode timestamp groups of a request never coincide
        if not 0 <= self.jitter < 1:
            raise ValueError(f"jitter must be in [0, 1), got {self.jitter}")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TimingConfig:
        """Build from a plain dict; unknown keys raise ValueError."""
        _check_keys(cls, d)
        return cls(**d)


# --- run configuration ---


@dataclass(frozen=True)
class RunConfig:
    """One experiment run: workload, protocol parameters and seed.

    Attributes:
        name: run name; output goes to logs/<name>/.
        model_id: the model identifier mu mixed into t_0 (D2, Proposal §5).
        tokenizer_name: tokenizer used to render conversations (D1).
        block_size: tokens per cache block B (D3).
        granularity: tenant domain granularity, one of GRANULARITIES (D7).
        label_scheme: "keyed" (SecureKV) or "unkeyed" (Theorem 6 variant).
        decode_store: when decode blocks are stored, one of DECODE_STORE_MODES (D5).
        value_size: dummy value bytes per block in simulation (D6).
        dataset: path to the normalised conversation JSONL.
        n_conversations: conversations sampled from the dataset.
        n_orgs: synthetic organisations users are spread over.
        seed: seed for sampling, arrivals and jitter.
        store_partial_blocks: must stay False; partial blocks leak |x| mod B (D4).
        timing: the simulated clock (D9).
    """

    name: str
    model_id: str
    tokenizer_name: str
    block_size: int
    granularity: str = "user"
    label_scheme: str = "keyed"
    decode_store: str = "end"
    value_size: int = 64
    dataset: str = ""
    n_conversations: int = 1000
    n_orgs: int = 20
    seed: int = 0
    store_partial_blocks: bool = False
    timing: TimingConfig = field(default_factory=TimingConfig)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be non-empty")
        if not self.model_id:
            raise ValueError("model_id (mu) must be non-empty")
        if self.block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {self.block_size}")
        if self.granularity not in GRANULARITIES:
            raise ValueError(
                f"granularity must be one of {GRANULARITIES}, got {self.granularity!r}"
            )
        if self.label_scheme not in LABEL_SCHEMES:
            raise ValueError(
                f"label_scheme must be one of {LABEL_SCHEMES}, got {self.label_scheme!r}"
            )
        if self.decode_store not in DECODE_STORE_MODES:
            raise ValueError(
                f"decode_store must be one of {DECODE_STORE_MODES}, got {self.decode_store!r}"
            )
        if self.value_size < 0:
            raise ValueError(f"value_size must be >= 0, got {self.value_size}")
        if self.n_conversations <= 0 or self.n_orgs <= 0:
            raise ValueError(
                f"n_conversations and n_orgs must be > 0, got "
                f"{self.n_conversations}, {self.n_orgs}"
            )
        # SECURITY: a stored partial block's size reveals |x| mod B (Proposal §6.1);
        # the protocol has no code path for it, so refuse the flag outright (D4)
        if self.store_partial_blocks:
            raise ValueError("store_partial_blocks=True is not supported (decisions D4)")
        if not isinstance(self.timing, TimingConfig):
            raise ValueError(f"timing must be a TimingConfig, got {type(self.timing).__name__}")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunConfig:
        """Build from a plain dict (e.g. parsed YAML); unknown keys raise ValueError.

        Args:
            d: field values; "timing", if present, is a dict for TimingConfig.

        Returns:
            The validated RunConfig.
        """
        _check_keys(cls, d)
        d = dict(d)
        if "timing" in d and isinstance(d["timing"], dict):
            d["timing"] = TimingConfig.from_dict(d["timing"])
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict form (nested timing included); inverse of from_dict."""
        return asdict(self)


# --- real value size (decisions D6) ---


def kv_block_bytes(
    *, num_layers: int, num_kv_heads: int, head_dim: int, dtype_bytes: int, block_size: int
) -> int:
    """Bytes of one real KV-cache block: K and V for every layer and KV head.

    Simulation stores small dummy values (D6); this reports what |v| would be.

    Args:
        num_layers: transformer layers.
        num_kv_heads: key/value heads per layer.
        head_dim: dimension per head.
        dtype_bytes: bytes per element (2 for fp16/bf16).
        block_size: tokens per block B.

    Returns:
        2 * num_layers * num_kv_heads * head_dim * dtype_bytes * block_size.

    Raises:
        ValueError: if any argument is <= 0.
    """
    args = dict(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype_bytes=dtype_bytes,
        block_size=block_size,
    )
    for k, v in args.items():
        if v <= 0:
            raise ValueError(f"{k} must be > 0, got {v}")
    # factor 2: one tensor for keys, one for values
    return 2 * num_layers * num_kv_heads * head_dim * dtype_bytes * block_size
