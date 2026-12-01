"""FC slot duplex schemas.

This module defines API contracts for the new FC slot duplex protocol.
It intentionally contains no tokenizer, protocol state machine, or model
execution logic.
"""

from enum import Enum
from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.fc_duplex.system_input import (
    FcAudioPathInput,
    FcSystemContentInput,
)


FcNonSpokenCloseReason = Literal["eos", "no_action", "budget_reached", "hold", "abort"]
FcGenerationTrack = Literal["spoken", "non_spoken"]


class FcGenerationTextPendingOutput(BaseModel):
    """一个 ordinary generation step 尚未产生安全 Unicode。"""

    kind: Literal["text_pending"] = "text_pending"


class FcGenerationTextDeltaOutput(BaseModel):
    """一个 safe text delta 及其覆盖的 stream-local token step 数量。"""

    kind: Literal["text_delta"] = "text_delta"
    text: str = Field(..., min_length=1)
    source_step_count: int = Field(..., ge=1)


class FcGenerationProtocolOutput(BaseModel):
    """一个 protocol structural token 的稳定语义 key。"""

    kind: Literal["protocol"] = "protocol"
    semantic_key: str = Field(..., min_length=1)
    deferred_model_feed: bool = Field(
        False,
        description="Whether this protocol token enters model KV at next Unit prefill",
    )


FcGenerationStepOutput = Annotated[
    Union[
        FcGenerationTextPendingOutput,
        FcGenerationTextDeltaOutput,
        FcGenerationProtocolOutput,
    ],
    Field(discriminator="kind"),
]


class FcViewGenerationStep(BaseModel):
    """View 输出的逐 token generation step。

    ``token_id`` 只供内部测试、诊断与 runtime 组装 canonical 日志，公共 API
    step 不得包含该字段。
    """

    token_id: int
    stream_id: str
    track: FcGenerationTrack
    output: FcGenerationStepOutput


class FcGenerationWarning(BaseModel):
    """Non-fatal public warning produced at a lossy text stream boundary."""

    code: Literal[
        "incomplete_bpe_at_stream_end",
        "unclassified_non_spoken_token",
        "listen_before_spoken_turn_eos",
    ]
    stream_id: str
    track: FcGenerationTrack
    reason: str
    message: str


class FcGenerationStreamTerminationResult(BaseModel):
    """View result for an externally-triggered stream boundary."""

    generation_steps: List[FcViewGenerationStep] = Field(default_factory=list)
    warnings: List[FcGenerationWarning] = Field(default_factory=list)


class NonSpokenStepGenerationFlag(str, Enum):
    """Loop-control signal for one non-spoken generation step."""

    no_action = "no_action"
    non_spoken_slot_eos = "non_spoken_slot_eos"
    continue_non_spoken_generation = "continue_non_spoken_generation"


class FcDuplexConfig(BaseModel):
    """Configuration for FC slot duplex inference."""

    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature")
    tool_format: str = Field("minicpm4_xml", description="SDK tool serialization format")
    unit_sec: float = Field(1.0, gt=0.0, description="Seconds per duplex unit")
    sample_rate: int = Field(16000, gt=0, description="Input audio sample rate")
    max_slice_nums: int = Field(
        1,
        ge=1,
        le=9,
        description="Maximum number of HD image slices for the current FC Omni Unit",
    )
    max_spoken_tokens: int = Field(24, ge=1, description="Max spoken tokens per unit")
    non_spoken_budget_per_unit: Optional[int] = Field(
        None,
        ge=1,
        description="Explicit legacy offline budget override; checkpoint deployments should use per-state budgets",
    )
    extra_response_units: int = Field(4, ge=0, description="Extra silent units after input audio")
    decode_mode: str = Field("greedy", description="Decode mode: greedy or sampling")


class FcDuplexEvaluationConfig(BaseModel):
    """Semantic Realtime API v2 的评测专用配置。"""

    model_config = ConfigDict(extra="forbid")

    fixed_tool_call_ids: Optional[List[str]] = Field(
        None,
        description=(
            "评测时按顺序分配给 View 的内部 tool_call_id；普通 Session 不设置。"
        ),
    )

    @field_validator("fixed_tool_call_ids")
    @classmethod
    def validate_fixed_tool_call_ids(
        cls,
        value: Optional[List[str]],
    ) -> Optional[List[str]]:
        """校验固定工具调用 ID 列表非空、元素非空且互不重复。

        参数:
            value: Session 传入的固定工具调用 ID 列表；None 表示使用默认生成器。

        返回:
            已校验且保持原顺序的 ID 列表，或 None。

        异常:
            ValueError: 显式列表为空、包含空白 ID 或包含重复 ID。
        """

        if value is None:
            return None
        if not value:
            raise ValueError("fixed_tool_call_ids 显式提供时不能为空")
        invalid_ids = [
            tool_call_id
            for tool_call_id in value
            if not tool_call_id or tool_call_id != tool_call_id.strip()
        ]
        if invalid_ids:
            raise ValueError(
                "fixed_tool_call_ids 每一项必须是非空且无首尾空白的字符串"
            )
        if len(set(value)) != len(value):
            raise ValueError("fixed_tool_call_ids 不能包含重复 ID")
        return value


class FcDuplexInfrastructureConfig(BaseModel):
    """FC Duplex runtime 的独立基础设施安全上限。"""

    model_config = ConfigDict(extra="forbid")

    max_non_spoken_steps: int = Field(
        4096,
        ge=1,
        description=(
            "单 Unit 最多执行的 non-spoken decode step；达到时抛 RuntimeError，"
            "不得伪装为协议 budget_reached。"
        ),
    )


class FcToolResponse(BaseModel):
    """Tool response injected into an input event slot."""

    call_id: str = Field(..., description="Tool call id to which this response belongs")
    content: Any = Field(..., description="Raw tool response content")


class FcStandaloneEvent(BaseModel):
    """不关联任何 tool_call 的外部事件，注入 input_event 槽（SDK ``O5StandaloneEvent``）。

    渲染为 ``<standalone_event>content</standalone_event>``，正文按普通文本原样编码。
    训练数据里的典型用法是 subagent 的进度汇报：``delegate_task`` 发出后陆续推送若干条，
    最终结果仍走 tool response。SDK 只支持单段文本，所以 content 只收非空字符串。
    """

    model_config = ConfigDict(extra="forbid")

    content: str = Field(..., min_length=1, description="事件正文（单段文本）")
    event_id: Optional[str] = Field(
        None,
        min_length=1,
        description="客户端自定的事件 id；只用于回执 response.unit.started.standalone_events，不进模型",
    )


FcInputEvent = Union[FcToolResponse, FcStandaloneEvent]
"""一个 Unit 内由客户端提交的 input event；框架自动注入的 tool_started 不在其中。"""


class FcDuplexPrepareRequest(BaseModel):
    """FC Semantic Realtime API v3 的唯一 prepare 输入。"""

    model_config = ConfigDict(extra="forbid")

    system: FcSystemContentInput
    tts_prompt_audio: FcAudioPathInput | None = None
    generate_audio: bool = False
    input_mode: Literal["audio", "omni"] = Field(
        "audio",
        description=(
            "会话输入模式。audio:每个 Unit 只有音频,不得带视频帧;omni:每个 Unit 必须恰好带一帧"
            "user_video,按 SDK user_video slot 喂入并使用 canvas_v6 位置。会话中不可切换。"
        ),
    )

    @model_validator(mode="after")
    def validate_tts_prompt_audio(self) -> "FcDuplexPrepareRequest":
        """启用生成音频时强制显式提供 Token2Wav prompt。"""

        if self.generate_audio and self.tts_prompt_audio is None:
            raise ValueError(
                "generate_audio=True 时必须显式提供 tts_prompt_audio"
            )
        return self


class FcDuplexPrepareResult(BaseModel):
    """Result of preparing an FC duplex session."""

    prefill_ids: List[int] = Field(default_factory=list, description="System/tool prefill token ids")
    output_render: str = Field("", description="Rendered prefill token stream")
    resized: bool = Field(False, description="Whether the LLM embedding table was resized")
    old_vocab_size: Optional[int] = Field(None, description="Vocabulary size before resize")
    new_vocab_size: Optional[int] = Field(None, description="Vocabulary size after resize")
    required_vocab_size: Optional[int] = Field(None, description="Minimum vocabulary size required by FC special tokens")
    generate_audio: bool = Field(False, description="Whether TTS audio generation is enabled")
    has_system_audio: bool = Field(
        False,
        description="Whether ordered system content contains at least one audio segment",
    )
    tts_prompt_audio_path: Optional[str] = Field(
        None,
        description="Independent TTS prompt audio path used by Token2Wav",
    )


class FcDuplexPrefillRequest(BaseModel):
    """Prefill one FC duplex unit with user input and external events."""

    audio_path: Optional[str] = Field(None, description="Audio file path")
    audio_data: Optional[str] = Field(
        None,
        description="Base64 WAV audio; legacy float32 PCM is also accepted",
    )
    frame_list: Optional[List[Any]] = Field(None, description="Optional video/image frames")
    tool_responses: Optional[List[FcToolResponse]] = Field(
        None,
        description="旧字段：只含工具结果。新调用方用 input_events",
    )
    input_events: Optional[List[FcInputEvent]] = Field(
        None,
        description=(
            "本 Unit 客户端提交的事件，按到达顺序（即 SDK 的用户时间顺序）排列；"
            "工具结果与 standalone 事件可交错"
        ),
    )
    sample_rate: int = Field(16000, gt=0, description="Input audio sample rate")
    max_slice_nums: int = Field(
        1,
        ge=1,
        le=9,
        description="Maximum number of HD image slices for the current FC Omni Unit",
    )

    @model_validator(mode="after")
    def validate_single_event_field(self) -> "FcDuplexPrefillRequest":
        """两个字段同时给出时无法确定工具结果与 standalone 之间的先后，直接拒绝。"""

        if self.tool_responses and self.input_events:
            raise ValueError("tool_responses 与 input_events 只能二选一")
        return self

    def ordered_input_events(self) -> List[FcInputEvent]:
        """返回本 Unit 客户端事件的有序列表（兼容旧字段）。"""

        return list(self.input_events or self.tool_responses or [])


class FcDuplexPrefillResult(BaseModel):
    """Result of pre-filling one FC duplex unit."""

    unit_index: int = Field(..., description="Current unit index")
    n_audio_placeholders: int = Field(0, description="Number of user audio placeholder embeddings")
    has_input_event: bool = Field(False, description="Whether this prefill inserted input events")
    is_listen: Optional[bool] = Field(None, description="Current unit listen state if already known")
    is_speaking: bool = Field(False, description="Current unit speaking state if already known")
    inserted_token_ids: List[int] = Field(default_factory=list, description="Token ids inserted by this prefill, if tracked")
    tool_events: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Actual internal tool events attributed to this processed Unit",
    )
    cost_prefill_ms: Optional[float] = Field(
        None,
        description="Wall-clock of this unit's prefill (unit start + user audio slot incl. APM encode + input events + spoken slot start)",
    )
    cost_audio_ms: Optional[float] = Field(
        None, description="Wall-clock of the user audio segment: APM encode plus its single feed"
    )
    cost_apm_ms: Optional[float] = Field(
        None, description="Wall-clock of APM audio encoding alone, excluding the feed"
    )
    cost_video_ms: Optional[float] = Field(
        None, description="omni:本 Unit 视频帧的预处理 + 视觉编码 + feed 墙钟;audio 会话为 None"
    )
    n_video_tokens: int = Field(0, description="omni:本 Unit 视频帧的视觉 token 数;audio 会话为 0")


class FcSpokenGenerateRequest(BaseModel):
    """Generate the ai_spoken slot for the current unit."""

    max_tokens: int = Field(24, ge=1, description="Max spoken tokens for this unit")
    decode_mode: str = Field("greedy", description="Decode mode: greedy or sampling")
    tts_pad_protocol: Literal["legacy", "revised"] = Field(
        "legacy",
        description=(
            "<|tts_pad|> 格的协议版本，取决于该 ckpt 是用哪版 SDK 的数据训的。"
            "legacy = SDK 0.0.6a3 及以前（pad 独占 slot、自身即终止符；当前全部存量 ckpt）；"
            "revised = SDK 0.0.6a4 及以后（<|speak|> <|tts_pad|> <|spoken_slot_eos|>）。"
            "⚠️ legacy 是过渡档、会被弃用：数据用新版 SDK 重新 tokenize、模型重训之后就该切 revised。"
            "默认 legacy 是为了匹配当前实际部署的 ckpt —— 对存量 ckpt 用 revised 会让它在 pad 之后"
            "被迫预测一个训练里从不需要它预测的位置（旧协议下 pad 后面是 runtime 写的 "
            "</ai_spoken_slot>，loss=0）。由 session preset 按 ckpt 指定，与 prefix / unit_policy 同类。"
        ),
    )
    decoding_policy: Literal["raise_protocol_error", "constrained_decoding"] = Field(
        "raise_protocol_error",
        description=(
            "raise_protocol_error = 不干预解码，模型吐出违反 FC 流协议的序列就报 model_protocol_error"
            "（FDB 等测模型基本能力的评测用）；constrained_decoding = 按 o5_protocol_fsm 状态机只放行"
            "合法 token、唯一确定的 token 直接写入不采样，模型永远采不出会引起协议错误的序列"
            "（tau-voice 这类长任务与 Demo 部署用）。per-session / per-用途，不进 ckpt preset。"
        ),
    )


class FcNonSpokenGenerateRequest(BaseModel):
    """Generate or close the ai_non_spoken slot for the current unit."""

    max_tokens: int = Field(1, ge=0, description="Max non-spoken tokens to sample")
    decode_mode: str = Field("greedy", description="Decode mode: greedy or sampling")
    close_reason: Optional[FcNonSpokenCloseReason] = Field(None, description="Optional forced close reason")
    decoding_policy: Literal["raise_protocol_error", "constrained_decoding"] = Field(
        "raise_protocol_error",
        description=(
            "raise_protocol_error = 不干预解码，模型吐出违反 FC 流协议的序列就报 model_protocol_error"
            "（FDB 等测模型基本能力的评测用）；constrained_decoding = 按 o5_protocol_fsm 状态机只放行"
            "合法 token、唯一确定的 token 直接写入不采样，模型永远采不出会引起协议错误的序列"
            "（tau-voice 这类长任务与 Demo 部署用）。per-session / per-用途，不进 ckpt preset。"
        ),
    )


class FcDecodeOutputRequest(BaseModel):
    """Decode a token stream into structured FC duplex output."""

    output_ids: Optional[List[int]] = Field(None, description="Token ids to decode; defaults to current session output")
    tools: Optional[List[Dict[str, Any]]] = Field(None, description="Tool definitions used to deserialize tool calls")


class FcFinalizeUnitRequest(BaseModel):
    """Finalize the current FC duplex unit."""

    pass


class FcClosedSpan(BaseModel):
    """A think/tool_call span that closed during non-spoken generation."""

    type: Literal["think", "tool_call"] = Field(..., description="Closed span type")
    tool_call_id: Optional[str] = Field(None, description="Framework assigned tool call id")
    text: Optional[str] = Field(None, description="Decoded think text")
    wire: Optional[str] = Field(None, description="Raw tool call wire text")
    tool_call: Optional[Dict[str, Any]] = Field(None, description="Parsed tool call")
    error: Optional[str] = Field(None, description="Tool call parse or management error")


class FcDuplexStepResult(BaseModel):
    """Result of one FC duplex primitive call."""

    token_ids: List[int] = Field(default_factory=list, description="Generated or inserted token ids")
    terminated: bool = Field(False, description="Whether the current slot naturally or forcibly terminated")
    close_reason: Optional[str] = Field(None, description="Close reason if the slot was closed")
    closed_spans: List[FcClosedSpan] = Field(default_factory=list, description="Spans closed by this step")
    text: str = Field("", description="BPE-merged decode of token_ids")
    text_delta: str = Field("", description="Safe incremental Unicode produced by View")
    cost_llm_ms: Optional[float] = Field(
        None, description="Wall-clock of this primitive's LLM decode"
    )
    span_started: Optional[Literal["think", "tool_call"]] = Field(
        None,
        description="Semantic span created by this View step, including implicit post-budget continuation",
    )
    generation_steps: List[FcViewGenerationStep] = Field(
        default_factory=list,
        description="Per-token View steps used by resumable generation logging",
    )
    warnings: List[FcGenerationWarning] = Field(default_factory=list)
    audio_waveform: Optional[Any] = Field(None, description="Generated 24kHz audio waveform, if requested")
    audio_sample_rate: Optional[int] = Field(None, description="Sample rate of audio_waveform")
    n_tts_tokens: int = Field(0, description="Number of generated TTS audio tokens")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional implementation details")


class FcSpokenGenerateResult(BaseModel):
    """Typed result of generating the ai_spoken slot."""

    is_listen: bool = Field(False, description="Whether the model chose listen")
    is_speaking: bool = Field(False, description="Whether the model chose speak")
    spoken_token_ids: List[int] = Field(default_factory=list, description="Spoken slot token ids")
    spoken_text: str = Field("", description="Decoded spoken text (BPE merged)")
    spoken_text_delta: str = Field("", description="Safe incremental spoken Unicode produced by View")
    spoken_full_text: Optional[str] = Field(
        None,
        description="Complete spoken turn text emitted only at spoken_turn_eos",
    )
    generation_steps: List[FcViewGenerationStep] = Field(
        default_factory=list,
        description="Per-token View steps used by resumable generation logging",
    )
    warnings: List[FcGenerationWarning] = Field(default_factory=list)
    spoken_turn_eos: bool = Field(False, description="Whether this unit ended the spoken turn")
    audio_waveform: Optional[Any] = Field(None, description="Generated 24kHz waveform, if requested")
    audio_sample_rate: Optional[int] = Field(None, description="Sample rate of audio_waveform")
    n_audio_samples: int = Field(0, description="Number of samples in audio_waveform")
    n_tts_tokens: int = Field(0, description="Number of generated TTS audio tokens")
    cost_llm: float = Field(0.0, description="LLM generation cost in seconds")
    cost_tts_prep: float = Field(0.0, description="TTS condition preparation cost in seconds")
    cost_tts: float = Field(0.0, description="TTS token generation cost in seconds")
    cost_token2wav: float = Field(0.0, description="Token2Wav cost in seconds")


class FcNonSpokenGenerateResult(FcDuplexStepResult):
    """Typed result of generating the ai_non_spoken slot."""

    generation_flag: NonSpokenStepGenerationFlag = Field(
        NonSpokenStepGenerationFlag.continue_non_spoken_generation,
        description="Explicit caller loop-control signal for the non-spoken slot",
    )


class FcDuplexUnitInfo(BaseModel):
    """Summary for one FC duplex unit."""

    unit: int = Field(..., description="Unit index")
    n_audio: int = Field(0, description="Number of audio placeholder embeddings")
    has_event: bool = Field(False, description="Whether input_event_slot was present")
    is_listen: Optional[bool] = Field(None, description="Whether this unit chose listen")
    is_speaking: bool = Field(False, description="Whether this unit chose speak")
    spoken_ids: List[int] = Field(default_factory=list, description="Spoken slot token ids")
    non_spoken_ids: List[int] = Field(default_factory=list, description="Non-spoken slot token ids")
    non_spoken_terminator: Optional[str] = Field(None, description="Non-spoken close reason")
    closed_spans: List[FcClosedSpan] = Field(default_factory=list, description="Spans closed in this unit")
    audio_sample_rate: Optional[int] = Field(None, description="Sample rate of generated spoken audio")
    n_audio_samples: int = Field(0, description="Number of generated spoken audio samples")


class FcDecodedUnit(BaseModel):
    """Decoded view of one FC duplex unit."""

    unit_index: int = Field(..., description="Decoded unit index")
    is_listen: Optional[bool] = Field(None, description="Whether this decoded unit listened")
    spoken_text: str = Field("", description="Decoded spoken text in this unit")
    non_spoken_terminator: Optional[str] = Field(None, description="Decoded non-spoken terminator")
    raw_non_spoken: str = Field("", description="Rendered raw non-spoken content for this unit")


class FcDecodedToolCall(BaseModel):
    """Decoded tool call from the generated token stream."""

    tool_call_id: Optional[str] = Field(None, description="Framework assigned tool call id, if available")
    name: Optional[str] = Field(None, description="Tool/function name")
    arguments: Any = Field(None, description="Tool/function arguments")
    error: Optional[str] = Field(None, description="Tool call parse error")
    wire: Optional[str] = Field(None, description="Raw tool call wire text")


class FcDecodeOutputResult(BaseModel):
    """Structured decoded token-stream output."""

    units: List[FcDecodedUnit] = Field(default_factory=list, description="Decoded per-unit summaries")
    spoken_text: str = Field("", description="All decoded spoken text")
    think_text: str = Field("", description="All decoded think text")
    tool_calls: List[FcDecodedToolCall] = Field(default_factory=list, description="Decoded tool calls")
    output_ids: List[int] = Field(default_factory=list, description="Decoded token ids")
    output_render: str = Field("", description="Rendered token stream")


class FcDuplexOutput(BaseModel):
    """Structured FC duplex output."""

    success: bool = Field(..., description="Whether inference succeeded")
    error: Optional[str] = Field(None, description="Error message")
    output_ids: List[int] = Field(default_factory=list, description="Full FC output token ids")
    output_render: str = Field("", description="Human-readable token stream")
    spoken_text: str = Field("", description="Decoded spoken text")
    think_text: str = Field("", description="Decoded think text")
    tool_calls: List[FcDecodedToolCall] = Field(default_factory=list, description="Decoded tool calls")
    units_info: List[FcDuplexUnitInfo] = Field(default_factory=list, description="Per-unit summaries")
    audio_waveforms: List[Any] = Field(default_factory=list, description="Generated 24kHz audio waveforms per spoken unit")
    total_units: int = Field(0, description="Total units")
    total_duration_ms: float = Field(0.0, description="Wall-clock duration")


class FcDuplexOfflineInput(BaseModel):
    """Offline FC duplex input."""

    system: FcSystemContentInput = Field(
        description="API v3 同构的有序 system segments 与嵌套工具定义",
    )
    tts_prompt_audio: FcAudioPathInput | None = Field(
        None,
        description="独立 Token2Wav 提示音频；generate_audio=True 时必须提供",
    )
    user_audio_path: Optional[str] = Field(None, description="Input audio file path")
    audio_data: Optional[str] = Field(
        None,
        description="Base64 WAV audio; legacy float32 PCM is also accepted",
    )
    unit_audio_chunks: Optional[List[Any]] = Field(
        None,
        description="Optional pre-scheduled per-unit float32 audio chunks; used by train-data arrangement scheduling",
    )
    generate_audio: bool = Field(False, description="Whether to generate audio waveform from spoken text tokens")
    image_paths: Optional[List[str]] = Field(None, description="Optional image path per unit")
    tool_responses_by_unit: Dict[int, List[FcToolResponse]] = Field(
        default_factory=dict,
        description="Tool responses keyed by unit index",
    )
    tool_responses_by_call_id: Dict[str, Any] = Field(
        default_factory=dict,
        description="Tool responses keyed by tool call id; offline inference sends them in the next unit after a call closes",
    )
    non_spoken_budgets_while_listening: Optional[List[Optional[int]]] = Field(
        None,
        description="Optional per-unit non-spoken budgets for listening units; None entries mean no sample-level limit",
    )
    non_spoken_budgets_while_speaking: Optional[List[Optional[int]]] = Field(
        None,
        description="Optional per-unit non-spoken budgets for speaking units; None entries mean no sample-level limit",
    )
    tool_call_ids: Optional[List[str]] = Field(
        None,
        description="Optional deterministic tool call ids for offline consistency tests",
    )
    config: FcDuplexConfig = Field(default_factory=FcDuplexConfig, description="Offline config")

    @model_validator(mode="after")
    def validate_tts_prompt_audio(self) -> "FcDuplexOfflineInput":
        """Offline 路径与 Realtime v3 使用同一显式 TTS 输入规则。"""

        if self.generate_audio and self.tts_prompt_audio is None:
            raise ValueError(
                "generate_audio=True 时必须显式提供 tts_prompt_audio"
            )
        return self


class FcDuplexOfflineOutput(FcDuplexOutput):
    """Offline FC duplex output."""

    n_audio_units: int = Field(0, description="Number of units driven by input audio")


class FcDuplexAudioArtifact(BaseModel):
    """Audio files written during FC duplex evaluation."""

    sample_rate: int = Field(24000, description="Audio artifact sample rate")
    unit_audio_paths: List[str] = Field(default_factory=list, description="Per-unit generated audio wav paths")
    full_audio_path: Optional[str] = Field(None, description="Concatenated generated audio wav path")
    n_audio_units: int = Field(0, description="Number of generated audio units written to disk")


class FcTokenStreamDiff(BaseModel):
    """First differing region between two rendered token streams."""

    index: int = Field(..., description="First differing character index")
    gt_context: str = Field("", description="Ground-truth context around the first diff")
    pred_context: str = Field("", description="Prediction context around the first diff")


class FcDuplexComparisonResult(BaseModel):
    """GT vs prediction comparison for FC duplex train-data evaluation."""

    token_ids_exact: bool = Field(False, description="Whether GT and prediction token ids are exactly equal")
    rendered_token_stream_exact: bool = Field(False, description="Whether rendered token streams are exactly equal")
    spoken_text_exact: bool = Field(False, description="Whether decoded spoken text is exactly equal")
    think_text_exact: bool = Field(False, description="Whether decoded think text is exactly equal")
    tool_calls_semantic_exact: bool = Field(False, description="Whether decoded tool calls match ignoring ids")
    tool_call_ids_exact: bool = Field(False, description="Whether generated tool call ids match train data")
    first_rendered_token_stream_diff: Optional[FcTokenStreamDiff] = Field(None, description="First rendered token stream diff")


class FcDuplexTrainDataRequest(BaseModel):
    """Run offline inference and comparison from an FC duplex training sample."""

    train_data_path: Optional[str] = Field(None, description="Path to a training data JSON file")
    train_data: Optional[Any] = Field(None, description="Already loaded training data structure or SDK object")
    data_root: Optional[str] = Field(None, description="Directory that contains media files for this training sample")
    config: FcDuplexConfig = Field(default_factory=FcDuplexConfig, description="Offline inference config")
    non_spoken_budget_per_unit: Optional[int] = Field(None, description="Override non-spoken budget per unit")
    generate_audio: bool = Field(False, description="Whether to generate and optionally save TTS audio")
    tts_prompt_audio: FcAudioPathInput | None = Field(
        None,
        description="独立 Token2Wav 提示音频；不从 system/user audio 隐式推断",
    )
    output_artifact_dir: Optional[str] = Field(None, description="Directory to write source, streams, and audio artifacts")
    use_train_tool_call_ids: bool = Field(True, description="Use GT tool call ids for deterministic evaluation")
    inject_train_tool_responses: bool = Field(True, description="Inject GT tool responses after matching tool calls close")

    @model_validator(mode="after")
    def validate_tts_prompt_audio(self) -> "FcDuplexTrainDataRequest":
        """TrainingData offline 路径禁止隐式猜测 TTS prompt。"""

        if self.generate_audio and self.tts_prompt_audio is None:
            raise ValueError(
                "generate_audio=True 时必须显式提供 tts_prompt_audio"
            )
        return self


class FcDuplexTrainDataResult(BaseModel):
    """Typed output of train-data offline inference and comparison."""

    sample_id: str = Field("", description="Training sample id")
    success: bool = Field(..., description="Whether inference and comparison completed")
    error: Optional[str] = Field(None, description="Error message if failed")
    source_path: Optional[str] = Field(None, description="Source training JSON path")
    user_audio_path: Optional[str] = Field(None, description="User audio path used for inference")
    gt_output_ids: List[int] = Field(default_factory=list, description="Ground-truth token ids")
    pred_output_ids: List[int] = Field(default_factory=list, description="Predicted token ids")
    gt_output_render: str = Field("", description="Rendered ground-truth token stream")
    pred_output_render: str = Field("", description="Rendered predicted token stream")
    gt_spoken_text: str = Field("", description="Ground-truth spoken text")
    pred_spoken_text: str = Field("", description="Predicted spoken text")
    gt_think_text: str = Field("", description="Ground-truth think text")
    pred_think_text: str = Field("", description="Predicted think text")
    gt_tool_calls: List[FcDecodedToolCall] = Field(default_factory=list, description="Ground-truth decoded tool calls")
    pred_tool_calls: List[FcDecodedToolCall] = Field(default_factory=list, description="Predicted decoded tool calls")
    tool_call_ids: List[str] = Field(default_factory=list, description="GT tool call ids used by the fixed generator")
    tool_responses_by_call_id: Dict[str, Any] = Field(default_factory=dict, description="GT tool responses keyed by call id")
    units_info: List[FcDuplexUnitInfo] = Field(default_factory=list, description="Predicted per-unit info")
    comparison: Optional[FcDuplexComparisonResult] = Field(None, description="GT vs prediction comparison")
    audio_artifact: Optional[FcDuplexAudioArtifact] = Field(None, description="Generated TTS audio artifact")
    total_duration_ms: float = Field(0.0, description="Wall-clock duration in milliseconds")
