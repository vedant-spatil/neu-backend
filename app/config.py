from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/ folder, derived from this file so no machine-specific path is stored.
BACKEND_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "dev"
    cors_origins: str = "http://localhost:5173"

    database_url: str = "postgresql+psycopg://aml:aml@localhost:5432/aml"

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "change-me-neo4j"

    yente_url: str = "http://localhost:8000"

    # LLM provider for app/services/llm.py: "groq" or "bedrock". Model names (below) are IDs for that provider.
    llm_provider: str = "groq"
    groq_api_key: str = ""
    # How Groq returns JSON: "tool" (one forced tool call) or "schema" (response_format json_schema; strict when the
    # schema allows it). gpt-oss on Groq sometimes skips a forced tool call; compare no_tool_call per mode first.
    groq_json_mode: Literal["tool", "schema"] = "tool"
    bedrock_api_key: str = ""
    bedrock_region: str = "ap-south-1"
    llm_model_heavy: str = ""
    llm_model_light: str = ""
    # Estimated cost on each llm_call telemetry line: USD per 1M tokens, per model role. 0 leaves the cost at 0.
    llm_price_heavy_in: float = 0.0
    llm_price_heavy_out: float = 0.0
    llm_price_light_in: float = 0.0
    llm_price_light_out: float = 0.0
    # False skips reading llm_cache (answers are still written), so a baseline run pays for and counts every call.
    llm_cache_read: bool = True
    # Observability page: tokens in the last 24 hours against this budget (0 = no budget shown).
    llm_daily_token_budget: int = 0
    # Phase 2 cost cut: no SAR draft (no heavy call) when the case has no typology and no screening hit. The case still
    # goes to review; the investigator closes it or reruns it.
    sar_skip_when_empty: bool = True

    pii_encryption_key: str = ""

    jwt_secret_key: str = "dev-only-change-me-to-32-random-bytes"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    triage_threshold: float = 0.6
    # XGBoost triage (plan.md section 24). "rules" keeps the rule score; "xgb" reads triage_scores for
    # TRIAGE_MODEL_RUN and opens a case when that score reaches TRIAGE_SCORE_THRESHOLD.
    triage_model: str = "rules"
    triage_model_run: str = ""
    triage_score_threshold: float = 0.6
    # Most model alerts (per edge) grouped per account. The highest-scoring ones are kept.
    model_alerts_per_account: int = 20

    # Paths default to the current locations under BACKEND_ROOT. Override with env vars.
    # Planned move (plan.md section 22): data -> backend/data, checkpoints -> backend/artifacts/models.
    mgnn_dir: Path = BACKEND_ROOT / "external" / "Multi-GNN"
    mgnn_data_dir: Path = BACKEND_ROOT / "external" / "data"
    model_dir: Path = BACKEND_ROOT / "models"
    eval_dir: Path = BACKEND_ROOT / "docs" / "eval"
    raw_csv: Path = BACKEND_ROOT / "docs" / "HI-Small_Trans.csv"

    # Model run (app/pipeline). The old checkpoint: hidden 66, 2 layers.
    model_ckpt: Path = BACKEND_ROOT / "models" / "checkpoint_gin_small.tar"
    model_run_id: str = "model_h66"
    model_hidden: int = 66
    model_layers: int = 2
    model_neighbors: str = "10,10"
    model_chunk_size: int = 250_000
    model_batch_size: int = 4096
    alert_threshold: float = 0.40

    # CloudWatch Logs group the API writes to (awslogs driver). The admin observability page reads it; unset means
    # the page reports that observability is not configured. observability_region defaults to bedrock_region.
    observability_log_group: str | None = None
    observability_region: str | None = None

    # Where a case run executes (plan: AgentCore for case runs, phase 2). "local" runs the LangGraph workflow in this
    # process (development and fallback). "agentcore" invokes the AgentCore Runtime agent at agentcore_runtime_arn.
    case_runner: str = "local"
    agentcore_runtime_arn: str = ""
    agentcore_region: str | None = None  # defaults to bedrock_region
    # Set when the agent reaches yente through the public nginx route (basic auth). Empty for the internal URL.
    yente_basic_user: str = ""
    yente_basic_password: str = ""

    # MCP server (app/mcp/server.py, plan.md section 25 phase 1.1). The HTTP transport refuses to start without a key;
    # callers send it as "Authorization: Bearer <key>". stdio needs no key.
    mcp_api_key: str = ""

    # Phase 1 agents (plan.md section 25).
    # 1.3: at most FANOUT_MAX counterparties (most transactions first), each screened in its own parallel step;
    # FANOUT_CONCURRENCY caps how many graph steps run at once (yente is a small container).
    fanout_max: int = 10
    fanout_concurrency: int = 4
    # 1.4: tool calls per "Ask the case" question.
    ask_max_tool_calls: int = 4
    # 1.5: a light-model check of each SAR draft, and one heavy-model revision when it finds problems.
    sar_critic_enabled: bool = True
    # True runs the light-model critic only when a check in code fails (cited IDs dropped, over 250 words, a typology
    # named but not proposed, an unknown party token). Saves its call on clean drafts; turn on after reading revised
    # SARs by hand and finding the model's findings add little.
    sar_critic_gated: bool = False
    # 1.6: policy passages (app/policy/*.yaml) given to the SAR writer for the proposed typologies.
    policy_max_passages: int = 3
    # 1.7: news search for business-name parties (GDELT). Off by default: it sends those names outside the backend.
    adverse_media_enabled: bool = False
    adverse_media_max_results: int = 5

    # Disabled: Celery and Redis are commented out (see app/tasks/__init__.py).
    # redis_url: str = "redis://localhost:6379/0"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def check_production(self) -> None:
        """With APP_ENV=prod, refuse to start on the development defaults (see plan section 23)."""
        if self.app_env != "prod":
            return
        if self.jwt_secret_key.startswith("dev-only") or len(self.jwt_secret_key) < 32:
            raise ValueError("APP_ENV=prod needs JWT_SECRET_KEY of 32+ characters, not the dev default")
        if self.neo4j_password == "change-me-neo4j":
            raise ValueError("APP_ENV=prod needs NEO4J_PASSWORD set, not the dev default")

    def check_triage(self) -> None:
        """XGBoost triage reads scores for TRIAGE_MODEL_RUN. Without a run every case would fall back to rules."""
        if self.triage_model not in ("rules", "xgb"):
            raise ValueError(f"TRIAGE_MODEL must be rules or xgb, not {self.triage_model!r}")
        if self.triage_model == "xgb" and not self.triage_model_run:
            raise ValueError("TRIAGE_MODEL=xgb needs TRIAGE_MODEL_RUN (the model_version whose scores cases read)")


    def check_case_runner(self) -> None:
        """CASE_RUNNER=agentcore needs the runtime ARN. Without it every case run would fail at the first call."""
        if self.case_runner not in ("local", "agentcore"):
            raise ValueError(f"CASE_RUNNER must be local or agentcore, not {self.case_runner!r}")
        if self.case_runner == "agentcore" and not self.agentcore_runtime_arn:
            raise ValueError("CASE_RUNNER=agentcore needs AGENTCORE_RUNTIME_ARN")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.check_production()
    settings.check_triage()
    settings.check_case_runner()
    return settings
