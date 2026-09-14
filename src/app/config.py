"""Process configuration, validated once at startup.

Every setting is read from the environment (or `.env` locally) and validated
here, so a misconfigured process dies at boot with a precise message rather
than at 3am on the first request that happens to touch the bad value.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Environment = Literal["local", "ci", "production"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # .env also carries POSTGRES_USER/MINIO_* etc. for docker-compose,
        # which are not settings of this process.
        extra="ignore",
    )

    environment: Environment = "local"

    # No default: a process with no DATABASE_URL must fail to start, never
    # quietly connect to whatever Postgres happens to be on localhost.
    database_url: str

    # Pooling is configured explicitly rather than left to SQLAlchemy's
    # defaults because the ceiling that matters is a cluster-wide one:
    # every process holds up to (db_pool_size + db_max_overflow) connections,
    # and Postgres' own max_connections (default 100) is shared by every api
    # process, every worker, and any psql session. Sizing this by accident is
    # how you get "FATAL: sorry, too many clients already" under load.
    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=5, ge=0)
    # Fail fast when the pool is exhausted: a request that waits forever for
    # a connection is indistinguishable from a hung server, and holds its
    # thread the whole time.
    db_pool_timeout_seconds: float = Field(default=5.0, gt=0)
    db_pool_recycle_seconds: int = Field(default=1800, gt=0)
    # Costs one round-trip per checkout, buys immunity to the pool handing
    # out connections killed by a Postgres restart or an idle-timeout proxy.
    db_pool_pre_ping: bool = True
    # libpq defaults to waiting indefinitely. Measured: with no timeout, a
    # readiness check against an unreachable host blocked for ~130s — long
    # enough that the probe times out first, while the request holds a
    # threadpool thread the entire time. libpq clamps values below 2.
    db_connect_timeout_seconds: int = Field(default=5, ge=2)

    log_level: LogLevel = "INFO"
    log_format: Literal["json", "console"] = "json"

    # --- auth (ADR-008) --------------------------------------------------
    # No default, for the same reason database_url has none: a fallback
    # signing key means every deployment that forgot to set one shares a
    # publicly-known secret, and anyone can mint valid tokens.
    jwt_secret: str = Field(min_length=32)
    # Checked on every decode. Without them a token minted by some *other*
    # service that happens to share this secret would be accepted here.
    jwt_issuer: str = "evidence-driven-ml"
    jwt_audience: str = "evidence-driven-ml-api"
    # Short by design: an access token cannot be revoked once minted, so this
    # window is exactly how long a stolen one stays useful (ADR-008).
    access_token_ttl_seconds: int = Field(default=15 * 60, gt=0)
    refresh_token_ttl_seconds: int = Field(default=30 * 24 * 60 * 60, gt=0)

    # --- object storage (ADR-007) ----------------------------------------
    # MinIO locally, real S3 in production — same API either way, which is
    # the whole point of choosing an S3-compatible store.
    s3_endpoint_url: str | None = "http://localhost:9000"
    # No defaults, for the third time and the same reason as database_url and
    # jwt_secret: a config that ships working credentials is how a MinIO
    # instance ends up in production still accepting minioadmin/minioadmin.
    s3_access_key: str
    s3_secret_key: str
    s3_region: str = "us-east-1"
    s3_bucket: str = "datasets"

    # --- uploads ----------------------------------------------------------
    # hld.md §8's target. Enforced while streaming, because Content-Length is
    # a claim by the client, not a fact.
    max_upload_bytes: int = Field(default=100 * 1024 * 1024, gt=0)

    # --- redis / rate limiting (ADR-004: rate limit + cache ONLY) ---------
    redis_url: str = "redis://localhost:6379/0"
    # Per threat-model.md §60. Deliberately tight on auth: argon2 makes each
    # attempt expensive for us as well as for an attacker.
    auth_rate_limit_per_minute: int = Field(default=10, gt=0)
    upload_rate_limit_per_minute: int = Field(default=20, gt=0)
    # A memory bound, not a correctness mechanism. A dataset profile is
    # computed from immutable bytes and never updated, so a cached entry
    # cannot go stale — the TTL only stops Redis from accumulating profiles
    # nobody reads any more. See infrastructure/redis/profile_cache.py.
    profile_cache_ttl_seconds: int = Field(default=24 * 60 * 60, gt=0)

    # --- langgraph checkpointer (ADR-006) ---------------------------------
    # A separate psycopg pool from the SQLAlchemy engine, because the graph
    # holds a checkpointer connection across a super-step while its nodes are
    # using repository sessions — one shared pool would let a graph run
    # deadlock against itself. Small, because a process runs one graph at a
    # time. Counts toward the same cluster-wide `max_connections` ceiling as
    # `db_pool_size + db_max_overflow`.
    checkpointer_pool_size: int = Field(default=3, ge=1)

    # --- job queue (ADR-004) ----------------------------------------------
    # How long a claimed job is protected from the reaper. The trade-off is
    # symmetric and neither end is free: too short and a slow-but-healthy job
    # is stolen and run twice; too long and a crashed worker's job sits
    # invisible for that whole window before anyone retries it. 90s with a
    # 30s heartbeat means a worker must miss three consecutive beats before
    # it loses the job — enough slack for a GC pause or a brief database blip,
    # and still under two minutes of dead air after a hard kill.
    job_lease_seconds: int = Field(default=90, ge=5)
    job_heartbeat_interval_seconds: float = Field(default=30.0, gt=0)
    # ADR-004 accepts ~1s of polling latency for jobs measured in minutes.
    # `LISTEN/NOTIFY` is the documented upgrade if that ever stops being true.
    job_poll_interval_seconds: float = Field(default=1.0, gt=0)
    job_reap_interval_seconds: float = Field(default=30.0, gt=0)

    # --- sandbox (ADR-005) ------------------------------------------------
    # Pinned by tag here and recorded per experiment, because "same spec +
    # same dataset bytes + same image = same numbers" is the reproducibility
    # claim the evidence model rests on. A floating tag quietly breaks it: a
    # scikit-learn point release changing a default would move a stored metric
    # with nothing in the plan or the data to explain it. Production should
    # set this to a digest (`...@sha256:...`), which a tag cannot guarantee.
    sandbox_image: str = "evidence-driven-ml-sandbox:dev"
    # Sized for the datasets this system accepts (100 MB upload cap) with real
    # headroom. A limit nobody ever reaches protects nothing.
    sandbox_memory_mb: int = Field(default=2048, ge=128)
    sandbox_cpus: float = Field(default=2.0, gt=0)
    sandbox_pids_limit: int = Field(default=128, ge=16)
    sandbox_tmpfs_mb: int = Field(default=256, ge=16)
    sandbox_timeout_seconds: int = Field(default=900, ge=5)
    sandbox_kill_grace_seconds: int = Field(default=10, ge=1)
    # Where per-run staging directories are created on the host. `None` means
    # the system temp dir. Worth being able to point elsewhere: on Docker
    # Desktop a bind mount only works from a path the VM shares, and that set
    # is configurable rather than universal.
    sandbox_scratch_dir: str | None = None

    @field_validator("job_heartbeat_interval_seconds")
    @classmethod
    def _heartbeat_must_beat_the_lease(cls, value: float, info: ValidationInfo) -> float:
        """A heartbeat slower than the lease is a queue that eats itself.

        Every job would lose its lease mid-run, be reaped, be claimed by
        another worker, and run again — and the first worker would still be
        working, so the duplicate is concurrent rather than sequential. It
        fails at boot rather than at 3am, per the note at the top of this file.
        """
        lease = info.data.get("job_lease_seconds")
        if lease is not None and value >= lease / 2:
            raise ValueError(
                f"job_heartbeat_interval_seconds ({value}) must be less than half of "
                f"job_lease_seconds ({lease}), so a job survives a missed beat"
            )
        return value

    @field_validator("database_url")
    @classmethod
    def _must_be_postgres_via_psycopg(cls, value: str) -> str:
        scheme, separator, _ = value.partition("://")
        if not separator or not scheme.startswith("postgresql"):
            raise ValueError(
                f"database_url must be a postgresql:// URL (ADR-002 locks Postgres as the "
                f"single system of record); got scheme {scheme!r}"
            )
        # psycopg3 is the only driver we ship. Bare `postgresql://` makes
        # SQLAlchemy reach for psycopg2, which isn't installed — a confusing
        # failure at first connect instead of a clear one at startup.
        if scheme == "postgresql":
            return f"postgresql+psycopg://{value.partition('://')[2]}"
        return value


@lru_cache
def get_settings() -> Settings:
    """Cached so every caller shares one validated instance.

    Tests that need different settings call `get_settings.cache_clear()`.
    """
    # mypy reads `database_url` as a required constructor argument; it has no
    # way to know pydantic-settings supplies it from the environment. The
    # alternative — giving it a default — is the fallback we deliberately
    # refused above.
    return Settings()  # type: ignore[call-arg]
