from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.secrets import resolve_secret_fields  # pyright: ignore[reportMissingImports]

from app.entitlements import (  # pyright: ignore[reportMissingImports]
    DEFAULT_PODCAST_ENTITLEMENT_ID,
    DEFAULT_REVENUECAT_API_BASE_URL,
    parse_allowed_user_ids,
)
from app.url_signing import (  # pyright: ignore[reportMissingImports]
    DEFAULT_PRESIGNED_URL_TTL_MINUTES,
)
from app.podcast_clients import (  # pyright: ignore[reportMissingImports]
    DEFAULT_AUDIO_VOICE_MODEL,
    DEFAULT_BEDROCK_SCRIPT_MAX_TOKENS,
    DEFAULT_BEDROCK_SCRIPT_MODEL,
    DEFAULT_HOST_B_VOICE_MODEL,
    DEFAULT_POLLY_ENGINE,
    DEFAULT_POLLY_SAMPLE_RATE,
    DEFAULT_PODCAST_BUCKET,
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Checked against the `x-api-key` header on POST /podcasts, mirroring
    # data-ingestion's INGEST_API_KEY. Blank disables the check.
    provision_api_key: str | None = None
    provision_api_key_secret_arn: str | None = None

    # Verifying the Supabase access token the UI already holds is what makes
    # the write endpoint authenticated rather than merely deterred. Unset means
    # the check is SKIPPED, matching PROVISION_API_KEY above and for the same reason:
    # a fresh clone with no .env has to keep working. Terraform always sets it,
    # and create_app warns when it is missing so an open deployment is not
    # silent.
    supabase_url: str | None = None
    supabase_jwt_audience: str = "authenticated"
    # Only for a project still signing with the legacy HS256 shared secret. In
    # the asymmetric regime (ES256/RS256) the keys are published at the
    # project's JWKS endpoint and there is no secret to hold at all.
    supabase_jwt_secret: str | None = None
    supabase_jwt_secret_arn: str | None = None
    supabase_jwks_cache_seconds: int = 600

    # Who may call POST /podcasts (app/entitlements.py). Comma-separated
    # Supabase user ids that pass without RevenueCat: web and dev users until
    # subscriptions launch. Server configuration, never a client flag.
    podcast_allowed_user_ids: str = ""
    # RevenueCat secret API key (sk_...), used to read the `podcast_generation`
    # entitlement. Terraform passes the ARN; the value is resolved at startup.
    # Unset means only the allow-list passes: the gate never fails open.
    revenuecat_secret_api_key: str | None = None
    revenuecat_secret_api_key_secret_arn: str | None = None
    revenuecat_entitlement_id: str = DEFAULT_PODCAST_ENTITLEMENT_ID
    revenuecat_api_base_url: str = DEFAULT_REVENUECAT_API_BASE_URL
    revenuecat_timeout_seconds: float = Field(default=5.0, gt=0)
    # How long one user's entitlement verdict is reused before asking again.
    podcast_entitlement_cache_seconds: int = Field(default=300, ge=0)

    cors_allow_origins: str = (
        "http://127.0.0.1:8081,http://localhost:8081,"
        "http://127.0.0.1:8080,http://localhost:8080"
    )

    # Podcasts table, created by Terraform. Partition key `id`, on-demand
    # billing, no sort key: the list view is a Scan ordered in the service.
    dynamodb_podcasts_table: str = "applepie-podcasts"

    aws_region: str = "us-east-1"
    bedrock_script_model: str = DEFAULT_BEDROCK_SCRIPT_MODEL
    bedrock_script_max_tokens: int = DEFAULT_BEDROCK_SCRIPT_MAX_TOKENS
    fal_key: str | None = None
    # Set by Terraform instead of the value above: a secret value in a Lambda
    # environment variable would be recorded in Terraform state in plaintext.
    # Resolved once by get_settings(); the plain field still works locally.
    fal_key_secret_arn: str | None = None

    polly_engine: str = DEFAULT_POLLY_ENGINE
    polly_sample_rate: str = DEFAULT_POLLY_SAMPLE_RATE
    polly_voice_host_a: str = DEFAULT_AUDIO_VOICE_MODEL
    polly_voice_host_b: str = DEFAULT_HOST_B_VOICE_MODEL

    # Bucket for generated podcast audio and cover art, created by Terraform.
    s3_podcast_bucket: str = DEFAULT_PODCAST_BUCKET
    # Objects stay private; read URLs are presigned per response (E52).
    presigned_url_ttl_minutes: int = Field(default=DEFAULT_PRESIGNED_URL_TTL_MINUTES, ge=1)

    podcast_max_chunks: int = Field(default=40, ge=1)
    podcast_max_script_parts: int = Field(default=12, ge=1)
    podcast_timeout_seconds: int = Field(default=120, ge=1)

    # S3 Vectors bucket, created by Terraform. This service only ever reads the
    # caller's own index in it, named by app/user_index.py (ADR-0003).
    s3_vector_bucket: str | None = None
    vector_list_batch_size: int = 500

    @field_validator("podcast_allowed_user_ids")
    @classmethod
    def _validate_podcast_allowed_user_ids(cls, value: str) -> str:
        # Parsed here only to reject a malformed entry at startup; the gate
        # parses it again when it is built.
        parse_allowed_user_ids(value)
        return value


# Target field -> the setting holding the ARN to resolve it from.
SECRET_FIELD_ARNS = {
    "fal_key": "fal_key_secret_arn",
    "provision_api_key": "provision_api_key_secret_arn",
    "revenuecat_secret_api_key": "revenuecat_secret_api_key_secret_arn",
    "supabase_jwt_secret": "supabase_jwt_secret_arn",
}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build Settings, resolving any Secrets Manager ARNs it was given.

    Cached, so the Secrets Manager call happens once per execution environment
    rather than once per request.
    """
    settings = Settings()
    resolved = resolve_secret_fields(
        settings,
        SECRET_FIELD_ARNS,
        region=settings.aws_region,
    )
    if not resolved:
        return settings
    return settings.model_copy(update=resolved)
