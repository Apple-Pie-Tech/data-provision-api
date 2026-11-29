from pathlib import Path


ENV_EXAMPLE_PATH = Path(__file__).resolve().parents[1] / ".env.example"


def _parse_env_assignments(content: str) -> dict[str, str]:
    assignments: dict[str, str] = {}

    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue

        key, value = stripped.split("=", 1)
        assignments[key] = value

    return assignments


def _assignment_lines(content: str) -> list[str]:
    lines: list[str] = []

    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue

        lines.append(stripped)

    return lines


def test_env_example_documents_the_runtime_caveats() -> None:
    content = ENV_EXAMPLE_PATH.read_text(encoding="utf-8")

    # The table is reached with the execution role, so there is no connection
    # string to document and no password to leak into this file.
    assert "DYNAMODB_PODCASTS_TABLE" in content
    assert "created by Terraform" in content
    assert "Background podcast jobs are best-effort only." in content
    assert "not durable across restarts" in content


def test_env_example_uses_placeholders_and_no_real_secrets() -> None:
    content = ENV_EXAMPLE_PATH.read_text(encoding="utf-8")
    assignments = _parse_env_assignments(content)
    env_lines = _assignment_lines(content)

    expected_blank_keys = {
        "FAL_KEY",
        "S3_VECTOR_BUCKET",
    }

    for key in expected_blank_keys:
        assert key in assignments
        assert assignments[key] == ""

    # Bedrock and Polly authenticate with the execution role, so there is no key
    # to document -- and no AWS_SECRET_ACCESS_KEY may ever appear here.
    assert "AWS_ACCESS_KEY_ID" not in assignments
    assert "AWS_SECRET_ACCESS_KEY" not in assignments
    assert assignments["AWS_REGION"] == "us-east-1"
    assert assignments["BEDROCK_SCRIPT_MODEL"] == "amazon.nova-pro-v1:0"
    assert assignments["POLLY_ENGINE"] == "generative"
    assert assignments["POLLY_SAMPLE_RATE"] == "16000"
    assert assignments["POLLY_VOICE_HOST_A"] == "Ruth"
    assert assignments["POLLY_VOICE_HOST_B"] == "Matthew"
    # Nothing Azure survives the storage migration, and no AWS key may appear
    # here either: S3 authenticates with the execution role.
    assert not any(key.startswith("AZURE_") for key in assignments)
    assert assignments["S3_PODCAST_BUCKET"] == "applepie-podcasts"
    assert assignments["PRESIGNED_URL_TTL_MINUTES"] == "60"
    # No index setting: each caller's index is derived from their user id.
    assert "S3_VECTOR_INDEX" not in assignments
    assert assignments["DYNAMODB_PODCASTS_TABLE"] == "applepie-podcasts"

    # Markers of every credential shape this service has ever carried, kept
    # including the retired ones so a revert cannot reintroduce one unnoticed.
    forbidden_secret_markers = (
        "DefaultEndpointsProtocol=",
        "AccountName=",
        "AccountKey=",
        "SharedAccessSignature=",
        "postgresql://",
        "postgres://",
        "sk-",
        "AKIA",
    )

    for marker in forbidden_secret_markers:
        assert all(marker not in line for line in env_lines)


def test_env_example_documents_every_setting_the_service_reads() -> None:
    """Catches .env.example drifting behind Settings.

    Without this, renaming a setting leaves the old key documented and the new one
    undocumented, and the assertions above keep passing against stale content.
    """
    from app.config import Settings

    assignments = _parse_env_assignments(ENV_EXAMPLE_PATH.read_text(encoding="utf-8"))
    missing = sorted(
        name.upper() for name in Settings.model_fields if name.upper() not in assignments
    )

    assert missing == []
