"""Operator commands: ``empirica-server migrate | serve | create-user | collect-garbage``."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config

from empirica_server.db import Database, User
from empirica_server.garbage import collect
from empirica_server.security import hash_password
from empirica_server.settings import Settings, get_settings
from empirica_server.storage import open_store


def alembic_config(settings: Settings) -> Config:
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).parent / "migrations"))
    config.attributes["database_url"] = settings.database_url
    return config


def migrate(settings: Settings) -> None:
    if settings.database_url.startswith("sqlite:///"):
        Path(settings.database_url.removeprefix("sqlite:///")).parent.mkdir(
            parents=True, exist_ok=True)
    command.upgrade(alembic_config(settings), "head")


def create_user(settings: Settings, email: str) -> None:
    password = getpass.getpass("Password (12 or more characters): ") if sys.stdin.isatty() \
        else sys.stdin.readline().rstrip("\n")
    if len(password) < 12:
        raise SystemExit("the password must have at least 12 characters")
    with Database(settings.database_url).session() as s:
        s.add(User(email=email.lower(), password_hash=hash_password(password)))
        s.commit()
    print(f"created {email.lower()}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="empirica-server", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("migrate", help="create or upgrade the database schema")
    serve = sub.add_parser("serve", help="run the API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    user = sub.add_parser("create-user", help="add an account (password from stdin or prompt)")
    user.add_argument("email")
    sub.add_parser("collect-garbage", help="remove stored files that nothing refers to")
    spec = sub.add_parser("openapi", help="write the OpenAPI document")
    spec.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    settings = get_settings()
    if args.command == "migrate":
        migrate(settings)
    elif args.command == "create-user":
        create_user(settings, args.email)
    elif args.command == "collect-garbage":
        with Database(settings.database_url).session() as s:
            print(f"removed {collect(s, open_store(settings))} files")
    elif args.command == "openapi":
        from empirica_server.app import create_app

        document = create_app(settings).openapi()
        # Python 3.13 changed HTTPStatus.UNPROCESSABLE_ENTITY's reason phrase.
        # Keep the checked-in API contract identical across supported Python versions.
        for path in document.get("paths", {}).values():
            for operation in path.values():
                response = operation.get("responses", {}).get("422")
                if response is not None:
                    response["description"] = "Unprocessable Entity"
        args.output.write_text(json.dumps(document, indent=1) + "\n")
    else:
        import uvicorn

        uvicorn.run("empirica_server.app:create_app", factory=True, host=args.host,
                    port=args.port, log_config=None, server_header=False,
                    forwarded_allow_ips=settings.trusted_proxies)


if __name__ == "__main__":
    main()
