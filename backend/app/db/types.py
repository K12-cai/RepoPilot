from datetime import datetime, timezone

from sqlalchemy import DateTime, Text
from sqlalchemy.dialects.mysql import DATETIME, LONGTEXT
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.functions import GenericFunction
from sqlalchemy.types import TypeDecorator


# MySQL TEXT is limited to 65,535 bytes; CI logs and tool output can be larger.
LongText = Text().with_variant(LONGTEXT(), "mysql")


class UTCDateTime(TypeDecorator):
    """Expose timezone-aware UTC values on MySQL, which stores DATETIME without an offset."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "mysql":
            return dialect.type_descriptor(DATETIME(fsp=6))
        return dialect.type_descriptor(self.impl)

    def process_bind_param(self, value: datetime | None, dialect) -> datetime | None:
        if value is not None and dialect.name == "mysql" and value.tzinfo is not None:
            return value.astimezone(timezone.utc).replace(tzinfo=None)
        return value

    def process_result_value(self, value: datetime | None, dialect) -> datetime | None:
        if value is not None and dialect.name == "mysql":
            return value.replace(tzinfo=timezone.utc)
        return value


class current_timestamp(GenericFunction):
    type = DateTime(timezone=True)
    inherit_cache = True
    name = "repopilot_current_timestamp"


@compiles(current_timestamp)
def compile_current_timestamp(_element, _compiler, **_kwargs):
    return "CURRENT_TIMESTAMP"


@compiles(current_timestamp, "mysql")
def compile_mysql_current_timestamp(_element, _compiler, **_kwargs):
    return "CURRENT_TIMESTAMP(6)"
