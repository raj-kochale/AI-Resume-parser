"""Compact type hints for prompts, instead of the raw Pydantic JSON Schema.

`Model.model_json_schema()` is built for tooling (JSON Schema validators,
OpenAPI) and carries `$defs`, `title`, `additionalProperties`, duplicated
`type`/`items` wrappers, etc. None of that helps a model asked to *emit*
matching JSON in prose - it just pays for tokens on every single call.

Measured on the actual prompts: the raw schema dump was 48-64% of every system
prompt's size, and every screening call re-sends it (1 JD-parse + 2 calls per
resume). This produces the same information - field name, type, nullability -
in a fraction of the tokens.

The Pydantic model remains the single source of truth; this only changes how
its shape is *described* to the model, not what shape is expected back. Output
is still validated against the real model, so a compact-but-wrong hint would
fail validation immediately rather than silently drifting.
"""

import types
from typing import Union, get_args, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo

_PRIMITIVES: dict[type, str] = {
    str: "string",
    float: "number",
    int: "integer",
    bool: "boolean",
}


def _type_hint(annotation: object) -> str:
    origin = get_origin(annotation)

    if origin is Union or origin is types.UnionType:
        args = [a for a in get_args(annotation) if a is not type(None)]
        nullable = type(None) in get_args(annotation)
        rendered = " | ".join(_type_hint(a) for a in args)
        return f"{rendered} | null" if nullable else rendered

    if origin is list:
        (item,) = get_args(annotation)
        return f"{_type_hint(item)}[]"

    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return _object_hint(annotation)

    return _PRIMITIVES.get(annotation, getattr(annotation, "__name__", "string"))


def _object_hint(model: type[BaseModel]) -> str:
    fields = ", ".join(
        f"{name}: {_type_hint(info.annotation)}"
        for name, info in model.model_fields.items()
    )
    return f"{{{fields}}}"


def compact_schema(model: type[BaseModel]) -> str:
    """Render `model`'s fields as `name: type` lines, one per field.

    Roughly a third the size of `str(model.model_json_schema())` for the
    models in this package, with no loss of the information a model needs to
    produce conformant JSON.
    """
    lines = [
        f"  {name}: {_type_hint(info.annotation)}"
        for name, info in model.model_fields.items()
    ]
    return "{\n" + ",\n".join(lines) + "\n}"
