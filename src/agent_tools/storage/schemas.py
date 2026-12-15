from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field


def validate_path(value: str) -> str:
    """Reject empty names, leading/trailing/double slashes, backslashes and '.'/'..' segments."""
    if not value or "\\" in value or any(seg in ("", ".", "..") or seg != seg.strip() for seg in value.split("/")):
        raise ValueError(f"Invalid path: {value!r}")
    return value


CoursePath = Annotated[str, AfterValidator(validate_path)]


class ReadCourseParams(BaseModel):
    filename: str = Field(..., description="The course file name to read (e.g. 'derivatives.md').")


class Edit(BaseModel):
    old_str: str = Field(
        ...,
        description=(
            "The exact text to find and replace. Must appear exactly once in the file. "
            "Use an empty string to replace the entire file content (required for new files)."
        ),
    )
    new_str: str = Field(..., description="The replacement text.")


class ProposeCourseUpdateParams(BaseModel):
    filename: str = Field(..., description="The course file name to create or update (e.g. 'derivatives.md').")
    edits: list[Edit] = Field(..., description="List of search-and-replace edits to apply to the file.")
    description: str = Field(..., description="A short human-readable description of what changed and why.")
