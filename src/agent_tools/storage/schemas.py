from pydantic import BaseModel, Field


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
