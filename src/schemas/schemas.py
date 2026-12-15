from pydantic import BaseModel, Field, model_validator

from agent_tools.storage.schemas import CoursePath


class ChatRequest(BaseModel):
    message: str = Field(..., description="The user's message")
    conversation_id: str | None = Field(None, description="Conversation ID (optional)")
    rerun: bool = Field(False, description="If True, strip the last user turn from history before generating")
    variant_override: list[dict] | None = Field(
        None,
        description="When set, replaces the last response in history with these messages (selected variant)",
    )


class CourseFile(BaseModel):
    filename: str
    content: str
    updated_at: str


class Proposal(BaseModel):
    filename: str
    proposed_content: str
    description: str
    created_at: str


class ApplyChangesRequest(BaseModel):
    content: str = Field(..., description="The final merged Markdown content to save.")


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class DisplayMessage(BaseModel):
    role: str
    content: str


class FolderEntry(BaseModel):
    path: str
    created_at: str


class FolderCreate(BaseModel):
    path: CoursePath = Field(..., description="Folder path, e.g. 'algebra' or 'algebra/linear'")


class FolderRenameRequest(BaseModel):
    old_path: str
    new_path: CoursePath

    @model_validator(mode="after")
    def _not_into_itself(self):
        if self.new_path.startswith(self.old_path + "/"):
            raise ValueError("A folder cannot be moved into itself")
        return self


class RenameFileRequest(BaseModel):
    old_filename: str
    new_filename: CoursePath


class CopyFileRequest(BaseModel):
    filename: str
    new_filename: CoursePath | None = Field(None, description="Target filename; auto-appends ' copy' if omitted")


class ConversationUpdateRequest(BaseModel):
    title: str = Field(..., min_length=1)


class ForkRequest(BaseModel):
    message_index: int = Field(..., ge=0, description="0-based index of the display message to fork from (inclusive)")


class CreateFileRequest(BaseModel):
    filename: CoursePath
    content: str = ""
