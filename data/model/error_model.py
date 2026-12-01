from pydantic import BaseModel, ValidationError, WrapValidator
from pydantic_core import PydanticCustomError


class ErrorDetail(BaseModel):
    code: str
    message: str
    provider: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


def coded(code: str) -> WrapValidator:
    def validate(value, handler):
        try:
            return handler(value)
        except ValidationError:
            raise PydanticCustomError(code, code) from None

    return WrapValidator(validate)
