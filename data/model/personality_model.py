from pydantic import BaseModel


class Personality(BaseModel):
    text: str
