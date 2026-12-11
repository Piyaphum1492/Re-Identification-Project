from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    database: str
    service: str
    version: str
